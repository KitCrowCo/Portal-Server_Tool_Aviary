"""router.py - Live Slot 1 Trigger Commands & Parallel Branch Launcher for an AI-as-User entity (ai_user_turn.json).

Slot layout:
  - Slot 0: Executive Function Loop (independent timed loop)
  - Slot 1: Primary Interaction Stream (interactive, non-thinking, no heavy tool schemas, static prefix for warm KV reuse)
  - Slot 2+: Parallel Task / Reasoning Branches (thinking enabled, full granted tools, KV-cloned from Slot 1 on round 0)

Decision architecture (`decision_method = "triggers"`, default):
  1. Zero-delay ingress (<1 ms): no external Kev/decide model stall before Slot 1 begins replying.
  2. Slot 1 itself has full conversation + project context warm in KV and emits lightweight inline trigger tags only when needed:
       - `<trigger:state>status|projects|approvals|grants|center|all</trigger:state>` -> deterministic <5ms compact state block + 1 fast Slot 1 continuation (<1s read on warm KV!)
       - `<trigger:task>concise brief</trigger:task>` -> spawns Slot 2+ parallel task/tool branch
       - `<trigger:reason>concise brief</trigger:reason>` -> spawns Slot 2+ parallel deep-reasoning branch
       - `<trigger:steer target="rid|latest">note</trigger:steer>` -> injects live course correction into a running branch
       - `<trigger:stop>rid|all</trigger:stop>` -> stops a running branch (or all)
       - `<trigger:nudge/>` -> wakes Slot 0 executive loop immediately
  3. Trigger tags are stripped cleanly from visible chat text & TTS (`strip_triggers` / `media.plain`).
  4. Legacy `script` / `model` modes and one-shot `route_override` remain supported when explicitly selected."""
import re, json, time, asyncio
from pathlib import Path

STATIC_INTERACTIVE_ROLE = (
    "[Stream role: PRIMARY INTERACTIVE STREAM (Slot 1, non-thinking, lightweight inline triggers only). "
    "Respond concisely and directly. Use `<trigger:state>...</trigger:state>` when you need live status/projects/approvals/grants/center-file facts before answering, "
    "and `<trigger:task>brief</trigger:task>` or `<trigger:reason>brief</trigger:reason>` when tools, file/project edits, or deep work are needed.]"
)

# --- Trigger Tag Parser & Stripper (forgiving of canonical and shorthand XML forms) ---

_TRIG_RE = re.compile(
    r"""<trigger(?:\s*:\s*([a-z_]+)|\s+name\s*=\s*["']([a-z_]+)["'])([^>]*?)(?:/>|>(.*?)</trigger(?:\s*:\s*[a-z_]+)?>)""",
    re.I | re.S,
)
_ATTR_RE = re.compile(r"""([a-z_]+)\s*=\s*["']([^"']*)["']""", re.I)
_TRIG_TAIL_RE = re.compile(r"<trigger\b[^>]*$|<trigger(?::[a-z_]*)?[^>]*>[^<]*$", re.I | re.S)

def parse_triggers(text: str) -> list:
    """Extracts lightweight trigger commands from Slot 1 output: [{"kind", "arg", "attrs"}]."""
    out = []
    for m in _TRIG_RE.finditer(str(text or "")):
        kind = (m.group(1) or m.group(2) or "").strip().lower()
        attr_s = m.group(3) or ""
        body = (m.group(4) or "").strip()
        attrs = {k.lower(): v.strip() for k, v in _ATTR_RE.findall(attr_s)}
        if not kind and "name" in attrs:
            kind = attrs["name"].lower()
        if kind in ("branch", "tool", "tools"):
            kind = "reason" if attrs.get("kind", "").lower().startswith("reason") else "task"
        if kind in ("state", "task", "reason", "steer", "stop", "nudge"):
            arg = body or attrs.get("brief") or attrs.get("scope") or attrs.get("value") or ""
            out.append({"kind": kind, "arg": arg, "attrs": attrs})
    return out

def strip_triggers(text: str) -> str:
    """Removes all complete or trailing partial `<trigger...>` tags so raw tags never reach visible chat or TTS."""
    s = _TRIG_RE.sub("", str(text or ""))
    s = _TRIG_TAIL_RE.sub("", s)
    return re.sub(r"\n{3,}", "\n\n", s).strip()


# --- Legacy deterministic fallback regexes (used only when decision_method == "script" or "model") ---

_SIMPLE_CHAT_RE = re.compile(
    r"^\s*(hi|hello|hey|yo|sup|thanks|thank you|thx|ok|okay|cool|got it|sounds good|good morning|good night|good evening|bye|see ya|yes|no|yep|nope|sure|lol|haha|nice|great|awesome|how are you\??|what's up\??)\s*[!.?]*\s*$",
    re.I,
)
_TASK_RE = re.compile(
    r"\b(create|make|build|write|edit|update|fix|patch|refactor|implement|delete|remove|rename|move|copy|propose|stage|setup|set up|organize|scaffold|audit|inspect|search|find|grep|read\s+(?:the\s+)?file|check\s+(?:the\s+)?(?:project|file|repo|code|status|issues|logs|proposal|approvals)|run\s+(?:the\s+)?(?:test|script|pipeline|sim)|generate\s+(?:an?\s+)?(?:image|picture|clip|video|file|doc|report)|open\s+(?:a\s+)?(?:project|issue)|muninn|project_create|project_propose|delegate|sub-?agent|knowledge|recall|remember|web\s+search|look\s+up)\b",
    re.I,
)
_REASON_RE = re.compile(
    r"\b(design|architect|analyze|analyse|compare|evaluate|derive|prove|calculate|optimize|simulate|plan\s+out|trade-?offs?|deep\s+dive|strategy|roadmap|debug\s+why|root\s+cause|physics|math|equation|algorithm|critique|review\s+(?:the\s+)?(?:plan|architecture|design|code))\b",
    re.I,
)
_INTERJECT_RE = re.compile(
    r"\b(stop|pause|wait|hold\s+on|actually|instead|change\s+(?:of\s+)?plan|pivot|cancel|never\s+mind|don't|do\s+not)\b",
    re.I,
)

_BRANCH_SEQ = [0]

def _next_branch_slot() -> int:
    _BRANCH_SEQ[0] += 1
    return 2 + ((_BRANCH_SEQ[0] - 1) % 6)   # slots 2..7 (Slot 0 = Executive, Slot 1 = Primary Stream)


def classify_fast(content: str, files: list = None, main_busy: bool = False, active_branches: int = 0) -> dict:
    """Sub-millisecond deterministic classification (used for legacy script/model modes)."""
    t0 = time.perf_counter()
    txt = str(content or "").strip()
    files = list(files or [])
    has_att = bool(files)
    has_img = any((isinstance(f, dict) and f.get("image")) or isinstance(f, str) for f in files)

    interject = bool(main_busy or (active_branches > 0 and _INTERJECT_RE.search(txt)))
    if not has_att and _SIMPLE_CHAT_RE.match(txt):
        return {
            "has_attachment": False, "has_image": False,
            "interject": bool(main_busy), "needs_task": False, "needs_reasoning": False,
            "reason": "short conversational message", "ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    needs_task = bool(_TASK_RE.search(txt)) or (has_att and not has_img and len(txt) > 10)
    needs_reasoning = bool(_REASON_RE.search(txt)) and len(txt) > 25

    reasons = []
    if has_att: reasons.append("attachment")
    if interject: reasons.append("active-stream interject")
    if needs_task: reasons.append("task/tool intent")
    if needs_reasoning: reasons.append("deep reasoning intent")
    return {
        "has_attachment": has_att, "has_image": has_img,
        "interject": interject, "needs_task": needs_task, "needs_reasoning": needs_reasoning,
        "reason": ", ".join(reasons) or "direct interactive chat",
        "ms": round((time.perf_counter() - t0) * 1000, 2),
    }


async def route_message(aviary, content: str, files: list = None, main_busy: bool = False, active_branches: int = 0, use_model: bool = True, timeout_s: float = 2.2, decision_method: str = "triggers", decision_model: str = "", main_binding: dict = None, route_override: str = "") -> dict:
    """Routes incoming turn. Default `triggers` / `auto` mode completes in <1 ms and delegates decisions to Slot 1's live inline trigger commands."""
    t0_all = time.perf_counter()
    txt = str(content or "").strip()
    files = list(files or [])
    has_img = any((isinstance(f, dict) and f.get("image")) or isinstance(f, str) for f in files)
    method = str(decision_method or "triggers").strip().lower()

    ov = str(route_override or "").strip().lower()
    if ov in ("task", "tool", "tools"):
        return {"has_attachment": bool(files), "has_image": has_img, "interject": False, "needs_task": True, "needs_reasoning": False, "method": method, "mode": "override", "model": "", "choice": "task", "reason": "user override: force tool branch", "ms": 0.0, "input_preview": txt[:160], "instructions": "", "choices": {}, "probabilities": None, "confidence": None, "error": ""}
    if ov in ("reason", "reasoning"):
        return {"has_attachment": bool(files), "has_image": has_img, "interject": False, "needs_task": False, "needs_reasoning": True, "method": method, "mode": "override", "model": "", "choice": "reason", "reason": "user override: force reasoning branch", "ms": 0.0, "input_preview": txt[:160], "instructions": "", "choices": {}, "probabilities": None, "confidence": None, "error": ""}
    if ov in ("chat", "reply"):
        return {"has_attachment": bool(files), "has_image": has_img, "interject": False, "needs_task": False, "needs_reasoning": False, "method": method, "mode": "override", "model": "", "choice": "chat", "reason": "user override: chat only", "ms": 0.0, "input_preview": txt[:160], "instructions": "", "choices": {}, "probabilities": None, "confidence": None, "error": ""}

    # Default: Live Slot 1 Inline Trigger Commands (0 ms ingress wait!)
    if method in ("", "triggers", "auto"):
        return {
            "has_attachment": bool(files), "has_image": has_img,
            "interject": False, "needs_task": False, "needs_reasoning": False,
            "method": "triggers", "mode": "triggers", "model": "Slot 1 inline",
            "choice": "live_slot1", "reason": "live Slot 1 inline triggers (0ms ingress)",
            "ms": round((time.perf_counter() - t0_all) * 1000, 2),
            "input_preview": txt[:160], "instructions": "", "choices": {},
            "probabilities": None, "confidence": None, "error": "",
        }

    # Legacy modes: script / model / self
    base = classify_fast(content, files=files, main_busy=main_busy, active_branches=active_branches)
    base.update(method=method, model="", mode="fast_script", input_preview=txt[:160], instructions="", choices={}, choice="", probabilities=None, confidence=None, error="")
    if method == "script" or not use_model or base["needs_task"] or base["needs_reasoning"]:
        base["choice"] = "task" if base["needs_task"] else ("reason" if base["needs_reasoning"] else "chat")
        base["ms"] = round((time.perf_counter() - t0_all) * 1000, 2)
        return base

    instructions = "How should the AI assistant route this incoming user message?"
    state_str = f"Active parallel branches: {active_branches}. User message: {txt[:800]}"
    choices = {
        "chat": "Normal conversation, greeting, clarification, or quick question needing no tools or deep reasoning.",
        "task": "Requires tools, checking/creating/editing files or Muninn projects, searching memory, checking background status, or delegating work.",
        "reason": "Requires deep multi-step analysis, architecture design, math/physics, or careful trade-off evaluation before answering.",
    }
    base.update(instructions=instructions, state=state_str[:240], choices=choices)
    t0 = time.perf_counter()
    try:
        from . import roles, providers
        dm = str(decision_model or "").strip()
        if method == "self" and main_binding:
            b = main_binding
        elif dm:
            pin = {"provider": dm.split("|", 1)[0], "asset": dm.split("|", 1)[1]} if "|" in dm else {"asset": dm}
            b = await asyncio.wait_for(roles.place(aviary.lib, "judge", {"needs": ["decide"]}, [], pin, {}, ""), timeout=min(0.8, timeout_s))
        else:
            cands = roles.candidates(aviary.lib, "judge", ["default"]) or roles.candidates(aviary.lib, "decide", ["default"])
            if not cands:
                base.update(reason=base["reason"] + " (no decide model bound)", ms=round((time.perf_counter() - t0) * 1000, 2))
                return base
            b = await asyncio.wait_for(roles.place(aviary.lib, "judge", {"needs": ["decide"]}, cands, None, {}, ""), timeout=min(0.8, timeout_s))
        p = aviary.lib.get("provider", b["provider"])
        base["model"] = f"""{b["asset"]}@{p.get("name") or p["id"]}"""
        base["place_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        res = await asyncio.wait_for(
            providers.run(p, "decide", {"model": b["asset"], "instructions": instructions, "state": state_str, "input": state_str, "choices": choices}),
            timeout=max(0.5, timeout_s - (time.perf_counter() - t0)),
        )
        rd = res.get("result") or {}
        choice = str(rd.get("choice") or "").strip().lower()
        base.update(mode=str(rd.get("mode") or "decide"), choice=choice, probabilities=rd.get("probabilities"), confidence=rd.get("confidence"), node_ms=rd.get("ms"))
        if choice == "task": base.update(needs_task=True, reason=f"decide({base['mode']}): task")
        elif choice == "reason": base.update(needs_reasoning=True, reason=f"decide({base['mode']}): reasoning")
        elif choice == "chat": base.update(reason=f"decide({base['mode']}): chat")
        base["ms"] = round((time.perf_counter() - t0) * 1000, 2)
    except Exception as e:
        base.update(error=f"{type(e).__name__}: {e}", reason=f"decide fallback ({type(e).__name__})", ms=round((time.perf_counter() - t0) * 1000, 2))
    return base


# --- Deterministic Compact State-Block Builder (<5 ms, ~80-250 tokens -> <1 s read on Slot 1!) ---

def _extract_center_from_talk(talk: list) -> tuple:
    """Extracts latest (muninn_slug, open_file_rel) from `[State update: ...]` tags in `talk`."""
    slug, rel = "", ""
    for m in reversed(talk or []):
        txt = str(m.get("content") or "")
        if "[State update:" not in txt: continue
        ms = re.search(r"Muninn ref:\s*([^\s(|]+)", txt)
        if ms and not slug: slug = ms.group(1).strip()
        mf = re.search(r"Open in center pane:\s*Muninn file `([^`]+)`", txt)
        if mf and not rel: rel = mf.group(1).strip()
        if slug: break
    return slug, rel

def build_state_block(av, owner: str, cid: str, account: str, scope: str = "all", talk: list = None) -> str:
    """Builds a compact deterministic state block (~80-250 tokens) in <5 ms so Slot 1 can read live Portal state in <1 s."""
    sc = str(scope or "all").strip().lower()
    want = {"status", "projects", "approvals", "grants", "center"} if sc in ("", "all", "summary") else {x.strip() for x in re.split(r"[,+\s]+", sc) if x.strip()}
    if "tasks" in want or "runs" in want or "active" in want: want.add("status")
    if "permissions" in want or "reach" in want: want.add("grants")
    if "file" in want or "workspace" in want: want.add("center")

    now = time.time()
    parts = []

    if "status" in want:
        live, recent = [], []
        for r in sorted(av.director.runs.values(), key=lambda x: float(x.meta.get("created") or 0), reverse=True):
            if r.plan.get("id") in ("executive_tick", "ai_user_turn") or r.meta.get("warm"): continue
            if cid and r.meta.get("notify_cid") not in (cid, "", None) and r.meta.get("owner") != owner: continue
            st = r.meta.get("state", "")
            el = round(max(0.0, (float(r.meta.get("ended") or now) if st not in ("running", "stopping") else now) - float(r.meta.get("created") or now)), 1)
            lbl = str(r.meta.get("label") or r.plan.get("name") or r.id)[:44]
            if st in ("running", "stopping"):
                live.append(f"  - {r.id} [{st}, {el}s, slot {r.meta.get('branch_slot', '?')}]: {lbl}")
            elif len(recent) < 4:
                err = f" err={str(r.meta.get('error') or '')[:80]}" if r.meta.get("error") else ""
                recent.append(f"  - {r.id} [{st}, {el}s]: {lbl}{err}")
        ex = getattr(av, "executive", None)
        ex_s = f"Slot 0 Executive: {ex.lifecycle()}" if ex else "Slot 0 Executive: off"
        sec = [ex_s]
        sec.append("Active branches/tasks:\n" + ("\n".join(live) if live else "  (none)"))
        if recent: sec.append("Recent finished:\n" + "\n".join(recent))
        parts.append("\n".join(sec))

    if "projects" in want:
        try:
            mn = (av.env.get("tools") or {}).get("muninn")
            pr = getattr(mn, "projects", None)
            if pr and owner:
                ps = pr.projects(owner)
                lines = [f"  - {p['slug']} ({p.get('title') or p['slug']}; access: {(p.get('users') or {}).get(f'ai:{account}', 'focus-only')})" for p in ps[:14]]
                parts.append("Muninn projects:\n" + ("\n".join(lines) if lines else "  (none visible)"))
            else:
                parts.append("Muninn projects: (not connected)")
        except Exception as e:
            parts.append(f"Muninn projects: (error reading: {type(e).__name__})")

    if "approvals" in want:
        try:
            pending = []
            for sp in av.lib.list("space"):
                try:
                    _, rev = av.space(sp["id"])
                    if rev and hasattr(rev, "list"):
                        for it in (rev.list() or [])[:8]:
                            if it.get("status", "pending") == "pending":
                                pending.append(f"  - space:{sp['id']}/{it.get('path') or it.get('id')}")
                except Exception:
                    pass
            mn = (av.env.get("tools") or {}).get("muninn")
            pr = getattr(mn, "projects", None)
            if pr and owner:
                for p in pr.projects(owner)[:12]:
                    try:
                        props = pr.proposals(p["slug"], owner) if hasattr(pr, "proposals") else []
                        for prp in props[:6]:
                            if prp.get("status", "pending") == "pending":
                                pending.append(f"  - project:{p['slug']}/{prp.get('path') or prp.get('file') or prp.get('id')}")
                    except Exception:
                        pass
            parts.append(f"Pending approvals ({len(pending)}):\n" + ("\n".join(pending[:12]) if pending else "  (none)"))
        except Exception as e:
            parts.append(f"Pending approvals: (error: {type(e).__name__})")

    if "grants" in want:
        try:
            from . import steps as _S
            rf = _S.reach_fill(av, account) if hasattr(_S, "reach_fill") else {}
            parts.append(
                f"Grants for {account}: own_space={rf.get('own_space', '?')} | memory={rf.get('ai_memory', '?')} | "
                f"files={rf.get('granted_files', '?')} | projects={rf.get('granted_projects', '?')} | "
                f"tools={rf.get('granted_tools', '?')} | delegate={rf.get('can_delegate', '?')} | background={rf.get('can_background', '?')}"
            )
        except Exception as e:
            parts.append(f"Grants: (error: {type(e).__name__})")

    if "center" in want:
        slug, rel = _extract_center_from_talk(talk)
        if not slug:
            parts.append("Center Workspace: (no project focused)")
        else:
            c_txt = f"Center Workspace: project `{slug}`" + (f", open file `{rel}`" if rel else " (no file tab open)")
            if rel:
                try:
                    mn = (av.env.get("tools") or {}).get("muninn")
                    pr = getattr(mn, "projects", None)
                    if pr and hasattr(pr, "read"):
                        body = str(pr.read(slug, rel, f"ai:{account}") or pr.read(slug, rel, owner) or "")
                        if body:
                            c_txt += f"\nPreview of `{rel}` (first 700 chars):\n{body[:700]}" + ("..." if len(body) > 700 else "")
                except Exception:
                    pass
            parts.append(c_txt)

    return "\n\n".join(parts)[:1800] or "(no state data available)"


# --- sDAG Step Types (data-wired ordering; omitted keys leave downstream nodes unreached!) ---

async def step_ingress_route(config: dict, inputs: dict, ctx) -> dict:
    """sDAG ingress node:
    - In default `triggers` / `auto` mode: <1 ms ingress (no external decide model delay!), lets Slot 1 decide via inline trigger commands.
    - Emits `task_payload` in `triggers` mode so `branch_launch` runs right after `reply` to inspect & execute any emitted triggers."""
    msgs = list(inputs.get("talk") or inputs.get("messages") or [])
    pics = list(inputs.get("pictures") or [])
    standing = str(inputs.get("standing") or "")
    last_user = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"), "")
    static_sys = standing.strip()

    av = ctx.director.aviary
    cid = ctx.run.meta.get("notify_cid") or ""

    is_bg_wake = last_user.lstrip().startswith("[Background task update") or last_user.lstrip().startswith("[Progress from ")
    if is_bg_wake:
        route = {"has_attachment": False, "has_image": False, "interject": False, "needs_task": False, "needs_reasoning": False, "mode": "bg_wake", "choice": "chat", "reason": "background task update (reply only)", "ms": 0.0}
        ctx.run.note("ingress_route", step=ctx.step["id"], **route)
        return {
            "route": route,
            "interactive_system": static_sys,
            "turn_note": "[Turn note: A parallel branch or sub-agent just reported its result/progress above. Summarize it clearly and concisely for the user (including exact files created/proposed and open questions). Do not emit a task trigger unless follow-up work is clearly needed.]",
        }

    active_branches = sum(1 for r in av.director.runs.values() if r.meta.get("state") in ("running", "stopping") and r.meta.get("notify_cid") == cid and r.plan.get("id") in ("ai_user_branch", "tessa_branch"))
    route = await route_message(av, last_user, files=pics, main_busy=False, active_branches=active_branches, use_model=bool(config.get("use_model", True)), decision_method=str(inputs.get("decision_method") or "triggers"), decision_model=str(inputs.get("decision_model") or ""), main_binding=(ctx.run.meta.get("bound") or {}).get("main"), route_override=str(inputs.get("route_override") or ""))
    ctx.run.note("ingress_route", step=ctx.step["id"], **route)

    turn_note = ""
    if route["needs_task"] or route["needs_reasoning"]:
        kind = "task+reasoning" if route["needs_task"] and route["needs_reasoning"] else ("task/tool" if route["needs_task"] else "deep reasoning")
        turn_note = f"[Turn note: The sDAG is launching a parallel {kind} branch (with full tools) asynchronously. Reply in 1-2 natural sentences confirming you started it and will report back when it finishes.]"

    out = {"route": route, "interactive_system": static_sys, "turn_note": turn_note}
    if pics:
        out["image_payload"] = pics
    if route.get("mode") == "triggers" or route["needs_task"] or route["needs_reasoning"]:
        out["task_payload"] = {"mode": route.get("mode") or "pre", "route": route, "last_user": last_user[:300]}
    return out
step_ingress_route.warm = True


async def _launch_branch(av, me, inputs: dict, kind: str, brief: str) -> str:
    slot = _next_branch_slot()
    standing = str(inputs.get("standing") or "").strip()
    brief_line = f" Task brief from Slot 1: {brief}" if brief else ""
    branch_note = f"""[Stream role: PARALLEL {kind.upper()} BRANCH (Slot {slot}, thinking enabled, full granted tools). Cloned from Slot 1's prepared conversation state; Slot 1 already acknowledged the user and remains free.{brief_line} Execute granted tools directly, use `delegate` (async background by default) if granted for heavy/specialized sub-tasks, use `notify_main` for notable starts or mid-stream milestones. Work incrementally: every 2-4 reads, save verified findings into `notes` / `LOG.md` or stage an incremental in-place edit (`propose_edit` / `project_propose`) and refine it across rounds instead of waiting until the end. Call `finish` with concrete verified paths, proposals, and open questions - completion automatically wakes Slot 1.]"""

    b_ctx = int(inputs.get("branch_num_ctx") or 0) or int(inputs.get("num_ctx") or 32768)
    b_in = {
        "messages": list(inputs.get("talk") or inputs.get("messages") or []),
        "system": standing,
        "branch_note": branch_note,
        "blocks": [],
        "fill": dict(inputs.get("fill") or {}),
        "known": list(inputs.get("known") or []),
        "reach": str(inputs.get("reach") or "tessa"),
        "rounds": int(inputs.get("branch_rounds") or 40),
        "num_ctx": b_ctx,
        "kv_pool": str(inputs.get("kv_pool") or ""),
        "think": True,
        "id_slot": slot,
        "kv_clone_from": 1,
        "session": f"""{inputs.get("session") or "entity"}-b{slot}""",
    }
    plan_id = "ai_user_branch" if av.lib.has("pipeline", "ai_user_branch") else "tessa_branch"
    plan = av.lib.get("pipeline", plan_id)
    rid = f"""br-{me.id[-8:]}-s{slot}-{int(time.time() * 1000) % 10000}"""
    label = f"""{kind}: {(brief or (inputs.get("task_payload") or {}).get("last_user") or "")[:45]}"""
    st = await av.beside(me, rid, plan, b_in, {"main": "main"}, label=label, priority=0)
    r = av.director.runs[rid]
    r.meta.update(by=f"""ai:{inputs.get("reach") or "tessa"}""", tool="ai_user_branch", branch_slot=slot)
    me.note("branch_spawned", branch_rid=rid, slot=slot, kind=kind, brief=brief[:160], state=st)
    return rid


async def step_spawn_branch(config: dict, inputs: dict, ctx) -> dict:
    """Post-reply trigger dispatcher & branch launcher (runs immediately after Slot 1 `reply`):
    1. Parses inline `<trigger:...>` commands emitted by Slot 1 (`state`, `task`, `reason`, `steer`, `stop`, `nudge`).
    2. If `<trigger:state>SCOPE</trigger:state>` was emitted, builds the compact deterministic state block (<5 ms)
       and runs ONE fast continuation call on Slot 1 (<1 s read on warm KV!), streaming directly to chat.
    3. Executes all action triggers (`task`/`reason` -> Slot 2+ branch, `steer`, `stop`, `nudge`) and returns `final_text` cleanly stripped of tags."""
    av, me = ctx.director.aviary, ctx.run
    tp = inputs.get("task_payload") or {}
    route = tp.get("route") or {}
    raw_text = str(inputs.get("text") or "")
    owner = str(me.meta.get("owner") or "")
    cid = str(me.meta.get("notify_cid") or "")
    acct = str(inputs.get("reach") or "tessa")

    fired = []
    branch_rid = ""
    triggers = parse_triggers(raw_text)
    visible_parts = [p for p in [strip_triggers(raw_text)] if p]

    # 1. Instant <1s State-Block Trigger (max 1 continuation per turn!)
    st_trigs = [t for t in triggers if t["kind"] == "state"]
    if st_trigs:
        scope = st_trigs[0]["arg"] or "all"
        t_sb0 = time.perf_counter()
        state_txt = build_state_block(av, owner, cid, acct, scope=scope, talk=inputs.get("talk") or [])
        sb_ms = round((time.perf_counter() - t_sb0) * 1000, 1)
        framed = list(inputs.get("framed") or [])
        if framed and "main" in (me.meta.get("bound") or {}):
            from . import providers
            b = me.meta["bound"]["main"]
            p = av.lib.get("provider", b["provider"])
            cont_msgs = [
                *framed,
                {"role": "assistant", "content": raw_text},
                {"role": "user", "content": f"[Live state block ({scope})]:\n{state_txt}\n\n[Reply concisely to the user using these live facts. Do NOT repeat <trigger:state>. You may end with <trigger:task>, <trigger:reason>, <trigger:steer>, or <trigger:stop> if action is needed.]"},
            ]
            opts = {
                "id_slot": 1, "cache_prompt": True, "reasoning_budget": 0,
                **({"num_ctx": int(inputs["num_ctx"])} if inputs.get("num_ctx") else {}),
                **({"cache_session": str(inputs["session"])} if inputs.get("session") else {}),
                **({"kv_pool": str(inputs["kv_pool"])} if inputs.get("kv_pool") else {}),
                **({"temperature": inputs["temperature"]} if inputs.get("temperature") is not None else {}),
                **({"num_predict": int(inputs["max_tokens"])} if inputs.get("max_tokens") else {}),
            }
            if visible_parts:
                me.emit(ctx.step, {"type": "text", "text": "\n\n"})
            t_c0 = time.perf_counter()
            c_out = await providers.run(
                p, "chat",
                {**(b.get("body") or {}), "model": b["asset"], "messages": cont_msgs, "think": False, "options": opts},
                f"{me.id}.state_cont",
                on_event=lambda ev: me.emit(ctx.step, ev),
            )
            cont_ms = round((time.perf_counter() - t_c0) * 1000, 1)
            cont_raw = str(c_out.get("text") or "")
            cont_clean = strip_triggers(cont_raw)
            if cont_clean:
                visible_parts.append(cont_clean)
            fired.append({"kind": "state", "scope": scope, "build_ms": sb_ms, "cont_ms": cont_ms, "chars": len(state_txt)})
            me.note("trigger_state", step=ctx.step["id"], scope=scope, build_ms=sb_ms, cont_ms=cont_ms, usage=c_out.get("usage") or {})
            triggers = [t for t in triggers if t["kind"] != "state"] + [t for t in parse_triggers(cont_raw) if t["kind"] != "state"]

    # 2. Execute Action Triggers (task / reason / steer / stop / nudge)
    launched_kind = ""
    for tr in triggers:
        k, arg, attrs = tr["kind"], tr["arg"], tr["attrs"]
        if k in ("task", "reason") and not branch_rid:
            launched_kind = k
            branch_rid = await _launch_branch(av, me, inputs, k, arg)
            fired.append({"kind": k, "brief": arg[:120], "rid": branch_rid})
        elif k == "steer":
            ex = getattr(av, "executive", None)
            target = attrs.get("target") or attrs.get("rid") or "latest"
            if target in ("", "latest", "active"):
                act_rs = [r for r in sorted(av.director.runs.values(), key=lambda x: float(x.meta.get("created") or 0), reverse=True) if r.meta.get("state") in ("running", "stopping") and r.plan.get("id") in ("ai_user_branch", "tessa_branch") and (not cid or r.meta.get("notify_cid") == cid)]
                target = act_rs[0].id if act_rs else ""
            if ex and target and arg:
                res_st = ex.act_steer(target, arg, mode="inject", where="Slot 1 trigger steer")
                fired.append({"kind": "steer", "target": target, "ok": bool(res_st.get("ok"))})
        elif k == "stop":
            target = (arg or attrs.get("target") or "all").strip()
            stopped = []
            for r in list(av.director.runs.values()):
                if r.meta.get("state") in ("running", "stopping") and r.id != me.id and (target.lower() == "all" or r.id == target) and (not cid or r.meta.get("notify_cid") == cid):
                    av.director.stop(r.id, now=True)
                    stopped.append(r.id)
            fired.append({"kind": "stop", "target": target, "stopped": stopped})
        elif k == "nudge":
            ex = getattr(av, "executive", None)
            if ex:
                ex.interject(owner, cid, arg or "[Slot 1 trigger nudge] Check active branches/tasks now.", active_rid=me.id, priority=2)
                fired.append({"kind": "nudge", "ok": True})

    # 3. Honor explicit override / legacy script / legacy model route if no trigger already launched a branch
    if not branch_rid and (route.get("needs_task") or route.get("needs_reasoning")):
        kind = "task+reasoning" if route.get("needs_task") and route.get("needs_reasoning") else ("task" if route.get("needs_task") else "reasoning")
        branch_rid = await _launch_branch(av, me, inputs, kind, str(tp.get("last_user") or ""))
        fired.append({"kind": kind, "source": route.get("mode", "pre"), "rid": branch_rid})

    final_text = "\n\n".join(visible_parts).strip() or strip_triggers(raw_text)
    if not final_text and branch_rid:
        final_text = f"Started a parallel {launched_kind or 'task'} branch (`{branch_rid}`) — I'll update you as it progresses."
    if fired:
        me.note("triggers_fired", step=ctx.step["id"], triggers=fired)
    return {"branch_rid": branch_rid, "final_text": final_text, "triggers": fired}


# --- Fallback notify_main toolset for restricted identities (delegate & background disabled) ---

class BranchNotifyTools:
    """Exposes `notify_main` on Slot 2+ parallel branches even when `delegate` and `background` are closed in an identity's Reach (so `AgentTools` did not activate)."""
    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx

    async def open(self) -> str:
        return ""

    async def tools(self) -> list:
        if not self.ctx.run.meta.get("notify_cid"):
            return []
        from . import agent_loop as AL
        return [AL._tool(
            "notify_main",
            "Send a live progress update or milestone notice back to the primary interaction stream (Slot 1) while you keep working.",
            {
                "message": AL._p("string", "concise status or milestone update for Slot 1"),
                "urgent": AL._p("boolean", "true only if it should interrupt an active reply; default false"),
            },
            ["message"],
        )]

    async def call(self, name: str, a: dict):
        if name != "notify_main":
            return False, f"unknown tool {name!r}"
        ex = getattr(self.ctx.director.aviary, "executive", None)
        u, cid = self.ctx.run.meta.get("owner", ""), self.ctx.run.meta.get("notify_cid", "")
        if ex and ex.wake_main_cb and u and cid:
            lbl = self.ctx.run.meta.get("label") or self.ctx.run.id
            await ex.wake_main_cb(u, cid, f"[Progress from {lbl}]: {a.get('message', '')}", "recovery" if a.get("urgent") else "status")
            return True, '{"ok": true, "notified": true}'
        return False, "primary stream notification callback is not connected"

    async def close(self, status) -> dict:
        return {}


try:
    from . import agent_loop as _AL
    _AL.register_toolset(
        "branch_notify",
        BranchNotifyTools,
        lambda cfg: bool(cfg.get("branch_notify")) and not (cfg.get("_profile") or cfg.get("delegate") or cfg.get("background")),
    )
except Exception:
    pass
