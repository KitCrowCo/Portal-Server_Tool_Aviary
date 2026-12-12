"""router.py - sDAG-native 4-question Pre-Router & parallel branch launcher for an AI-as-User entity (`ai_user_turn.json`).
Slot layout:
  - Slot 0: Executive Function Loop (independent timed loop)
  - Slot 1: Primary Interaction Stream (interactive, non-thinking, no inline tools, static prefix for 100% KV reuse)
  - Slot 2+: Parallel Task / Reasoning Branches (thinking enabled, full granted tools, KV-cloned from Slot 1)

Ingress latency design (<3 s guaranteed):
  1. Sub-millisecond deterministic check catches obvious chat, attachments, interjections, and task/reasoning intents.
  2. For ambiguous longer messages, queries a dedicated `decide` / System One model (e.g. Kev-4B / Kev-9B on N0) if configured (single forward pass, ~15-100 ms, strict 2.2 s timeout). Never blocks Slot 1 on a heavy 26B prefill.
  3. `interactive_system` is kept 100% STATIC across turns so Slot 1's KV prefix is never invalidated; any per-turn dynamic notice is emitted as `turn_note` and appended after `talk`."""
import re, json, time, asyncio

STATIC_INTERACTIVE_ROLE = (
    "[Stream role: PRIMARY INTERACTIVE STREAM (Slot 1, non-thinking, no inline tools). "
    "This is your expressed human-paced voice (text and voice). Stay natural, direct, and responsive. "
    "When a trailing `[Turn note]` says a parallel branch was launched, acknowledge naturally in 1-2 sentences without simulating tool calls or fabricating results. "
    "When a trailing `[Turn note]` brings a `[Progress from ...]` ping or `[Background task update]`, summarize the real status, where to watch or review it, and any results or open questions concisely.]"
)

_TASK_RE = re.compile(
    r"\b("
    r"create|propose|edit|fix|refactor|write\s+(?:a\s+)?(?:file|plan|log|code|script|test)|"
    r"read\s+(?:the\s+)?(?:file|code|log|plan)|inspect|search\s+(?:the\s+)?(?:code|files|web|memory|knowledge)|"
    r"delegate|sub-?agent|background\s+task|start_task|task_status|stop_task|resume_task|"
    r"setup|set\s+up|project\s+folder|muninn|plan\.md|log\.md|overview\.md|space_write|space_list|"
    r"how(?:'s|\s+is)\s+(?:it|that|the\s+(?:task|run|agent|job|sub-?agent))\s+going|"
    r"check\s+(?:if|on|whether)\s+(?:the\s+)?(?:muninn|project|status|progress|task|run|files|code|logs|n\d)|"
    r"run\s+(?:the\s+)?(?:test|bench|pipeline|simulation|weaver)|"
    r"openpose|flux\s*2|animatic|world\s+lore|wiki\s+page"
    r")\b",
    re.I,
)
_REASON_RE = re.compile(
    r"\b("
    r"analy[sz]e|compare|trade-?off|architect|design\s+(?:a|the)|debug\s+why|root\s+cause|"
    r"derive|prove|calculate|physics|math|think\s+(?:hard|deeply|carefully|through)|"
    r"weigh|evaluate|critique|what\s+(?:could|might)\s+(?:go\s+wrong|break)"
    r")\b",
    re.I,
)
_SIMPLE_CHAT_RE = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank\s+you|ok|okay|got\s+it|sounds\s+good|good\s+(?:morning|night|evening)|"
    r"yes|no|sure|cool|nice|lol|haha|yep|nope|brb|wait|hold\s+on)[\s!.?]*$",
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
    """Sub-millisecond deterministic 4-question classification."""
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


async def route_message(aviary, content: str, files: list = None, main_busy: bool = False, active_branches: int = 0, use_model: bool = True, timeout_s: float = 2.2, decision_method: str = "auto", decision_model: str = "", main_binding: dict = None, route_override: str = "") -> dict:
    """Runs the 4-question Pre-Router (<3 s guaranteed, never streamed to chat) and records full dev telemetry (latency ms, questions/choices asked, raw model choice/probabilities, and fallback reason)."""
    t0_all = time.perf_counter()
    txt = str(content or "").strip()
    base = classify_fast(content, files=files, main_busy=main_busy, active_branches=active_branches)
    method = str(decision_method or "auto").strip().lower()
    base.update(method=method, model="", mode="fast_script", input_preview=txt[:160], instructions="", choices={}, choice="", probabilities=None, confidence=None, error="")

    ov = str(route_override or "").strip().lower()
    if ov in ("task", "tool", "tools"):
        base.update(needs_task=True, needs_reasoning=False, mode="override", choice="task", reason="user override: force tool branch", ms=0.0)
        return base
    if ov in ("reason", "reasoning"):
        base.update(needs_task=False, needs_reasoning=True, mode="override", choice="reason", reason="user override: force reasoning branch", ms=0.0)
        return base
    if ov in ("chat", "reply"):
        base.update(needs_task=False, needs_reasoning=False, mode="override", choice="chat", reason="user override: chat only", ms=0.0)
        return base

    if method == "script" or not use_model or base["needs_task"] or base["needs_reasoning"] or (method == "auto" and len(txt) < 35):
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
        place_ms = round((time.perf_counter() - t0) * 1000, 1)
        base["model"] = f"""{b["asset"]}@{p.get("name") or p["id"]}"""
        base["place_ms"] = place_ms
        res = await asyncio.wait_for(
            providers.run(p, "decide", {
                "model": b["asset"],
                "instructions": instructions,
                "state": state_str,
                "input": state_str,
                "choices": choices,
            }),
            timeout=max(0.5, timeout_s - (time.perf_counter() - t0)),
        )
        rd = res.get("result") or {}
        choice = str(rd.get("choice") or "").strip().lower()
        base.update(
            mode=str(rd.get("mode") or "decide"),
            choice=choice,
            probabilities=rd.get("probabilities"),
            confidence=rd.get("confidence"),
            node_ms=rd.get("ms"),
        )
        if choice == "task": base.update(needs_task=True, reason=f"decide({base['mode']}): task")
        elif choice == "reason": base.update(needs_reasoning=True, reason=f"decide({base['mode']}): reasoning")
        elif choice == "chat": base.update(reason=f"decide({base['mode']}): chat")
        base["ms"] = round((time.perf_counter() - t0) * 1000, 2)
    except Exception as e:
        base.update(error=f"{type(e).__name__}: {e}", reason=f"decide fallback ({type(e).__name__})", ms=round((time.perf_counter() - t0) * 1000, 2))
    return base


# --- sDAG Step Types (data-wired ordering; omitted keys leave downstream nodes unreached!) ---

async def step_ingress_route(config: dict, inputs: dict, ctx) -> dict:
    """sDAG ingress node: evaluates the latest user message and emits ONLY the active downstream keys.
    - `interactive_system` is ALWAYS static (`standing + STATIC_INTERACTIVE_ROLE`) so Slot 1's KV prefix stays 100% warm!
    - `turn_note` carries any dynamic per-turn notice (appended AFTER `talk` so KV prefix never invalidates).
    - `image_payload` emitted ONLY when pictures are attached.
    - `task_payload` emitted ONLY when a task/tool loop or deep reasoning branch is needed."""
    msgs = list(inputs.get("talk") or inputs.get("messages") or [])
    pics = list(inputs.get("pictures") or [])
    standing = str(inputs.get("standing") or "")
    last_user = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"), "")
    # Keep messages[0] pure `standing` (identical across Slot 1 and cloned Slot 2+ branches; Slot 1 is the default stream in entity_architecture.json)
    static_sys = standing.strip()

    av = ctx.director.aviary
    cid = ctx.run.meta.get("notify_cid") or ""

    # Background task updates / progress pings NEVER spawn another branch
    is_bg_wake = last_user.lstrip().startswith("[Background task update") or last_user.lstrip().startswith("[Progress from ")
    if is_bg_wake:
        route = {"has_attachment": False, "has_image": False, "interject": False, "needs_task": False, "needs_reasoning": False, "reason": "background task update (reply only)", "ms": 0.0}
        ctx.run.note("ingress_route", step=ctx.step["id"], **route)
        return {
            "route": route,
            "interactive_system": static_sys,
            "turn_note": "[Turn note: A parallel branch or sub-agent just reported its result/progress above. Summarize it clearly and concisely for the user (including exact files created/proposed and open questions). Do not re-run the task.]",
        }

    active_branches = sum(1 for r in av.director.runs.values() if r.meta.get("state") in ("running", "stopping") and r.meta.get("notify_cid") == cid and r.plan.get("id") in ("ai_user_branch", "tessa_branch"))
    route = await route_message(av, last_user, files=pics, main_busy=False, active_branches=active_branches, use_model=bool(config.get("use_model", True)), decision_method=str(inputs.get("decision_method") or "auto"), decision_model=str(inputs.get("decision_model") or ""), main_binding=(ctx.run.meta.get("bound") or {}).get("main"), route_override=str(inputs.get("route_override") or ""))
    ctx.run.note("ingress_route", step=ctx.step["id"], **route)

    turn_note = ""
    if route["needs_task"] or route["needs_reasoning"]:
        kind = "task+reasoning" if route["needs_task"] and route["needs_reasoning"] else ("task/tool" if route["needs_task"] else "deep reasoning")
        turn_note = f"[Turn note: The sDAG has ALREADY launched a parallel {kind} branch (with full tools) to execute this request asynchronously. Reply in 1-2 natural sentences confirming you started it and will report back when it finishes.]"

    out = {
        "route": route,
        "interactive_system": static_sys,
        "turn_note": turn_note,
    }
    if pics:
        out["image_payload"] = pics
    if route["needs_task"] or route["needs_reasoning"]:
        out["task_payload"] = {"route": route, "last_user": last_user[:240]}
    return out
step_ingress_route.warm = True


async def step_spawn_branch(config: dict, inputs: dict, ctx) -> dict:
    """sDAG branch node: triggered ONLY when `task_payload` is emitted by `ingress_route`.
    Launches `ai_user_branch` asynchronously on Slot 2+ (KV-cloned from Slot 1) via `aviary.beside()`."""
    av, me = ctx.director.aviary, ctx.run
    tp = inputs.get("task_payload") or {}
    route = tp.get("route") or {}
    slot = _next_branch_slot()
    kind = "task+reasoning" if route.get("needs_task") and route.get("needs_reasoning") else ("task" if route.get("needs_task") else "reasoning")
    standing = str(inputs.get("standing") or "").strip()
    branch_note = f"""[Stream role: PARALLEL {kind.upper()} BRANCH (Slot {slot}, thinking enabled, full granted tools). Cloned from Slot 1's prepared conversation state; Slot 1 already acknowledged the user and remains free. Execute granted tools directly, use `delegate` (async background by default) if granted for heavy/specialized sub-tasks, use `notify_main` for notable starts or mid-stream milestones, Work incrementally: every 2-4 reads, save verified findings into `notes` / `LOG.md` or stage an incremental in-place edit (`propose_edit` / `project_propose`) and refine it across rounds instead of waiting until the end. Call `finish` with concrete verified paths, proposals, and open questions - completion automatically wakes Slot 1.]"""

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
    prio = 0   # background/parallel branches stay in normal class (0) so Slot 1 interactive (>=1) always outranks them
    label = f"""{kind}: {tp.get("last_user", "")[:45]}"""
    st = await av.beside(me, rid, plan, b_in, {"main": "main"}, label=label, priority=prio)
    r = av.director.runs[rid]
    r.meta.update(by=f"""ai:{inputs.get("reach") or "tessa"}""", tool="ai_user_branch", branch_slot=slot)
    me.note("branch_spawned", step=ctx.step["id"], branch_rid=rid, slot=slot, kind=kind, state=st)
    return {"branch_rid": rid}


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
