"""router.py - True Inline Trigger Commands & Self-Branching Launcher for an AI-as-User entity (ai_user_turn.json).

Slot layout:
  - Slot 0: Executive Function Loop (independent timed loop)
  - Slot 1: Primary Interaction Stream (interactive, non-thinking, lightweight inline trigger tags)
  - Slot 2+: Parallel Task / Reasoning Branches (forked directly from Slot 1's KV cache with full granted tools)

How triggers work (not tool calls):
  - `<trigger:task>` (bare, `<trigger:task/>`, or `<trigger:task>what this one does</trigger:task>`, one for each separate piece of work, up to `most_tasks` in a reply):
    Forks the stream itself onto Slot 2+ (cloning Slot 1's live KV cache INCLUDING the assistant turn that emitted `<trigger:task>`).
    Slot 1 finishes talking freely; Slot 2+ receives a brief confirmation that it is now in a parallel loop slot with its tools and continues directly.
  - `<trigger:state>SCOPE</trigger:state>`:
    Slot 1 may speak naturally before it (e.g. "Let me check what's running... <trigger:state>status</trigger:state>").
    Portal builds a deterministic compact state block (<5 ms) and immediately runs the continuing Slot 1 turn (<1 s read on warm KV).
  - `<trigger:steer target="latest">note</trigger:steer>`, `<trigger:stop>all</trigger:stop>`, `<trigger:nudge/>`:
    Immediate control triggers for running branches and Slot 0.
  - Conversation Tree Preservation:
    `model_raw_text` and `state_exchange` keep exact trigger tokens & state blocks inside the model's conversation history so Slot 1's KV cache never invalidates between turns, while `final_text` / `media.plain` hide raw tags from human display and TTS."""
import re, json, time, uuid, asyncio
from pathlib import Path
from . import agents
from .reach import PRIMARY

# --- Trigger Tag Parser ---
# Supports:
#   1. Paired tags:      <trigger:state>status</trigger:state>, <trigger:steer target="latest">note</trigger:steer>
#   2. Self-closing:     <trigger:task/>, <trigger:nudge/>
#   3. Bare open tags:   <trigger:task>, <trigger:nudge>, <trigger:stop> (no closing tag needed!)

_TRIG_CLOSED_RE = re.compile(
    r"""<trigger(?:\s*:\s*([a-z_]+)|\s+name\s*=\s*["']([a-z_]+)["'])([^>]*?)(?:/>|>((?:(?!<trigger\b).)*?)</trigger(?:\s*:\s*[a-z_]+)?>)""",
    re.I | re.S,
)
_TRIG_BARE_RE = re.compile(
    r"""<trigger(?:\s*:\s*(task|reason|nudge|stop|state|steer)|\s+name\s*=\s*["'](task|reason|nudge|stop|state|steer)["'])([^>]*?)>""",
    re.I,
)
_ATTR_RE = re.compile(r"""([a-z_]+)\s*=\s*["']([^"']*)["']""", re.I)

def parse_triggers(text: str) -> list:
    """Extracts lightweight trigger commands from Slot 1 output in exact textual order: [{"kind", "arg", "attrs"}]."""
    raw = str(text or "")
    found, spans = [], []
    for m in _TRIG_CLOSED_RE.finditer(raw):
        spans.append((m.start(), m.end()))
        kind = (m.group(1) or m.group(2) or "").strip().lower()
        attr_s = m.group(3) or ""
        body = (m.group(4) or "").strip()
        attrs = {k.lower(): v.strip() for k, v in _ATTR_RE.findall(attr_s)}
        if not kind and "name" in attrs:
            kind = attrs["name"].lower()
        if kind in ("branch", "tool", "tools", "reason"):
            kind = "task"
        if kind in ("state", "task", "steer", "stop", "nudge"):
            arg = body or attrs.get("brief") or attrs.get("scope") or attrs.get("value") or ""
            found.append((m.start(), {"kind": kind, "arg": arg, "attrs": attrs}))
    for m in _TRIG_BARE_RE.finditer(raw):
        if any(a <= m.start() < b for a, b in spans):
            continue
        kind = (m.group(1) or m.group(2) or "").strip().lower()
        attrs = {k.lower(): v.strip() for k, v in _ATTR_RE.findall(m.group(3) or "")}
        if kind == "reason":
            kind = "task"
        arg = attrs.get("brief") or attrs.get("scope") or attrs.get("value") or ""
        found.append((m.start(), {"kind": kind, "arg": arg, "attrs": attrs}))
    return [item for _, item in sorted(found, key=lambda x: x[0])]

_BRANCH_SEQ = [0]
_BG_TASKS: set = set()

def _spawn_bg(coro):
    """Fire-and-forget background task holder (strong reference until done; never blocks Slot 1)."""
    t = asyncio.create_task(coro)
    _BG_TASKS.add(t)
    t.add_done_callback(_BG_TASKS.discard)
    return t

def _served_slots(av, binding: dict) -> int:
    """How many slots the server of a bound model has, as its machine last said; 0 when that is not known."""
    rows = ((av.seen.rows.get(f"""{binding.get("provider")}:services""") or {}).get("value") or {}).get("services") or []
    return next((int(s.get("slots") or 0) for s in rows if s.get("status") == "up" and s.get("model") == binding.get("asset")), 0)

def _next_branch_slot(av, me) -> int:
    """The worker slot for a new branch: a free one among those the server has beyond Slot 0 (executive) and Slot 1 (live conversation); with all of them busy, the next in turn (the machine lets it wait for that slot)."""
    pool = range(2, max(3, _served_slots(av, (me.meta.get("bound") or {}).get("main") or {}) or 8))
    taken = {r.meta.get("branch_slot") for r in av.director.runs.values() if r.meta.get("state") in ("new", "running", "stopping")}
    _BRANCH_SEQ[0] += 1
    return next((x for x in pool if x not in taken), pool[(_BRANCH_SEQ[0] - 1) % len(pool)])


def route_of(override: str = "") -> dict:
    """How a message is taken: answered on Slot 1, whose own inline triggers decide what else happens; or, once, as the person set it for this message: task (a branch starts at once) or chat (nothing starts)."""
    once = str(override or "").strip().lower()
    if once not in ("task", "chat"): return {"mode": "triggers", "choice": "live_slot1", "needs_task": False, "reason": "its own triggers decide"}
    return {"mode": "override", "choice": once, "needs_task": once == "task", "reason": "set for this message: a branch starts at once" if once == "task" else "set for this message: chat only"}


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

    for r in [av.director.runs[x] for x in sorted(want) if x in av.director.runs and av.director.runs[x].meta.get("owner") == owner]:   # a run named by its id: all it came to
        said, files = str(r.data.get("summary") or r.data.get("text") or "").strip(), r.data.get("proposed") if isinstance(r.data.get("proposed"), list) else []
        parts.append("\n".join(x for x in (f"""Run {r.id} [{r.meta.get("state", "")}]: {r.meta.get("label") or r.plan.get("name") or r.id}""", said[:8000] or "(it wrote no summary)", f"""Proposed: {", ".join(map(str, files))}""" if files else "", f"""Error: {r.meta["error"]}""" if r.meta.get("error") else "") if x))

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
                lines = [f"""  - {p["slug"]} ({p["name"] or p["slug"]}; access: {pr.mask_level(p["slug"], f"ai:{account}", owner)})""" for p in ps[:14]]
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
        try:
            tp_dir = Path("./data/corvid/temp_pool") / Path(str(owner or "guest")).name
            if tp_dir.is_dir():
                tfs = sorted((x for x in tp_dir.rglob("*") if x.is_file() and not any(q.startswith(".") for q in x.relative_to(tp_dir).parts)), key=lambda x: x.stat().st_mtime, reverse=True)
                if tfs:
                    parts.append("Center Temp Pool (" + str(len(tfs)) + " file(s)): " + ", ".join(f"{x.relative_to(tp_dir).as_posix()} ({max(1, x.stat().st_size // 1024)}KB)" for x in tfs[:12]))
        except Exception:
            pass

    return "\n\n".join(parts)[:1800] or "(no state data available)"


# --- sDAG Step Types ---

def _reported(text: str) -> bool: return text.lstrip().startswith(("[Background task update", "[Progress from ", "[State block ("))   # a message the portal wrote, not a person

def _by_itself(talk: list) -> int:
    """How many answers to reports have started something since a person last wrote."""
    since = talk[next((i for i in range(len(talk) - 1, -1, -1) if talk[i].get("role") == "user" and not _reported(str(talk[i].get("content") or ""))), -1) + 1:]
    first = next((i for i, m in enumerate(since) if m.get("role") == "user"), len(since))
    return sum(m.get("role") == "assistant" and "<trigger:" in str(m.get("content") or "") for m in since[first:])

async def step_ingress_route(config: dict, inputs: dict, ctx) -> dict:
    """Takes a message in without delay: Slot 1 answers it and starts branches or asks for state with its own triggers."""
    msgs = list(inputs.get("talk") or inputs.get("messages") or [])
    pics = list(inputs.get("pictures") or [])
    standing = str(inputs.get("standing") or "")
    last_user = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"), "")
    static_sys = standing.strip()

    av = ctx.director.aviary

    if _reported(last_user):
        route = {"mode": "bg_wake", "choice": "chat", "needs_task": False, "reason": "background task update (reply only)"}
        ctx.run.note("ingress_route", step=ctx.step["id"], **route)
        return {
            "route": route,
            "interactive_system": static_sys,
            "turn_note": "[Turn note: A parallel branch or state block just reported above. Reply concisely if helpful, or reply empty if the report already said everything needed. Do not emit <trigger:task> unless follow-up work is clearly needed.]",
            "direct_images": [],   # the frame step needs it: without it the reply is never reached and the report is answered by nobody
            "task_payload": {"mode": "triggers", "route": route, "last_user": "follow-up"},   # so that a trigger in the answer to a report is heard too
        }

    route = route_of(inputs.get("route_override"))
    ctx.run.note("ingress_route", step=ctx.step["id"], **route)

    turn_note = ""
    if route["needs_task"]:
        turn_note = "[Turn note: A parallel branch (with full tools and thinking) is launching asynchronously on Slot 2+. Reply briefly confirming you are working on it and will report back.]"

    direct_images = []
    seen_text = ""
    if pics:
        main_b = (ctx.run.meta.get("bound") or {}).get("main") or {}
        main_pid, main_asset = str(main_b.get("provider") or ""), str(main_b.get("asset") or "")
        main_has_vision = False
        try:
            for ast_m in ((getattr(av.seen, "rows", {}) or {}).get(f"{main_pid}:assets", {}).get("value") or []):
                if isinstance(ast_m, dict) and ast_m.get("name") == main_asset and "vision" in [str(c).lower() for c in (ast_m.get("capabilities") or [])]:
                    main_has_vision = True
                    break
            if not main_has_vision and hasattr(av, "resources"):
                for m_r in av.resources.models():
                    if "vision" in [str(c).lower() for c in ((m_r.get("facts") or {}).get("capabilities") or [])]:
                        if any(cp.get("grp") == main_pid and cp.get("name") == main_asset for cp in (m_r.get("copies") or [])):
                            main_has_vision = True
                            break
        except Exception:
            pass
        if main_has_vision:
            # Native projector on main model: pass images directly into Slot 1's user message on Turn 1!
            direct_images = pics
            ctx.run.note("direct_vision", step=ctx.step["id"], count=len(pics), asset=main_asset)
        else:
            # No projector on main model: run `eyes` (vision) role now so Slot 1 sees the description on Turn 1!
            try:
                from . import roles as _R, providers as _PR
                eb = (ctx.run.meta.get("bound") or {}).get("eyes")
                if not eb:
                    eb = await _R.place(av.lib, "eyes", {"needs": ["vision"]}, _R.candidates(av.lib, "eyes", ["default"]), None, {}, str(ctx.run.meta.get("owner") or ""))
                if eb:
                    ep = av.lib.get("provider", eb["provider"])
                    vr = await _PR.run(ep, "vision", {"model": eb["asset"], "messages": [{"role": "user", "content": "Describe everything concretely visible in the attached image(s), including any readable text, labels, or numbers.", "images": pics}], "think": False})
                    seen_text = str(vr.get("text") or "").strip()
                    if seen_text:
                        note_v = f"[As read from attached image(s) via {eb.get('asset')}]: {seen_text}"
                        turn_note = f"{turn_note}\n\n{note_v}".strip() if turn_note else note_v
            except Exception as e:
                ctx.run.note("direct_vision_fallback_err", step=ctx.step["id"], error=f"{type(e).__name__}: {e}")

    out = {"route": route, "interactive_system": static_sys, "turn_note": turn_note, "direct_images": direct_images}
    if seen_text:
        out["seen_text"] = seen_text
    if route["mode"] == "triggers" or route["needs_task"]:
        out["task_payload"] = {"mode": route["mode"], "route": route, "last_user": last_user[:300]}
    return out
step_ingress_route.warm = True


def _launch_branch(av, me, inputs: dict, fork_msgs: list, label_hint: str = "", part: str = "", beside: list = ()) -> str:
    """TRUE fire-and-forget branch fork onto Slot 2+: the run is made at once (its slot is taken from then on, so several started by one reply spread out) and placed in the background, so NOTHING blocks Slot 1. part: what this branch does, when the reply said it; beside: what the others started with it do.
    Any launch/placement failure is handed cleanly to Slot 0 Executive (`on_run_failed`)."""
    slot = _next_branch_slot(av, me)
    standing = str(inputs.get("standing") or "").strip()
    others = "; ".join(beside)
    branch_confirm = f"""[Stream role: PARALLEL BRANCH (Slot {slot}, cloned from Slot 1). Confirmed: you are now in a headless background tool/reasoning loop slot with your full granted tools while Slot 1 stays free for conversation. IMPORTANT: The user CANNOT see or reply to plain text you write here - NEVER ask the user follow-up questions in plain text. Work incrementally, and as soon as your work/proposals are done, call finish(status='done', summary='...') immediately (put any questions or next-step suggestions for the user inside summary).{f" YOUR PART: {part}" if part else ""}{f" Started beside you and not yours to do: {others}" if others else ""}]"""
    b_ctx = int(inputs.get("branch_num_ctx") or 0) or int(inputs.get("num_ctx") or 32768)
    b_in = {
        "messages": list(fork_msgs),
        "system": standing,
        "branch_note": branch_confirm,
        "blocks": [],
        "fill": dict(inputs.get("fill") or {}),
        "known": list(inputs.get("known") or []),
        "reach": str(inputs.get("reach") or PRIMARY),
        "rounds": int(inputs.get("branch_rounds") or 40),
        **{k: int(inputs[f"branch_{k}"]) for k in ("think_tokens", "reply_tokens") if inputs.get(f"branch_{k}") is not None},
        "num_ctx": b_ctx,
        "kv_pool": str(inputs.get("kv_pool") or ""),
        "think": True,
        "id_slot": slot,
        "kv_clone_from": 1,
        "session": f"""{inputs.get("session") or "entity"}-b{slot}""",
    }
    plan = av.lib.get("pipeline", "ai_user_branch")
    rid = f"""br-{me.id[-8:]}-s{slot}-{uuid.uuid4().hex[:4]}"""
    label = f"""branch: {(label_hint or (inputs.get("task_payload") or {}).get("last_user") or "")[:45]}"""
    owner = str(me.meta.get("owner") or "")
    cid = str(me.meta.get("notify_cid") or "")
    acct = str(inputs.get("reach") or PRIMARY)

    def _failed(e: Exception):
        err = f"{type(e).__name__}: {e}"
        me.note("branch_launch_failed", branch_rid=rid, slot=slot, error=err)
        if ex := getattr(av, "executive", None): ex.on_run_failed(rid, label, f"Branch launch failed: {err}", user=owner, cid=cid)

    async def _do_launch():
        try:
            await av.go(rid)
            me.note("branch_spawned", branch_rid=rid, slot=slot, label=label, state=av.director.runs[rid].meta["state"])
            if owner and (_push := (getattr(av, "env", None) or {}).get("push_to_client")): await _push(owner, {"t": "trigger", "event": "cv-changed", "detail": {"tags": ["tessa:tasks", "tessa:status"]}})
        except Exception as e: _failed(e)

    try: av._made(me, rid, plan, b_in, {"main": "main"}, priority=0, started_by=me.id, label=label, by=f"ai:{acct}", tool="ai_user_branch", branch_slot=slot)
    except Exception as e:
        _failed(e)
        return rid
    _spawn_bg(_do_launch())
    return rid


async def step_spawn_branch(config: dict, inputs: dict, ctx) -> dict:
    """Post-reply trigger dispatcher & self-branching launcher:
    1. Parses inline triggers emitted by Slot 1 (`state`, `task`, `steer`, `stop`, `nudge`); a reply may hold several.
    2. On `<trigger:state>SCOPE</trigger:state>`: builds compact deterministic state block (<5 ms),
       runs ONE fast continuation on Slot 1 (<1 s warm KV read), and preserves the full `state_exchange`
       so Slot 1's KV tree stays byte-exact on future turns.
    3. On each `<trigger:task>` (bare or paired): forks a Slot 2+ of its own directly from the EXACT conversation tree
       including Slot 1's triggering assistant message (cloned KV from Slot 1!).
    4. Returns `final_text` (clean for human/TTS), `model_raw_text` (exact raw text for model history),
       and `state_exchange` (exact multi-turn state continuation for model history)."""
    av, me = ctx.director.aviary, ctx.run
    tp = inputs.get("task_payload") or {}
    route = tp.get("route") or {}
    raw_text = str(inputs.get("text") or "")
    owner = str(me.meta.get("owner") or "")
    cid = str(me.meta.get("notify_cid") or "")
    acct = str(inputs.get("reach") or PRIMARY)

    # Parse triggers strictly from THIS turn's newly generated raw_text (historical messages are NEVER re-triggered!)
    fired = []
    branch_rid = ""
    triggers = parse_triggers(raw_text)
    if triggers and route.get("mode") == "bg_wake" and _by_itself(list(inputs.get("talk") or [])) >= int(inputs.get("follow_ups") if inputs.get("follow_ups") not in (None, "") else 3):
        me.note("triggers_held", step=ctx.step["id"], triggers=[t["kind"] for t in triggers])
        fired.append({"kind": "held back until you write"})
        triggers = []
    fork_msgs = list(inputs.get("talk") or inputs.get("messages") or [])
    if raw_text.strip():
        fork_msgs.append({"role": "assistant", "content": raw_text})

    # 1. Non-blocking State-Block Trigger: builds compact state block in <5 ms and queues it visibly into chat (Slot 1 finishes immediately!)
    if scopes := [t["arg"] or "all" for t in triggers if t["kind"] == "state"]:
        scope, t_sb0 = ",".join(dict.fromkeys(scopes)), time.perf_counter()
        state_txt = build_state_block(av, owner, cid, acct, scope=scope, talk=inputs.get("talk") or [])
        sb_ms = round((time.perf_counter() - t_sb0) * 1000, 1)
        ex = getattr(av, "executive", None)
        if ex and ex.wake_main_cb and owner and cid:
            _spawn_bg(ex.wake_main_cb(owner, cid, f"[State block ({scope})]:\n{state_txt}", "state_block"))
        fired.append({"kind": "state", "scope": scope, "build_ms": sb_ms, "chars": len(state_txt)})
        me.note("trigger_state", step=ctx.step["id"], scope=scope, build_ms=sb_ms, chars=len(state_txt))

    # 2. Steer, stop and nudge, in the order they were written, before anything new starts: "stop all" means what ran until now
    for tr in triggers:
        k, arg, attrs = tr["kind"], tr["arg"], tr["attrs"]
        if k == "steer":
            ex = getattr(av, "executive", None)
            target = attrs.get("target") or attrs.get("rid") or "latest"
            if target in ("", "latest", "active"):
                act_rs = [r for r in sorted(av.director.runs.values(), key=lambda x: float(x.meta.get("created") or 0), reverse=True) if r.meta.get("state") in ("running", "stopping") and r.plan.get("id") == "ai_user_branch" and (not cid or r.meta.get("notify_cid") == cid)]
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

    # 3. Tasks: one branch for each piece of work the reply named. Tags without a text of their own all mean the same thing, "what was just asked", and start one branch
    parts = list(dict.fromkeys(t["arg"] for t in triggers if t["kind"] == "task"))
    parts = [p for p in parts if p] or parts
    most = int(inputs.get("most_tasks") or 4)
    for p in parts[:most]:
        rid = _launch_branch(av, me, inputs, fork_msgs, label_hint=p or str(tp.get("last_user") or ""), part=p, beside=[x for x in parts[:most] if x != p])
        branch_rid = branch_rid or rid
        fired.append({"kind": "task", "rid": rid, **({"note": p[:80]} if p else {})})
    if parts[most:]:
        me.note("triggers_left_out", step=ctx.step["id"], most=most, left_out=parts[most:])
        if ex := getattr(av, "executive", None): ex.on_run_failed(me.id, "tasks over the limit", f"""One reply may start {most} tasks (most_tasks); not started: {"; ".join(parts[most:])}""", user=owner, cid=cid)

    # 4. A branch the person asked for with this message, when no trigger started one already
    if not branch_rid and route.get("needs_task"):
        branch_rid = _launch_branch(av, me, inputs, fork_msgs, label_hint=str(tp.get("last_user") or ""))
        fired.append({"kind": "task", "source": route["mode"], "rid": branch_rid})

    # Keep triggers VISIBLE in chat (TTS strips them separately in media.py) so Stream 1 chat matches exact model history 1:1!
    final_text = raw_text.strip()
    if fired:
        me.note("triggers_fired", step=ctx.step["id"], triggers=fired)
    return {
        "branch_rid": branch_rid,
        "final_text": final_text,
        "model_raw_text": raw_text,
        "state_exchange": None,
        "triggers": fired,
    }


# --- Fallback notify_main toolset for restricted identities (delegate & background disabled) ---

class BranchNotifyTools:
    """Exposes `notify_main` on Slot 2+ parallel branches even when `delegate` and `background` are closed in an identity's Reach (so `AgentTools` did not activate)."""
    def __init__(self, cfg, ctx): self.ctx = ctx
    async def open(self) -> str: return ""
    async def tools(self) -> list: return [agents.notify_tool()] if self.ctx.run.meta.get("notify_cid") else []
    async def call(self, name: str, a: dict): return await agents.notify(self.ctx, a)
    async def close(self, status) -> dict: return {}


# --- Center Collab Temp Pool Toolset (for Slot 2+ branches & delegated sub-agents; never on Slot 0 Executive) ---

_TPOOL_IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}

class TempPoolTools:
    """Gives Slot 2+ branches & delegated sub-agents direct access to the user's Center Collab Temp Staged Pool (`data/corvid/temp_pool/<owner>/`)."""
    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx
        self.owner = str(ctx.run.meta.get("owner") or "")
        self.root = (Path("./data/corvid/temp_pool") / Path(self.owner or "guest").name).resolve()

    def _safe(self, name: str) -> Path:
        """A file of the pool by its name there, folders included ("drafts/plan.md"). A bare name that only one folder holds is found in it."""
        clean = str(name or "").strip().replace("\\", "/").strip("/")
        p = (self.root / clean).resolve()
        if not clean or self.root not in p.parents or any(x.startswith(".") for x in p.relative_to(self.root).parts): raise ValueError("give a file name inside the temp pool")
        return same[0] if not p.exists() and "/" not in clean and len(same := [x for x in self._files() if x.name == clean]) == 1 else p

    def _files(self) -> list:
        """Every file of the pool, newest first, without hidden ones."""
        return sorted((x for x in self.root.rglob("*") if x.is_file() and not any(q.startswith(".") for q in x.relative_to(self.root).parts)), key=lambda x: x.stat().st_mtime, reverse=True) if self.root.is_dir() else []

    def _rel(self, p: Path) -> str: return p.relative_to(self.root).as_posix()
    def _shown(self, *tags): _spawn_bg(self.ctx.director.aviary.env["push_to_client"](self.owner, {"t": "trigger", "event": "cv-changed", "detail": {"tags": list(tags or ("temp_pool",))}}))

    def _read_text(self, p: Path) -> str:
        bi = ((getattr(self.ctx.director.aviary, "env", None) or {}).get("tools") or {}).get("built_ins")
        if bi and hasattr(bi, "extract_file_text"):
            t = bi.extract_file_text(p)
            if t: return t
        try: return p.read_bytes().decode("utf-8")
        except UnicodeDecodeError: return "[binary file - no plain text could be extracted]"

    async def open(self) -> str:
        if not (fs := sorted(self._rel(x) for x in self._files())): return ""
        return f"""Center Temp Pool (staged in-process files): {", ".join(fs[:16])}. Use temp_pool_list, temp_pool_read, temp_pool_search, temp_pool_see (for images), or temp_pool_write. Folders keep it sorted (a name may be "folder/file"): one folder per piece of work. What is finished and worth keeping goes to its lasting place with temp_pool_save."""

    async def tools(self) -> list:
        from . import agent_loop as AL
        return [
            AL._tool("temp_pool_list", "List all staged files in the user's Center Collab Temp Pool with sizes and token estimates.", {}, [], read_only=True),
            AL._tool("temp_pool_read", "Read extracted text of a file in the Center Collab Temp Pool (supports start/chars slicing for large files).", {"name": AL._p("string", "file name from temp_pool_list"), "start": AL._p("integer", "start character offset (default 0)"), "chars": AL._p("integer", "characters to read (default 12000)")}, ["name"], read_only=True),
            AL._tool("temp_pool_search", "Search lines in one or all text files in the Center Collab Temp Pool (case-insensitive).", {"query": AL._p("string", "text to find"), "name": AL._p("string", "optional file name (empty = search all temp pool files)")}, ["query"], read_only=True),
            AL._tool("temp_pool_write", "Write or update an in-process working file/artifact in the Center Collab Temp Pool (immediately visible in Center Workspace).", {"name": AL._p("string", "file name, with its folder: e.g. garden plan/analysis.md"), "content": AL._p("string", "full text content")}, ["name", "content"]),
            AL._tool("temp_pool_delete", "Delete a file of the Temp Pool for good. The pool is scratch space for both of you: delete what is finished with, and ask first about a file the person put there and did not mention.", {"name": AL._p("string", "file name from temp_pool_list")}, ["name"]),
            AL._tool("temp_pool_move", "Sort the Temp Pool: move or rename one of its files inside the pool. A name that is taken is refused.", {"name": AL._p("string", "file name from temp_pool_list"), "to": AL._p("string", "its new name, with its folder: garden plan/analysis.md")}, ["name", "to"]),
            AL._tool("temp_pool_save", "Put a finished file of the Temp Pool in its lasting place in a file space you were granted (mine: the person's own files). It waits there for the person's yes unless the space takes files directly; the pool keeps its copy until then.", {"name": AL._p("string", "file name from temp_pool_list"), "space": AL._p("string", "space id, e.g. mine or common"), "path": AL._p("string", "path in that space, with its folder")}, ["name", "space", "path"]),
            AL._tool("temp_pool_see", "Inspect an image file in the Center Collab Temp Pool using the vision (eyes) model.", {"name": AL._p("string", "image file name from temp_pool_list"), "question": AL._p("string", "what to inspect or read in the image")}, ["name"], read_only=True),
        ]

    async def call(self, name: str, a: dict):
        if name == "temp_pool_list":
            out = []
            for f in self._files():
                st = f.stat()
                is_img = f.suffix.lower() in _TPOOL_IMG_EXT
                out.append({"name": self._rel(f), "bytes": st.st_size, "kind": "image" if is_img else "text", "est_tokens": 0 if is_img else max(1, st.st_size // 4)})
            return True, json.dumps(out, ensure_ascii=False)
        if name == "temp_pool_read":
            p = self._safe(a.get("name"))
            if not p.is_file(): return False, f"no file {p.name!r} in temp pool"
            if p.suffix.lower() in _TPOOL_IMG_EXT: return False, f"{p.name} is an image - call temp_pool_see(name={self._rel(p)!r}) instead"
            txt = self._read_text(p)
            st_i, ch_n = max(0, int(a.get("start") or 0)), max(1, int(a.get("chars") or 12000))
            return True, f"{txt[st_i:st_i + ch_n]}\n[{max(0, len(txt) - st_i - ch_n)} more chars after this; total {len(txt)} chars]"
        if name == "temp_pool_search":
            q = str(a.get("query") or "").strip().lower()
            if not q: return False, "query is empty"
            targets = [self._safe(a["name"])] if a.get("name") else [x for x in self._files() if x.suffix.lower() not in _TPOOL_IMG_EXT]
            hits = []
            for p in targets:
                if not p.is_file(): continue
                for ln_no, ln in enumerate(self._read_text(p).splitlines(), 1):
                    if q in ln.lower():
                        hits.append(f"{self._rel(p)}:{ln_no}: {ln[:220]}")
                        if len(hits) >= 60: break
                if len(hits) >= 60: break
            return True, "\n".join(hits) or "(no matches)"
        if name == "temp_pool_write":
            p = self._safe(a.get("name"))
            p.parent.mkdir(parents=True, exist_ok=True)
            txt = str(a.get("content") or "")
            p.write_text(txt, encoding="utf-8")
            self._shown()
            return True, json.dumps({"written": self._rel(p), "chars": len(txt), "location": "center_temp_pool"})
        if name == "temp_pool_delete":
            p = self._safe(a.get("name"))
            if not p.is_file(): return False, f"no file {p.name!r} in temp pool"
            p.unlink()
            self._shown()
            return True, json.dumps({"deleted": str(a.get("name"))})
        if name == "temp_pool_move":
            p, to = self._safe(a.get("name")), (self.root / str(a.get("to") or "").strip("/ ")).resolve()
            if not p.is_file(): return False, f"no file {a.get('name')!r} in temp pool"
            if self.root not in to.parents or any(x.startswith(".") for x in to.relative_to(self.root).parts): return False, "give its new name inside the pool"
            if to.exists(): return False, f"{self._rel(to)} exists already: choose another name, or delete it first if it is finished with"
            to.parent.mkdir(parents=True, exist_ok=True)
            p.rename(to)
            if p.parent != self.root and not any(p.parent.iterdir()): p.parent.rmdir()
            self._shown()
            return True, json.dumps({"moved": self._rel(to)})
        if name == "temp_pool_save":
            p, sid, rel, av = self._safe(a.get("name")), str(a.get("space") or ""), str(a.get("path") or "").strip("/ "), self.ctx.director.aviary
            granted = [str(x) for x in (self.cfg.get("files") if isinstance(self.cfg.get("files"), list) else [self.cfg.get("files")]) if x]
            if not p.is_file(): return False, f"no file {a.get('name')!r} in temp pool"
            if sid not in granted: return False, f"the space {sid!r} is not granted to this work (granted: {', '.join(granted) or 'none'})"
            if not rel: return False, "give the path it is to have in that space"
            fm, shadow = av.space(sid, self.owner)
            data, to, who = p.read_bytes(), fm.resolve(rel), f"ai:{self.cfg.get('reach') or PRIMARY}"
            if av.lib.get("space", sid).get("direct") and not to.exists():
                fm.write_bytes(rel, data)
                return True, json.dumps({"saved": rel, "space": sid})
            try: shadow.stage(rel, data.decode("utf-8"), author=who)
            except UnicodeDecodeError: shadow.stage_binary(rel, data, author=who)
            self._shown("review", "approvals")
            return True, json.dumps({"proposed": rel, "space": sid, "note": "it waits for the person's yes under Review; it is not saved yet"})
        if name == "temp_pool_see":
            p = self._safe(a.get("name"))
            if not p.is_file(): return False, f"no file {p.name!r} in temp pool"
            if p.suffix.lower() not in _TPOOL_IMG_EXT: return False, f"{p.name} is not an image - call temp_pool_read instead"
            import io as _io, base64 as _b64
            from PIL import Image, ImageOps
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            im.thumbnail((1600, 1600))
            buf = _io.BytesIO(); im.save(buf, "JPEG", quality=90)
            img_b64 = _b64.b64encode(buf.getvalue()).decode()
            av = self.ctx.director.aviary
            from . import roles, providers
            try:
                b = await roles.place(av.lib, "eyes", {"needs": ["vision"]}, roles.candidates(av.lib, "eyes", ["default"]), None, {}, self.owner)
            except Exception:
                b = (self.ctx.run.meta.get("bound") or {}).get("main")
            if not b: return False, "no vision-capable model available right now"
            pr_node = av.lib.get("provider", b["provider"])
            q = str(a.get("question") or "Describe everything concretely visible in this image, including any readable text.")
            res = await providers.run(pr_node, "vision", {"model": b["asset"], "messages": [{"role": "user", "content": q, "images": [img_b64]}], "think": False})
            return True, str(res.get("text") or "(vision returned empty)")
        return False, f"unknown tool {name!r}"

    async def close(self, status) -> dict:
        return {}




# --- Office & Vision Toolset (Excel read/write/edit + universal image inspect on Slot 2+ branches & sub-agents) ---

class OfficeTools:
    """Gives Slot 2+ branches & delegated sub-agents native Excel (.xlsx) read/write/edit (via openpyxl, with Shadow Staging on Spaces!) and universal image inspection via the `eyes` (vision) role."""
    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx
        self.owner = str(ctx.run.meta.get("owner") or "")
        self.acct = str(cfg.get("reach") or cfg.get("space") or PRIMARY)
        self.author = f"ai:{self.acct}"
        self.allowed_spaces = list(cfg.get("files")) if isinstance(cfg.get("files"), list) else ([cfg["files"]] if isinstance(cfg.get("files"), str) and cfg["files"] else [])

    def _resolve_loc(self, location: str, rel: str, for_write: bool = False) -> tuple:
        """Returns (Path, shadow_or_None, rel_clean, kind) for `location` in ('temp_pool', 'own_space', '<space_id>')."""
        loc = str(location or "temp_pool").strip()
        rel_s = str(rel or "").strip().replace("\\", "/").lstrip("/")
        if not rel_s:
            raise ValueError("path is required")
        if loc in ("temp_pool", "temp", "pool"):
            root = (Path("./data/corvid/temp_pool") / Path(self.owner or "guest").name).resolve()
            p = (root / rel_s).resolve()
            if root not in p.parents: raise ValueError("path escapes temp_pool")
            return p, None, p.relative_to(root).as_posix(), "temp_pool"
        if loc in ("own_space", "own", "private"):
            root = (Path("./data/_users") / Path(self.acct).name).resolve()
            p = (root / rel_s).resolve()
            if p != root and root not in p.parents: raise ValueError("path escapes own_space")
            return p, None, str(p.relative_to(root)), "own_space"
        av = self.ctx.director.aviary
        if self.allowed_spaces and loc not in self.allowed_spaces and loc != "media":
            raise PermissionError(f"space {loc!r} is not granted to this run (granted: {', '.join(self.allowed_spaces)})")
        if not av.lib.has("space", loc):
            raise ValueError(f"unknown space {loc!r} - use temp_pool, own_space, or a granted space like mine / common / media")
        fm, shadow = av.space(loc, self.owner)
        p = Path(fm.resolve(rel_s)).resolve()
        root = Path(fm.resolve("")).resolve()
        if p != root and root not in p.parents: raise ValueError(f"path escapes space {loc}")
        return p, shadow, str(p.relative_to(root)).replace("\\", "/"), loc

    def _push_ui(self, tags: list):
        _push = (getattr(self.ctx.director.aviary, "env", None) or {}).get("push_to_client")
        if _push and self.owner:
            _spawn_bg(_push(self.owner, {"t": "trigger", "event": "cv-changed", "detail": {"tags": tags}}))

    def _save_workbook(self, wb, loc: str, p: Path, shadow, rel_clean: str) -> dict:
        import io as _io
        buf = _io.BytesIO()
        wb.save(buf)
        data = buf.getvalue()
        if shadow is not None and not bool(self.ctx.director.aviary.lib.get("space", loc).get("direct")):
            shadow.stage_binary(rel_clean, data, author=self.author)
            self._push_ui(["approvals", "review"])
            return {"status": "staged_for_approval", "location": loc, "path": rel_clean, "bytes": len(data), "sheets": wb.sheetnames}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        if loc == "temp_pool":
            self._push_ui(["temp_pool"])
        return {"status": "written", "location": loc, "path": rel_clean, "bytes": len(data), "sheets": wb.sheetnames}

    async def open(self) -> str:
        return "Office & Vision tools available: `excel_read`, `excel_write`, `excel_edit` (real .xlsx with formulas; writes directly to `temp_pool`/`own_space` or Shadow-Stages into Spaces like `mine`/`common`), and `inspect_image` (vision/eyes on images in `temp_pool`, `mine`, `common`, or `media`)."

    async def tools(self) -> list:
        from . import agent_loop as AL
        return [
            AL._tool("excel_read", "Read sheets, cells, values, and formulas from an Excel (.xlsx) file.", {"location": AL._p("string", "temp_pool, own_space, or space id (mine, common)"), "path": AL._p("string", "file name or relative path ending in .xlsx"), "sheet": AL._p("string", "optional sheet name (empty = all sheets)"), "max_rows": AL._p("integer", "max rows per sheet (default 150)")}, ["location", "path"], read_only=True),
            AL._tool("excel_write", "Create a formatted Excel (.xlsx) workbook with styled headers, auto-widths, and optional formulas. Writes directly in temp_pool/own_space or stages for approval in mine/common.", {"location": AL._p("string", "temp_pool, own_space, or space id (mine, common)"), "path": AL._p("string", "output .xlsx file path"), "sheets": AL._p("string", "JSON object mapping sheet name -> list of row objects (e.g. {\"Summary\": [{\"Item\": \"A\", \"Qty\": 2, \"Total\": \"=B2*10\"}]}) OR list of row lists"), "formulas": AL._p("string", "optional JSON object mapping sheet name -> {cell_ref: formula}, e.g. {\"Summary\": {\"C4\": \"=SUM(C2:C3)\"}}")}, ["location", "path", "sheets"]),
            AL._tool("excel_edit", "Edit an existing Excel (.xlsx) workbook in place (preserving existing sheets/formatting), updating cells/formulas and/or appending rows. Saves directly in temp_pool/own_space or stages for approval in mine/common.", {"location": AL._p("string", "temp_pool, own_space, or space id (mine, common)"), "path": AL._p("string", "existing .xlsx path"), "cell_updates": AL._p("string", "optional JSON object mapping sheet name -> {cell_ref: value_or_formula}, e.g. {\"Sheet1\": {\"B2\": 99, \"C2\": \"=B2*2\"}}"), "append_rows": AL._p("string", "optional JSON object mapping sheet name -> list of row lists to append, e.g. {\"Sheet1\": [[\"New Item\", 5, \"=B5*2\"]]}")}, ["location", "path"]),
            AL._tool("inspect_image", "Inspect an image file in temp_pool, own_space, mine, common, or media using a vision-capable model (eyes role / projector).", {"location": AL._p("string", "temp_pool, own_space, mine, common, or media"), "path": AL._p("string", "image file name or relative path"), "question": AL._p("string", "what to read or inspect in the image")}, ["location", "path"], read_only=True),
        ]

    async def call(self, name: str, a: dict):
        if name == "excel_read":
            import openpyxl
            p, shadow, rel_clean, loc = self._resolve_loc(a.get("location"), a.get("path"))
            src_bytes = None
            if shadow is not None:
                ent = shadow.get(rel_clean)
                if ent and ent.get("status") == "pending" and ent.get("kind") == "binary":
                    bp = shadow._bp(rel_clean)
                    if bp.is_file(): src_bytes = bp.read_bytes()
            if src_bytes is None:
                if not p.is_file(): return False, f"no Excel file {rel_clean!r} in {loc}"
                src_bytes = p.read_bytes()
            import io as _io
            wb_f = openpyxl.load_workbook(_io.BytesIO(src_bytes), data_only=False)
            wb_v = openpyxl.load_workbook(_io.BytesIO(src_bytes), data_only=True)
            want_s = str(a.get("sheet") or "").strip()
            max_r = max(1, int(a.get("max_rows") or 150))
            names_s = [want_s] if (want_s and want_s in wb_f.sheetnames) else wb_f.sheetnames
            out_lines = [f"Workbook: {loc}/{rel_clean} | Sheets: {', '.join(wb_f.sheetnames)}"]
            for sn in names_s:
                ws_f, ws_v = wb_f[sn], wb_v[sn]
                out_lines.append(f"\n=== Sheet: {sn} ({ws_f.max_row} rows x {ws_f.max_column} cols) ===")
                for r_idx in range(1, min(ws_f.max_row, max_r) + 1):
                    cells = []
                    for c_idx in range(1, ws_f.max_column + 1):
                        cf, cv = ws_f.cell(r_idx, c_idx), ws_v.cell(r_idx, c_idx)
                        if cf.value is None and cv.value is None:
                            cells.append("")
                        elif isinstance(cf.value, str) and cf.value.startswith("="):
                            cells.append(f"{cf.coordinate}:{cf.value} (={cv.value})")
                        else:
                            cells.append(f"{cf.coordinate}:{cf.value}")
                    if any(cells):
                        out_lines.append(" | ".join(cells))
                if ws_f.max_row > max_r:
                    out_lines.append(f"... ({ws_f.max_row - max_r} more rows; pass max_rows to read more)")
            return True, "\n".join(out_lines)

        if name == "excel_write":
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment
            from openpyxl.utils import get_column_letter
            rel_raw = str(a.get("path") or "").strip()
            if not rel_raw.lower().endswith(".xlsx"): rel_raw += ".xlsx"
            p, shadow, rel_clean, loc = self._resolve_loc(a.get("location"), rel_raw, for_write=True)
            sheets_raw = a.get("sheets")
            sheets = sheets_raw if isinstance(sheets_raw, dict) else json.loads(str(sheets_raw or "{}"))
            if not isinstance(sheets, dict) or not sheets:
                return False, "sheets must be a non-empty JSON object mapping sheet_name -> list of rows"
            f_raw = a.get("formulas")
            formulas = f_raw if isinstance(f_raw, dict) else (json.loads(str(f_raw)) if str(f_raw or "").strip() else {})
            wb = openpyxl.Workbook()
            wb.remove(wb.active)
            h_font = Font(bold=True, color="FFFFFF")
            h_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
            for sn, rows in sheets.items():
                ws = wb.create_sheet(title=str(sn)[:31])
                if isinstance(rows, list) and rows:
                    if isinstance(rows[0], dict):
                        headers = list(dict.fromkeys(k for r in rows if isinstance(r, dict) for k in r.keys()))
                        ws.append(headers)
                        for r in rows:
                            if isinstance(r, dict):
                                ws.append([json.dumps(r.get(h)) if isinstance(r.get(h), (dict, list)) else r.get(h, "") for h in headers])
                    else:
                        for r in rows:
                            ws.append(list(r) if isinstance(r, (list, tuple)) else [r])
                    for c_i in range(1, ws.max_column + 1):
                        c = ws.cell(1, c_i)
                        c.font, c.fill, c.alignment = h_font, h_fill, Alignment(horizontal="center")
                    ws.auto_filter.ref = ws.dimensions
                for cref, fval in (formulas.get(sn) or {}).items():
                    ws[str(cref)] = fval
                for col_i, col_cells in enumerate(ws.columns, 1):
                    w = max((len(str(c.value or "")) for c in col_cells), default=10)
                    ws.column_dimensions[get_column_letter(col_i)].width = min(max(w + 2, 10), 48)
            res = self._save_workbook(wb, loc, p, shadow, rel_clean)
            return True, json.dumps(res, ensure_ascii=False)

        if name == "excel_edit":
            import openpyxl, io as _io
            p, shadow, rel_clean, loc = self._resolve_loc(a.get("location"), a.get("path"), for_write=True)
            src_bytes = None
            if shadow is not None:
                ent = shadow.get(rel_clean)
                if ent and ent.get("status") == "pending" and ent.get("kind") == "binary":
                    bp = shadow._bp(rel_clean)
                    if bp.is_file(): src_bytes = bp.read_bytes()
            if src_bytes is None:
                if not p.is_file(): return False, f"no Excel file {rel_clean!r} in {loc} to edit (use excel_write to create one)"
                src_bytes = p.read_bytes()
            wb = openpyxl.load_workbook(_io.BytesIO(src_bytes))
            cu_raw = a.get("cell_updates")
            cu = cu_raw if isinstance(cu_raw, dict) else (json.loads(str(cu_raw)) if str(cu_raw or "").strip() else {})
            ar_raw = a.get("append_rows")
            ar = ar_raw if isinstance(ar_raw, dict) else (json.loads(str(ar_raw)) if str(ar_raw or "").strip() else {})
            changed = 0
            for sn, edits in cu.items():
                ws = wb[sn] if sn in wb.sheetnames else wb.create_sheet(title=str(sn)[:31])
                for cref, val in (edits or {}).items():
                    ws[str(cref)] = val
                    changed += 1
            for sn, rows in ar.items():
                ws = wb[sn] if sn in wb.sheetnames else wb.create_sheet(title=str(sn)[:31])
                for r in (rows or []):
                    ws.append(list(r) if isinstance(r, (list, tuple)) else [r])
                    changed += 1
            res = self._save_workbook(wb, loc, p, shadow, rel_clean)
            res["changes_applied"] = changed
            return True, json.dumps(res, ensure_ascii=False)

        if name == "inspect_image":
            p, _, rel_clean, loc = self._resolve_loc(a.get("location"), a.get("path"))
            if not p.is_file(): return False, f"no image {rel_clean!r} in {loc}"
            if p.suffix.lower() not in _TPOOL_IMG_EXT: return False, f"{p.name} is not a supported image ({', '.join(sorted(_TPOOL_IMG_EXT))})"
            import io as _io, base64 as _b64
            from PIL import Image, ImageOps
            im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
            im.thumbnail((1600, 1600))
            buf = _io.BytesIO(); im.save(buf, "JPEG", quality=90)
            img_b64 = _b64.b64encode(buf.getvalue()).decode()
            av = self.ctx.director.aviary
            from . import roles, providers
            try:
                b = await roles.place(av.lib, "eyes", {"needs": ["vision"]}, roles.candidates(av.lib, "eyes", ["default"]), None, {}, self.owner)
            except Exception:
                b = (self.ctx.run.meta.get("bound") or {}).get("main")
            if not b: return False, "no vision-capable model (or projector) is available on any node right now"
            pr_node = av.lib.get("provider", b["provider"])
            q = str(a.get("question") or "Describe everything concretely visible in this image, including any readable text, numbers, labels, or layout.")
            res = await providers.run(pr_node, "vision", {"model": b["asset"], "messages": [{"role": "user", "content": q, "images": [img_b64]}], "think": False})
            return True, f"[Vision via {b.get('asset')}@{pr_node.get('name') or pr_node['id']}]:\n" + str(res.get("text") or "(vision returned empty)")

        return False, f"unknown tool {name!r}"

    async def close(self, status) -> dict:
        return {}




# --- Autonomous Setup & Orchestration Toolset (AI-as-a-User resource discovery, pipeline/setup creation, role binding & execution) ---

def _norm_pin_val(v):
    """Normalizes a role pin string ('n0|Qwen3.8-9B', '~pool|subagents', 'pool~subagents') or dict into Aviary's canonical pin dict."""
    if isinstance(v, dict): return {k: val for k, val in v.items() if val not in (None, "")}
    s = str(v or "").strip()
    if not s: return {}
    if s.startswith("~pool|"): return {"pool": s.split("|", 1)[1].strip()}
    if s.startswith("pool~"): return {"pool": s[5:].strip()}
    if "|" in s:
        prov, asset = s.split("|", 1)
        return {"provider": prov.strip(), "asset": asset.strip()}
    return {"asset": s}

class OrchestrationTools:
    """Gives Slot 2+ branches & delegated sub-agents full AI-as-a-User discovery and setup tools strictly within their owner's access & Reach limits:
    discover nodes/models/pools (`list_resources`), inspect pipelines/setups/skills/profiles (`list_library`, `get_library_item`),
    design or customize pipelines & reusable setups (`save_pipeline`, `save_setup`), and launch pipelines with per-role model pins (`run_pipeline`)."""
    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx
        self.owner = str(ctx.run.meta.get("owner") or "")
        self.acct = str(cfg.get("reach") or cfg.get("space") or PRIMARY)
        self.cid = str(ctx.run.meta.get("notify_cid") or "")
        self.saved_pipelines = set()

    def _push_ui(self, tags: list):
        _push = (getattr(self.ctx.director.aviary, "env", None) or {}).get("push_to_client")
        if _push and self.owner:
            _spawn_bg(_push(self.owner, {"t": "trigger", "event": "cv-changed", "detail": {"tags": tags}}))

    def _can_run_pipeline(self, pid: str) -> bool:
        av = self.ctx.director.aviary
        granted = list(self.cfg.get("tools") or [])
        if pid in granted: return True
        if pid in self.saved_pipelines: return True
        try:
            from . import reach as _R
            rec = _R.record(av, self.acct)
            st = _R.setting(rec, "tools")
            if st.get("how") == "open" and pid not in (st.get("except") or []):
                return True
        except Exception:
            pass
        return False

    async def open(self) -> str:
        return (
            "Autonomous Setup & Orchestration tools available: `list_resources` (discover exact `provider|model` IDs, nodes, RAM/slots, and `~pool|...` pools), "
            "`list_library` / `get_library_item` (inspect pipelines, setups, skills, agent profiles), `save_pipeline` / `save_setup` (create or bind multi-role sDAG pipelines), `save_skill` (keep or improve standing instructions for a kind of work), "
            "and `run_pipeline` (launch any granted pipeline or setup with per-role model pins). Never ask the user for exact `node|model` strings or manual Lab setup when you can discover and configure them yourself."
        )

    async def tools(self) -> list:
        from . import agent_loop as AL
        out = [
            AL._tool("list_resources", "Discover available Magpie nodes, exact `provider|model` IDs, capabilities (chat, vision, embed, web_search, image_generate, etc.), live RAM/slots, and pools accessible to this user. Call this BEFORE delegating or binding models to a pipeline.", {"capability": AL._p("string", "optional capability filter, e.g. chat, vision, web_search, image_generate"), "node_filter": AL._p("string", "optional substring filter on node id or name, e.g. N0, N2, WorkDev")}, [], read_only=True),
            AL._tool("list_library", "List Aviary library objects (pipeline, setup, agent, skill, context, pool) with ids, names, roles, and params.", {"kind": AL._p("string", "library kind: pipeline, setup, agent, skill, context, or pool (default pipeline)"), "query": AL._p("string", "optional keyword filter")}, [], read_only=True),
            AL._tool("get_library_item", "Read the full JSON/text definition of one library object (pipeline, setup, agent, skill, context, pool).", {"kind": AL._p("string", "library kind: pipeline, setup, agent, skill, context, pool"), "id": AL._p("string", "exact item id")}, ["kind", "id"], read_only=True),
        ]
        if self.cfg.get("background") or self.cfg.get("delegate") or self.cfg.get("tools"):
            out += [
                AL._tool("save_pipeline", "Validate and save a custom or updated sDAG pipeline JSON in the library (versioned automatically; earlier versions kept in history). Use this to build or adapt multi-step/multi-agent pipelines (e.g. simulations, batch jobs).", {"id": AL._p("string", "slug id for the pipeline, e.g. world_sim_migration"), "pipeline_json": AL._p("string", "complete pipeline JSON object with name, roles, params, steps")}, ["id", "pipeline_json"]),
                AL._tool("save_skill", "Write a skill: standing instructions kept in the library for a kind of work. One you wrote before (or a new one) is saved at once, with its earlier versions kept; a change to anyone else's skill is proposed and waits for a person.", {"id": AL._p("string", "slug id, e.g. portal_code_review"), "name": AL._p("string", "short human name"), "about": AL._p("string", "one line: when to use it"), "text": AL._p("string", "the skill's whole text (markdown)")}, ["id", "text"]),
                AL._tool("save_setup", "Save a reusable named Setup binding a pipeline, default inputs, and per-role model pins (e.g. {\"dm\": \"n0|Qwen3.8-9B\", \"native\": \"n0|Qwen3.8-9B\", \"migrant\": \"n0|Qwen3.8-9B\"}).", {"id": AL._p("string", "slug id for the setup"), "name": AL._p("string", "human display name"), "pipeline": AL._p("string", "pipeline id"), "inputs_json": AL._p("string", "optional JSON object of default pipeline inputs"), "pins_json": AL._p("string", "optional JSON object mapping role -> 'provider|model' or '~pool|name'")}, ["id", "name", "pipeline"]),
                AL._tool("run_pipeline", "Launch a granted pipeline or saved Setup with optional inputs and explicit per-role model pins (runs asynchronously in background by default so Slot 1 stays free; wakes Slot 1 on finish).", {"pipeline": AL._p("string", "pipeline id (or omit if naming setup)"), "setup": AL._p("string", "optional saved setup id whose pipeline/inputs/pins are used as defaults"), "inputs_json": AL._p("string", "optional JSON object of pipeline input values"), "pins_json": AL._p("string", "optional JSON object mapping role -> 'provider|model' or '~pool|name' (e.g. from list_resources)"), "background": AL._p("boolean", "default true (async non-blocking); false waits for completion"), "label": AL._p("string", "short label shown in task_status and runs")}, []),
            ]
        return out

    async def call(self, name: str, a: dict):
        av = self.ctx.director.aviary
        lib = av.lib

        if name == "list_resources":
            cap_f = str(a.get("capability") or "").strip().lower()
            node_f = str(a.get("node_filter") or "").strip().lower()
            provs = {p["id"]: p for p in lib.list("provider")}
            nodes_out = []
            for pid, p in provs.items():
                pname = str(p.get("name") or pid)
                if node_f and node_f not in pid.lower() and node_f not in pname.lower():
                    continue
                seen_node = (getattr(av.seen, "rows", {}) or {}).get(f"{pid}:node", {}).get("value") or {}
                seen_svcs = (getattr(av.seen, "rows", {}) or {}).get(f"{pid}:services", {}).get("value") or {}
                hw = seen_node.get("hardware") or {}
                now_hw = seen_node.get("now") or {}
                svcs = seen_svcs.get("services") or seen_node.get("services") or []
                up_svcs = [{"service": s.get("name"), "model": s.get("model"), "slots": s.get("slots") or (s.get("meta") or {}).get("parallel"), "ctx": (s.get("meta") or {}).get("ctx")} for s in svcs if s.get("status") == "up"]
                nodes_out.append({
                    "provider_id": pid,
                    "name": pname,
                    "ram_gb": hw.get("ram_gb"),
                    "ram_avail_gb": now_hw.get("ram_avail_gb"),
                    "running": up_svcs,
                })
            # Gather accessible models from resources.db + seen offers
            models_out, seen_keys = [], set()
            def _add_m(pid: str, mname: str, caps: list, size_gb=None, live_slots=None, speed_tps=None):
                if not mname or mname.startswith("pool~") or "/" in mname: return
                if pid not in provs: return
                pname = str(provs[pid].get("name") or pid)
                if node_f and node_f not in pid.lower() and node_f not in pname.lower(): return
                caps_l = [str(c).lower() for c in (caps or [])]
                if cap_f and cap_f not in caps_l: return
                if hasattr(av, "access") and not av.access.allowed(lib, self.owner, pid, mname): return
                k = (pid, mname)
                if k in seen_keys: return
                seen_keys.add(k)
                models_out.append({
                    "model_id": f"{pid}|{mname}",
                    "provider_id": pid,
                    "node_name": pname,
                    "asset": mname,
                    "capabilities": caps_l,
                    **({"size_gb": round(float(size_gb), 2)} if size_gb else {}),
                    **({"slots": live_slots} if live_slots else {}),
                    **({"decode_tps": round(float(speed_tps), 1)} if speed_tps else {}),
                })

            try:
                for m in (av.resources.models() if hasattr(av, "resources") else []):
                    fx = m.get("facts") or {}
                    caps = fx.get("capabilities") or []
                    sz_gb = (fx.get("size") or 0) / 1e9 if fx.get("size") else None
                    for cp in m.get("copies") or []:
                        _add_m(cp.get("grp", ""), cp.get("name", ""), caps, size_gb=sz_gb)
            except Exception:
                pass
            for key_s, row_s in list((getattr(av.seen, "rows", {}) or {}).items()):
                if not key_s.endswith(":assets"): continue
                pid = key_s[:-7]
                for ast_m in (row_s.get("value") or []):
                    if isinstance(ast_m, dict):
                        _add_m(pid, ast_m.get("name", ""), ast_m.get("capabilities") or [], size_gb=(ast_m.get("size") or 0) / 1e9 if ast_m.get("size") else None, live_slots=ast_m.get("slots"))

            pools_out = []
            for pl in lib.list("pool"):
                us = pl.get("users") or []
                if us and self.owner not in us: continue
                pools_out.append({"pool_id": f"~pool|{pl['id']}", "name": pl.get("name") or pl["id"], "class": pl.get("class", ""), "members": pl.get("members") or []})

            return True, json.dumps({"nodes": nodes_out, "models": sorted(models_out, key=lambda x: (x["node_name"].lower(), x["asset"].lower())), "pools": pools_out}, ensure_ascii=False)

        if name == "list_library":
            kind = str(a.get("kind") or "pipeline").strip().lower()
            if kind not in ("pipeline", "setup", "agent", "skill", "context", "pool"):
                return False, f"unsupported kind {kind!r} (use pipeline, setup, agent, skill, context, or pool)"
            q = str(a.get("query") or "").strip().lower()
            out = []
            for obj in lib.list(kind):
                blob = f"{obj.get('id', '')} {obj.get('name', '')} {obj.get('group', '')} {obj.get('about', '')}".lower()
                if q and q not in blob: continue
                rec = {"id": obj["id"], "name": obj.get("name") or obj["id"], "about": str(obj.get("about") or obj.get("objective") or "")[:180]}
                if kind == "pipeline":
                    rec["group"] = obj.get("group") or ""
                    rec["roles"] = list((obj.get("roles") or {}).keys())
                    rec["params"] = list((obj.get("params") or {}).keys())
                elif kind == "setup":
                    rec["pipeline"] = obj.get("pipeline") or ""
                    rec["pins"] = obj.get("pins") or {}
                out.append(rec)
            return True, json.dumps(out[:60], ensure_ascii=False)

        if name == "get_library_item":
            kind = str(a.get("kind") or "").strip().lower()
            oid = str(a.get("id") or "").strip()
            if kind not in ("pipeline", "setup", "agent", "skill", "context", "pool"):
                return False, f"unsupported kind {kind!r}"
            if not lib.has(kind, oid):
                return False, f"no {kind} named {oid!r} in library"
            return True, json.dumps(lib.get(kind, oid), indent=1, ensure_ascii=False)

        if name == "save_pipeline":
            pid = re.sub(r"[^A-Za-z0-9_-]", "_", str(a.get("id") or "").strip())
            if not pid: return False, "pipeline id is required"
            raw_j = a.get("pipeline_json")
            obj = raw_j if isinstance(raw_j, dict) else json.loads(str(raw_j or "{}"))
            if not isinstance(obj, dict) or not obj.get("steps"):
                return False, "pipeline_json must be a JSON object with a non-empty 'steps' list"
            obj = {**obj, "id": pid}
            from . import plan as _P
            expanded = _P.expand(obj, resolve=lambda x: lib.get("pipeline", x))
            _P.check(expanded, av.types)
            lib.save("pipeline", obj, by=f"ai:{self.acct}")
            self.saved_pipelines.add(pid)
            self._push_ui(["library", "needs"])
            return True, json.dumps({"saved": "pipeline", "id": pid, "roles": list((obj.get("roles") or {}).keys()), "params": list((obj.get("params") or {}).keys())}, ensure_ascii=False)

        if name == "save_skill":
            kid, text = re.sub(r"[^A-Za-z0-9_-]", "_", str(a.get("id") or "").strip()), str(a.get("text") or "").strip()
            if not kid or not text: return False, "id and text are required"
            old = lib.get("skill", kid) if lib.has("skill", kid) else {}
            obj = {**{k: v for k, v in old.items() if k not in ("modified", "by")}, "id": kid, "name": str(a.get("name") or old.get("name") or kid), "about": str(a.get("about") or old.get("about") or ""), "text": text}
            if not old or old.get("by") == f"ai:{self.acct}":
                lib.save("skill", obj, by=f"ai:{self.acct}")
                self._push_ui(["library"])
                return True, json.dumps({"saved": "skill", "id": kid})
            av.space("skills")[1].stage(f"{kid}.json", json.dumps({**obj, "by": f"ai:{self.acct}"}, indent=1, ensure_ascii=False), author=f"ai:{self.acct}", tag=self.ctx.run.id)
            self._push_ui(["approvals", "review"])
            return True, json.dumps({"proposed": "skill", "id": kid, "waits_for": "a person, in Approvals"})

        if name == "save_setup":
            sid = re.sub(r"[^A-Za-z0-9_-]", "_", str(a.get("id") or "").strip())
            pipe_id = str(a.get("pipeline") or "").strip()
            if not sid or not pipe_id: return False, "id and pipeline are required"
            if not lib.has("pipeline", pipe_id): return False, f"no pipeline named {pipe_id!r} in library"
            ins_raw = a.get("inputs_json")
            ins = ins_raw if isinstance(ins_raw, dict) else (json.loads(str(ins_raw)) if str(ins_raw or "").strip() else {})
            pins_raw = a.get("pins_json")
            pins_in = pins_raw if isinstance(pins_raw, dict) else (json.loads(str(pins_raw)) if str(pins_raw or "").strip() else {})
            pins = {k: _norm_pin_val(v) for k, v in pins_in.items() if _norm_pin_val(v)}
            obj = {"id": sid, "name": str(a.get("name") or sid), "pipeline": pipe_id, "inputs": ins, "pins": pins, "owner": self.owner}
            lib.save("setup", obj, by=f"ai:{self.acct}")
            self._push_ui(["library"])
            return True, json.dumps({"saved": "setup", "id": sid, "pipeline": pipe_id, "pins": pins}, ensure_ascii=False)

        if name == "run_pipeline":
            setup_id = str(a.get("setup") or "").strip()
            pipe_id = str(a.get("pipeline") or "").strip()
            base_ins, base_pins = {}, {}
            if setup_id:
                if not lib.has("setup", setup_id): return False, f"no setup named {setup_id!r}"
                so = lib.get("setup", setup_id)
                pipe_id = pipe_id or str(so.get("pipeline") or "")
                base_ins = dict(so.get("inputs") or {})
                base_pins = {k: _norm_pin_val(v) for k, v in (so.get("pins") or {}).items() if _norm_pin_val(v)}
            if not pipe_id: return False, "give either pipeline or setup id"
            if not lib.has("pipeline", pipe_id): return False, f"no pipeline named {pipe_id!r}"
            if not self._can_run_pipeline(pipe_id):
                return False, f"pipeline {pipe_id!r} is outside this AI account's granted tools"
            ins_raw = a.get("inputs_json")
            ins_over = ins_raw if isinstance(ins_raw, dict) else (json.loads(str(ins_raw)) if str(ins_raw or "").strip() else {})
            pins_raw = a.get("pins_json")
            pins_over = pins_raw if isinstance(pins_raw, dict) else (json.loads(str(pins_raw)) if str(pins_raw or "").strip() else {})
            pl = lib.get("pipeline", pipe_id)
            merged_ins = {**{k: v.get("default") for k, v in (pl.get("params") or {}).items() if "default" in v}, **base_ins, **ins_over}
            merged_pins = {**base_pins, **{k: _norm_pin_val(v) for k, v in pins_over.items() if _norm_pin_val(v)}}
            # Verify access policy on every pinned provider|asset!
            for rname, pv in merged_pins.items():
                if pv.get("provider") and pv.get("asset") and hasattr(av, "access"):
                    if not av.access.allowed(lib, self.owner, pv["provider"], pv["asset"]):
                        return False, f"role {rname} pin {pv['provider']}|{pv['asset']} is not allowed for {self.owner}"
            me = self.ctx.run
            bg_cfg = self.cfg.get("background") if isinstance(self.cfg.get("background"), dict) else {}
            prio = min(int(me.meta.get("priority", 0)), int(bg_cfg.get("priority_max", -1)))
            bg = True if a.get("background") is None else bool(a.get("background"))
            lbl = str(a.get("label") or setup_id or pl.get("name") or pipe_id)[:60]
            rid = await av.start(
                pl, merged_ins,
                owner=self.owner,
                profiles=list(me.meta.get("profiles") or ["default"]),
                pins=merged_pins,
                priority=prio,
                may=list(me.meta.get("may") or []),
                case=me.meta.get("case"),
                notify_cid=self.cid,
            )
            r = av.director.runs[rid]
            r.meta.update(started_by=me.id, by=f"ai:{self.acct}", tool=pipe_id, label=lbl)
            self._push_ui(["runs", "tessa:tasks", "tessa:status"])
            if not bg:
                st = await av.director.wait(rid)
                gives = [g for s in r.plan["steps"][-1:] for g in s.get("gives", [])]
                res_d = {k: str(r.data.get(k))[:4000] for k in gives if k in r.data} if st == "done" else {"error": r.meta.get("error", st)}
                return st == "done", json.dumps({"task": rid, "state": st, "pins": merged_pins, "results": res_d}, ensure_ascii=False, default=str)
            return r.meta.get("state") not in ("failed", "unplaced"), json.dumps({"task": rid, "state": r.meta.get("state"), "label": lbl, "pipeline": pipe_id, "pins": merged_pins}, ensure_ascii=False)

        return False, f"unknown tool {name!r}"

    async def close(self, status) -> dict:
        return {}


try:
    from . import agent_loop as _AL
    _AL.register_toolset(
        "branch_notify",
        BranchNotifyTools,
        lambda cfg: bool(cfg.get("branch_notify")) and not (cfg.get("_profile") or cfg.get("delegate") or cfg.get("background")),
    )
    _AL.register_toolset(
        "temp_pool",
        TempPoolTools,
        lambda cfg: not cfg.get("executive") and bool(cfg.get("reach") or cfg.get("branch_notify") or cfg.get("temp_pool")),
    )
    _AL.register_toolset(
        "office_and_vision",
        OfficeTools,
        lambda cfg: not cfg.get("executive") and bool(cfg.get("reach") or cfg.get("branch_notify") or cfg.get("files") or cfg.get("temp_pool")),
    )
    _AL.register_toolset(
        "orchestration",
        OrchestrationTools,
        lambda cfg: not cfg.get("executive") and bool(cfg.get("reach") or cfg.get("branch_notify") or cfg.get("delegate") or cfg.get("background")),
    )
except Exception:
    pass
