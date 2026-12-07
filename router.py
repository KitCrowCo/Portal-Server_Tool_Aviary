"""router.py - sDAG-native 4-question Pre-Router & parallel branch launcher for a continuing AI entity (`tessa_turn.json`).
Step types registered into Aviary:
  - `ingress_route`: evaluates incoming message against the 4 questions (<3s, never streamed to chat):
      1. has_attachment / has_image -> emits `image_payload` ONLY when an image is attached.
      2. interject -> flags if active streams need an interjection.
      3. needs_task -> emits `task_payload` ONLY when a task/tool loop is needed.
      4. needs_reasoning -> emits `task_payload` (with deep reasoning) ONLY when deep reasoning is needed.
    Always emits `interactive_system` so the Primary Interaction Stream replies immediately on Slot 0 (`think: false`, no inline tools).
  - `spawn_branch`: triggered strictly by `task_payload` in the sDAG. Launches `tessa_branch` asynchronously on Slot >= 2 (KV-cloned from Slot 0, `think: true`, full granted tools + `delegate` + `notify_main`)."""
import re, json, time, asyncio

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
    return 2 + ((_BRANCH_SEQ[0] - 1) % 6)   # slots 2..7 (Slot 0 = Primary Stream, Slot 1 = Executive/Ingress)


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


async def route_message(aviary, content: str, files: list = None, main_busy: bool = False, active_branches: int = 0, use_model: bool = True, timeout_s: float = 2.8, main_binding: dict = None) -> dict:
    """Runs the 4-question Pre-Router (<3 s guaranteed, never streamed to chat).
    1. Runs <1 ms deterministic checks first.
    2. For ambiguous longer messages (neither clearly trivial nor already matched), asks the entity's own model on Slot 1 (non-thinking, reasoning_budget=0, max_tokens=48) or a fast `decide` model within timeout_s."""
    base = classify_fast(content, files=files, main_busy=main_busy, active_branches=active_branches)
    txt = str(content or "").strip()
    if not use_model or base["needs_task"] or base["needs_reasoning"] or len(txt) < 35:
        return base
    t0 = time.perf_counter()
    try:
        from . import providers
        if main_binding and aviary.lib.has("provider", main_binding.get("provider", "")):
            p = aviary.lib.get("provider", main_binding["provider"])
            res = await asyncio.wait_for(
                providers.run(p, "chat", {
                    "model": main_binding["asset"],
                    "stream": False,
                    "think": False,
                    "options": {"id_slot": 1, "num_predict": 48, "temperature": 0.0, "reasoning_budget": 0},
                    "messages": [
                        {"role": "system", "content": "Reply ONLY with JSON: {\"task\": bool, \"reason\": bool, \"interject\": bool}. task=true if the user asks to check/read/write/create/edit/propose files, projects, memory, status, or run tools. reason=true if deep analysis/math/architecture is needed. Otherwise false."},
                        {"role": "user", "content": f"Active branches: {active_branches}. Message: {txt[:600]}"},
                    ],
                }),
                timeout=timeout_s,
            )
            raw = str(res.get("text") or "").strip()
            if (m := re.search(r"\{[^{}]*\}", raw)):
                d = json.loads(m.group(0))
                if d.get("task"): base.update(needs_task=True, reason="core ingress: task")
                if d.get("reason"): base.update(needs_reasoning=True, reason="core ingress: reasoning")
                if d.get("interject"): base["interject"] = True
                base["ms"] = round((time.perf_counter() - t0) * 1000, 2)
    except Exception:
        pass
    return base


# --- sDAG Step Types (data-wired ordering; omitted keys leave downstream nodes unreached!) ---

async def step_ingress_route(config: dict, inputs: dict, ctx) -> dict:
    """sDAG ingress node: evaluates the latest user message and emits ONLY the keys that should trigger downstream nodes.
    - Reads `talk` (from arrange) OR `messages` (fallback).
    - Always emits `route` and `interactive_system` (so the primary interaction stream responds immediately on Slot 0).
    - Emits `image_payload` ONLY when pictures are attached.
    - Emits `task_payload` ONLY when a task/tool loop or deep reasoning branch is needed."""
    msgs = list(inputs.get("talk") or inputs.get("messages") or [])
    pics = list(inputs.get("pictures") or [])
    standing = str(inputs.get("standing") or "")
    last_user = next((str(m.get("content") or "") for m in reversed(msgs) if m.get("role") == "user"), "")
    av = ctx.director.aviary
    cid = ctx.run.meta.get("notify_cid") or ""
    # Guard against infinite wake loops: background task updates / progress pings are strictly for Slot 0 to summarize to the user, NEVER to spawn another branch!
    is_bg_wake = last_user.lstrip().startswith("[Background task update") or last_user.lstrip().startswith("[Progress from ")
    if is_bg_wake:
        route = {"has_attachment": False, "has_image": False, "interject": False, "needs_task": False, "needs_reasoning": False, "reason": "background task update (reply only)", "ms": 0.0}
        ctx.run.note("ingress_route", step=ctx.step["id"], **route)
        note = "[Stream role: PRIMARY INTERACTIVE STREAM (Slot 0, non-thinking, no inline tools). A background branch or sub-agent just reported its result/progress in the latest message. Summarize it clearly and concisely for the user (including any files created/proposed and next-step questions). Do NOT re-run or re-verify the task.]"
        return {"route": route, "interactive_system": f"{standing}\n\n{note}".strip()}

    active_branches = sum(1 for r in av.director.runs.values() if r.meta.get("state") in ("running", "stopping") and r.meta.get("notify_cid") == cid and r.plan.get("id") in ("ai_user_branch", "tessa_branch"))
    main_binding = (ctx.run.meta.get("bound") or {}).get("main")
    route = await route_message(av, last_user, files=pics, main_busy=False, active_branches=active_branches, use_model=bool(config.get("use_model", True)), main_binding=main_binding)
    ctx.run.note("ingress_route", step=ctx.step["id"], **route)

    if route["needs_task"] or route["needs_reasoning"]:
        kind = "task+reasoning" if route["needs_task"] and route["needs_reasoning"] else ("task/tool" if route["needs_task"] else "deep reasoning")
        note = (
            f"[Stream role: PRIMARY INTERACTIVE STREAM (Slot 0, non-thinking, no inline tools). "
            f"The sDAG has ALREADY launched a parallel {kind} branch with full tool access (projects, files, own space, knowledge, delegate) to actually execute this request right now. "
            f"Do NOT draft, simulate, or fabricate file contents/tool results here — reply in 1-2 natural, concise sentences acknowledging that you started it on the parallel {kind} stream and will report back as soon as it finishes.]"
        )
    else:
        note = "[Stream role: PRIMARY INTERACTIVE STREAM (Slot 0, non-thinking, no inline tools). Respond naturally and concisely to the user.]"

    out = {
        "route": route,
        "interactive_system": f"{standing}\n\n{note}".strip(),
    }
    if pics:
        out["image_payload"] = pics
    if route["needs_task"] or route["needs_reasoning"]:
        out["task_payload"] = {"route": route, "last_user": last_user[:240]}
    return out
step_ingress_route.warm = True


async def step_spawn_branch(config: dict, inputs: dict, ctx) -> dict:
    """sDAG branch node: triggered ONLY when `task_payload` is emitted by `ingress_route`.
    Launches `tessa_branch` asynchronously on a parallel slot (id_slot >= 2, KV-cloned from Slot 0) via `aviary.beside()` and returns immediately so the primary turn never blocks."""
    av, me = ctx.director.aviary, ctx.run
    tp = inputs.get("task_payload") or {}
    route = tp.get("route") or {}
    slot = _next_branch_slot()
    kind = "task+reasoning" if route.get("needs_task") and route.get("needs_reasoning") else ("task" if route.get("needs_task") else "reasoning")
    standing = str(inputs.get("standing") or "")
    branch_sys = f"""{standing}\n\n[Stream role: PARALLEL {kind.upper()} BRANCH (Slot {slot}, thinking enabled, full granted tools). The primary interactive stream already acknowledged the user and remains free. Execute the required tools (Muninn projects, space_write, files, knowledge) right now, use `delegate` for heavy/specialized coding or long sub-tasks, use `notify_main` for milestone updates, and finish with the concrete verified paths/results so the primary stream can update the user.]""".strip()

    b_in = {
        "messages": list(inputs.get("talk") or inputs.get("messages") or []),
        "system": branch_sys,
        "blocks": [],
        "fill": {},
        "reach": str(inputs.get("reach") or "tessa"),
        "rounds": int(inputs.get("branch_rounds") or 40),
        "num_ctx": int(inputs.get("num_ctx") or 32768),
        "think": True,
        "id_slot": slot,
        "kv_clone_from": 0,
        "session": f"""{inputs.get("session") or "entity"}-b{slot}""",
    }
    plan_id = "ai_user_branch" if av.lib.has("pipeline", "ai_user_branch") else "tessa_branch"
    plan = av.lib.get("pipeline", plan_id)
    rid = f"""br-{me.id[-8:]}-s{slot}-{int(time.time() * 1000) % 10000}"""
    prio = max(0, int(me.meta.get("priority", 0)) - 1)
    label = f"""{kind}: {tp.get("last_user", "")[:45]}"""
    st = await av.beside(me, rid, plan, b_in, {"main": "main"}, label=label, priority=prio)
    r = av.director.runs[rid]
    r.meta.update(by=f"""ai:{inputs.get("reach") or "tessa"}""", tool="ai_user_branch", branch_slot=slot)
    me.note("branch_spawned", step=ctx.step["id"], branch_rid=rid, slot=slot, kind=kind, state=st)
    return {"branch_rid": rid}
