"""executive.py - Time-aware Executive Function Loop for Aviary.
A short look of the same entity at its own live conversation, on Slot 0: a throwaway branch of Slot 1 made anew each time (the conversation as Slot 1 holds it, then the state of things: the time, what runs, its last note). It comes a small delay after each finished response, on a clock while branches run, and at once when a person writes into a busy stream. Nothing of a look goes into the conversation; what stays is the note it leaves and what it did.

Key design rules:
- Deterministic cycle calculation: cycle_s = round(max_read_tokens / prefill_tps + max_write_tokens / decode_tps + buffer_s, 1).
  Computed once from measured/estimated node speeds (Aviary resources) and persisted in <data>/executive.json so the heartbeat stays predictable and consistent until explicitly recalculated.
- Active-only wake: consumes 0 tokens when no runs are live (except when explicitly triggered by an immediate interjection).
- Immediate interjection = special turn that includes the next cycle: when a user sends a message while a stream is busy (or a high-priority event fires), the pending timer is absorbed and a special interjection turn runs immediately, handling both the user's input and the regular cycle check, then restarting the deterministic cycle_s timer from the end of that turn.
- A look starts from Slot 1's own context (cloned slot to slot), so only the state block at the end is read. Its tools are told in that block too, as a chat template would put native tools at the very top and make it another prompt. Without a conversation yet (after a restart) it works from the short prompt EXEC_SYSTEM alone.
- Time-awareness training log: every cycle appends actual_s vs cycle_s, run pace, and actions taken to <data>/executive_log.jsonl.
- Stakes Rule intact: all executive actions are reversible (inject steering block, pause_and_bookmark, tweak tunable keys, stop_and_report, reply_to_stream, keep_note)."""
import os, json, time, asyncio
from pathlib import Path

DEFAULTS = {
    "enabled": False,
    "lifecycle": "off",          # default safe-off on fresh start/reset; set restore_on_start=True to resume prior state
    "restore_on_start": False,   # False = always boot Off/non-prepared after restart; True = assume last manual toggle
    "off_by": "start",           # "start": off only because the portal started - the first response of a conversation brings it back; "person": Offload was pressed, it stays off
    "after_reply": True,         # a look after each finished response of the live conversation
    "after_reply_s": 4.0,        # how long after the response it starts; a new message in that time goes first
    "idle_cycle_s": 900.0,       # 15-minute lazy backlog/self-organization check when background & idle
    "id_slot": 0,                # pinned to llama-server Slot 0 (Executive Function; Slot 1 = Primary Stream, Slot 2+ = Branches)
    "account": os.getenv("AI_USER", "aviary"),
    "role_pin": {},           # optional {"provider": ..., "asset": ...} or {"pool": "<pool>"}; empty = auto / identity model
    "max_read_tokens": 3000,  # fixed prefix + recycled self-note + telemetry + optional tail
    "max_write_tokens": 220,  # short executive decision + tool call + self-note (prevents runaways on Slot 0)
    "buffer_s": 10.0,         # small deterministic buffer added to read + write windows
    "prefill_tps": None,      # None -> resolved from Aviary.resources or conservative APU default (120 t/s)
    "decode_tps": None,       # None -> resolved from Aviary.resources or conservative APU default (4.0 t/s)
    "cycle_s": None,          # deterministically calculated & persisted on first calibrate()
    "cycle_source": "",       # records how cycle_s was calculated
    "priority": -1,           # background priority on normal ticks; interjection ticks run at priority 2
    "max_rounds": 2,          # 1 inspect/action round + 1 keep_note round (prevents back-to-back Slot 0 loops)
    "think": False,
}
FALLBACK_PREFILL_TPS = 120.0
FALLBACK_DECODE_TPS = 4.0
LIVE = ("running", "stopping")

EXEC_SYSTEM = """You are the time-aware executive function loop for this AI identity. You run on a deterministic clock cycle calculated from your hardware's read/write windows, and on immediate user interjections when a stream is busy.
Your job is NOT to do the heavy work yourself — it is to monitor active runs, judge elapsed time vs pace, keep the user unblocked, catch stalls/drift early, and leave a concise recycled self-note for your next cycle.

Rules:
1. Check the live telemetry table (elapsed_s, rounds_so_far, last_event_age_s, pace) and any user interjection first.
2. On a USER INTERJECTION while a main turn is busy:
   - If it's a side question, status check, or quick acknowledgment, answer the user directly with `reply_to_stream`.
   - If it adds context or changes direction for an active run, call `steer_run(rid, note, mode="inject")` with a clear "Where you were / New info / Continue or pivot" note — or `mode="pause_and_bookmark"` if the user wants to switch focus now.
3. On a REGULAR CYCLE (or after handling an interjection):
   - Use `inspect_run(rid)` when a run has repeated-failure `notices`, looks stalled (high `last_event_age_s`), looping, or past expected pace. Intentional wait/poll loops may continue; genuine mis-targeted loops should be steered (`steer_run`) or stopped (`stop_and_report`).
   - If a simulation or sub-agent is drifting off-rails, use `tweak_run`, `steer_run`, or `stop_and_report` with a concrete fix suggestion.
   - If everything is healthy and moving on pace, do NOT interrupt — just update your recycled self-note via `keep_note`.
4. Use `wake_main_stream(summary, kind="status" | "recovery")` when a background run hits a meaningful milestone worth a status update, OR fails / exhausts context / hits round limit — include its extracted `notes`, `proposed` files, and `error` so the entity's main stream can reuse what was learned and re-delegate (optionally with a specialized coding profile or different model).
5. Always finish by calling `keep_note` with a short (~1-4 sentences) state note for your next cycle (what you are watching, what you already nudged so you don't repeat yourself, and what you expect by the next tick).
6. Respect the Stakes Rule: never claim permanent changes are applied; all code/project edits stay staged for owner approval."""


LOOK = """[Stream role: EXECUTIVE LOOK (Slot 0) - {kind}]
You are still the same entity. This is a short look at your own conversation from the side, not a turn in it: nobody sees what you write here, and none of it is kept except your note and what your tools do. Judge how things stand and act only where it helps:
- Nothing to do is the usual case: call keep_note with one or two sentences (what you watch for, what is still open) and stop.
- A run that is stalled, looping or off its task: inspect_run, then steer_run, tweak_run or stop_and_report.
- A person wrote while your answer was busy: answer a side question with reply_to_stream, or steer the run.
- Something the person should hear about: wake_main_stream (respond=false when it only needs to be known by the next turn).
- Slot 1's cache is said to be stale: refresh_cache.
Never repeat what your last note says you already did. At most {rounds} short rounds, keep_note last.

{state}"""


def calc_cycle(max_read: int, max_write: int, prefill_tps: float, decode_tps: float, buffer_s: float) -> dict:
    """Deterministically calculates cycle_s from max read/write token windows + small buffer."""
    pt = max(1.0, float(prefill_tps))
    dt = max(0.1, float(decode_tps))
    read_s = round(max(0, int(max_read)) / pt, 2)
    write_s = round(max(0, int(max_write)) / dt, 2)
    buf_s = max(0.0, float(buffer_s))
    cycle_s = round(read_s + write_s + buf_s, 1)
    return {"read_window_s": read_s, "write_window_s": write_s, "buffer_s": buf_s, "prefill_tps": round(pt, 2), "decode_tps": round(dt, 2), "cycle_s": cycle_s}


def _read_tail(run, n: int = 12) -> list:
    f = run.dir / "journal.jsonl"
    if not f.exists(): return []
    lines = [ln for ln in f.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    out = []
    for ln in lines[-n:]:
        try: out.append(json.loads(ln))
        except Exception: out.append({"raw": ln[:200]})
    return out


def _run_summary(run, now: float) -> dict:
    """Deterministic time & progress telemetry for one run (no LLM guesswork)."""
    v = run.view()
    created = float(run.meta.get("created") or now)
    elapsed_s = round(max(0.0, now - created), 1)
    tail = _read_tail(run, 8)
    last_t = float(tail[-1].get("t") or created) if tail else created
    last_age_s = round(max(0.0, now - last_t), 1)
    rounds_so_far = None
    work_f = run.dir / "agent" / "work.json"
    if work_f.exists():
        try: rounds_so_far = json.loads(work_f.read_text()).get("round")
        except Exception: pass
    est_round_s = round(elapsed_s / max(1, rounds_so_far), 1) if rounds_so_far else None
    live_keys = sorted(k for k in (run.live or {}) if k != "steer")
    recent_events = []
    for e in tail[-4:]:
        w = e.get("what", "?")
        if w == "round":
            calls = [c.get("name") for c in e.get("calls") or []]
            recent_events.append(f"""round {int(e.get("n", 0)) + 1}: {e.get("seconds", "?")}s calls={calls}""")
        elif w == "stuck_notice":
            recent_events.append(f"""notice: {e.get("name")} failed {e.get("repeats")}x ({str(e.get("error") or "")[:100]})""")
        elif w in ("start", "end", "placed", "state"):
            recent_events.append(f"""{w} {e.get("step") or e.get("state") or e.get("role") or ""}{" err=" + str(e["error"])[:80] if e.get("error") else ""}""".strip())
    notices = (run.live or {}).get("notices") or []
    return {
        "rid": run.id,
        "name": run.meta.get("label") or run.plan.get("name") or run.id,
        "state": run.meta.get("state"),
        "priority": run.meta.get("priority", 0),
        "owner": run.meta.get("owner", ""),
        "by": run.meta.get("by", ""),
        "elapsed_s": elapsed_s,
        "last_event_age_s": last_age_s,
        "done_steps": len(v["done"]),
        "total_steps": len(run.plan.get("steps") or []),
        "busy": v["busy"],
        **({"now": [f"""{w["kind"]} {w["say"]} for {time.time() - w["t"]:.0f} s, last change {time.time() - w["moved"]:.0f} s ago""" for w in run.now.values()]} if run.now else {}),
        **({"rounds_so_far": rounds_so_far, "est_round_s": est_round_s} if rounds_so_far is not None else {}),
        **({"live_keys": live_keys} if live_keys else {}),
        **({"pending_steer": len(run.live.get("steer") or [])} if run.live.get("steer") else {}),
        **({"notices": notices[-3:]} if notices else {}),
        "recent": recent_events,
    }


def steer_block(where: str, new_info: str, action: str = "If unrelated or a quick side note, acknowledge briefly and continue where you left off; if it changes your goal, park or pivot cleanly.") -> str:
    """Standardized bookmark context block injected into a live run at round boundary."""
    return f"""[Executive steering update]\n- Where you were: {where}\n- New information: {new_info}\n- Direction: {action}"""


class Executive:
    def __init__(self, aviary, data: Path):
        self.av, self.data = aviary, Path(data)
        self.cfg_path = self.data / "executive.json"
        self.note_path = self.data / "executive_note.txt"
        self.log_path = self.data / "executive_log.jsonl"
        self.stream_reply_cb = None   # optional async fn(user, cid, text, badge) registered by Corvid
        self.wake_main_cb = None      # optional async fn(user, cid, text, kind) to wake the main stream for status/recovery
        self.event_cb = None          # optional sync fn(event_dict) for decoupled UI/avatar observers
        self._wake = asyncio.Event()
        self._interject_q: list = []
        self._busy = False
        self._last_tick_end = 0.0
        self._cycle_count = 0
        self._just_started = False
        self._after = None            # the finished response a look is due for: {"rid", "user", "cid", "t"}
        self.stream = {}              # the live conversation looked at: {"rid", "user", "cid"} of its latest finished response
        self.now = {}                 # the look under way: {"kind", "t", "rid"}
        self.recent = []              # the latest looks, newest last: {"t", "kind", "seconds", "did": [tool names], "note", "state"}
        self.refresh_cb = None        # optional async fn(user, cid) -> str: reads the live conversation into Slot 1 again when it is free
        try:
            if self.cfg_path.exists():
                c0 = json.loads(self.cfg_path.read_text(encoding="utf-8"))
                if not c0.get("restore_on_start", False) and (c0.get("enabled") or c0.get("lifecycle") != "off"):
                    c0["enabled"], c0["lifecycle"], c0["off_by"] = False, "off", "start"
                    self.cfg_path.write_text(json.dumps(c0, indent=1, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    # --- Config & Deterministic Calibration ---

    def config(self) -> dict:
        stored = json.loads(self.cfg_path.read_text(encoding="utf-8")) if self.cfg_path.exists() else {}
        return {**DEFAULTS, **stored}

    def save_config(self, **kw) -> dict:
        cfg = {**self.config(), **kw}
        self.cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cfg_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.cfg_path)
        return cfg

    def _measured_rates(self, cfg: dict) -> tuple:
        """Reads (prefill_tps, decode_tps, source) from explicit config overrides, else Aviary.resources measured/estimated rates, else conservative APU defaults."""
        if cfg.get("prefill_tps") and cfg.get("decode_tps"):
            return float(cfg["prefill_tps"]), float(cfg["decode_tps"]), "configured"
        pt, dt, src = None, None, "fallback_apu_default"
        try:
            figs = self.av.resources.figures(prefix=True)
            dec = [d["decode_tps"]["measured"] for s, d in figs.items() if "@" in s and (d.get("decode_tps") or {}).get("measured")]
            pre = [d["prefill_tps"]["measured"] for s, d in figs.items() if "@" in s and (d.get("prefill_tps") or {}).get("measured")]
            if dec: dt, src = round(sum(dec) / len(dec), 2), "resources.measured"
            if pre: pt = round(sum(pre) / len(pre), 2)
        except Exception:
            pass
        return float(cfg.get("prefill_tps") or pt or FALLBACK_PREFILL_TPS), float(cfg.get("decode_tps") or dt or FALLBACK_DECODE_TPS), src

    def calibrate(self, force: bool = False) -> dict:
        """Deterministically computes and persists cycle_s from max read/write windows + small buffer. Kept stable across cycles until force=True."""
        cfg = self.config()
        if cfg.get("cycle_s") and not force:
            return cfg
        pt, dt, src = self._measured_rates(cfg)
        c = calc_cycle(int(cfg["max_read_tokens"]), int(cfg["max_write_tokens"]), pt, dt, float(cfg["buffer_s"]))
        return self.save_config(
            cycle_s=c["cycle_s"],
            read_window_s=c["read_window_s"],
            write_window_s=c["write_window_s"],
            prefill_tps=c["prefill_tps"],
            decode_tps=c["decode_tps"],
            cycle_source=f"""{src} ({cfg["max_read_tokens"]}r/{c["prefill_tps"]} + {cfg["max_write_tokens"]}w/{c["decode_tps"]} + {c["buffer_s"]}s buf)""",
        )

    def note(self) -> str:
        return self.note_path.read_text(encoding="utf-8").strip() if self.note_path.exists() else "(first cycle - no prior self-note)"

    def save_note(self, text: str):
        self.note_path.parent.mkdir(parents=True, exist_ok=True)
        self.note_path.write_text(str(text or "").strip()[:2000], encoding="utf-8")

    def _log(self, rec: dict):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 3), **rec}, ensure_ascii=False) + "\n")

    def forget(self, before: float) -> int:
        """Takes the lines older than that out of the log."""
        if not self.log_path.exists(): return 0
        lines = self.log_path.read_text(encoding="utf-8").splitlines(keepends=True)
        keep = [x for x in lines if json.loads(x)["t"] >= before]
        if len(keep) < len(lines): self.log_path.write_text("".join(keep), encoding="utf-8")
        return len(lines) - len(keep)

    # --- Live Telemetry & Interjection Queue ---

    def active_runs(self) -> list:
        return [r for r in self.av.director.runs.values() if r.meta.get("state") in LIVE and r.plan.get("id") != "executive_tick" and not r.meta.get("warm")]

    def telemetry(self, now: float = None) -> dict:
        now = now or time.time()
        cfg = self.calibrate()
        runs = [_run_summary(r, now) for r in sorted(self.active_runs(), key=lambda r: (-int(r.meta.get("priority", 0)), float(r.meta.get("created") or 0)))]
        return {
            "clock": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "cycle_s": cfg["cycle_s"],
            "read_window_s": cfg.get("read_window_s"),
            "write_window_s": cfg.get("write_window_s"),
            "since_last_cycle_s": round(now - self._last_tick_end, 1) if self._last_tick_end else None,
            "cycle_count": self._cycle_count,
            "active_count": len(runs),
            "runs": runs,
        }

    def lifecycle(self) -> str:
        """Current entity lifecycle state: focused | background | off."""
        cfg = self.config()
        if not cfg.get("enabled", True): return "off"
        st = str(cfg.get("lifecycle") or "background")
        return st if st in ("focused", "background", "off") else "background"

    def set_lifecycle(self, state: str, user: str = "", cid: str = "") -> dict:
        """Transitions the entity between focused (Prepare), background (Let go), and off (Offload)."""
        if state not in ("focused", "background", "off"): raise ValueError(f"invalid lifecycle {state!r}")
        was = self.lifecycle()
        cfg = self.save_config(lifecycle=state, enabled=(state != "off"), off_by="person" if state == "off" else "")
        if state == "focused":
            self._just_started = (was == "off" or self._cycle_count == 0)
            self._wake.set()
        elif state == "background":
            self._wake.set()
        elif state == "off":
            self._interject_q.clear()
            self._wake.set()
        ev = {"kind": "lifecycle", "from": was, "to": state, "by": user, "user": user, "cid": cid, "account": cfg.get("account", "")}
        self._log(ev)
        if self.event_cb:
            try: self.event_cb(ev)
            except Exception: pass
        return {"lifecycle": state, "was": was, "cycle_s": cfg.get("cycle_s")}

    def after_reply(self, run, user: str, cid: str):
        """A response of the live conversation is finished: a look at it is due in after_reply_s. After a restart the first one also wakes the loop, unless a person switched it off."""
        self.stream = {"rid": run.id, "user": user, "cid": cid}
        cfg = self.config()
        if not cfg["after_reply"]: return
        if self.lifecycle() == "off":
            if cfg["off_by"] == "person": return
            self.set_lifecycle("background", user=user, cid=cid)
        self._after = {**self.stream, "t": time.time()}
        self._wake.set()

    def _branch_of_stream(self) -> dict:
        """What Slot 1 holds of the live conversation: {"system", "messages", "num_ctx", "kv_pool", "bound"}, from its latest finished response; {} when none is known since the start."""
        r = self.av.director.runs.get(self.stream.get("rid", ""))
        if not r or not r.data.get("framed"): return {}
        framed = [{k: v for k, v in m.items() if k != "images"} for m in r.data["framed"]]
        said = str(r.data.get("text") or "")
        head = framed[0]["content"] if framed[0]["role"] == "system" else ""
        return {"system": head, "messages": [*(framed[1:] if head else framed), *([{"role": "assistant", "content": said}] if said.strip() else [])], "num_ctx": r.data.get("num_ctx") or 0, "kv_pool": r.data.get("kv_pool") or "", "bound": (r.meta.get("bound") or {}).get("main") or {}}

    def on_run_failed(self, rid: str, label: str, error: str, user: str = "", cid: str = ""):
        """Autonomous troubleshooting trigger: wakes the executive loop when a branch/sub-agent fails (e.g. context window too small, OOM, tool error) so it can inspect, tweak, and restart it if permitted."""
        if self.lifecycle() == "off": return
        self._interject_q.append({
            "t": time.time(), "user": user, "cid": cid, "active_rid": rid, "priority": 1,
            "text": f"[AUTONOMOUS FAILURE ALERT] Run `{rid}` ({label}) failed: {error[:400]}. Inspect it (`inspect_run`), troubleshoot the cause (e.g. context window, parameters, or brief), and either tweak/restart it or call `wake_main_stream(..., kind='recovery')` with its recovery notes.",
        })
        self._wake.set()
        if self.event_cb:
            try: self.event_cb({"kind": "run_failed", "rid": rid, "label": label, "error": error[:200], "user": user, "cid": cid, "account": self.config().get("account", "")})
            except Exception: pass

    def interject(self, user: str, cid: str, text: str, active_rid: str = "", priority: int = 2):
        """Queues an immediate user interjection and wakes the loop now (absorbing the next cycle into this special turn)."""
        self._interject_q.append({"t": time.time(), "user": user, "cid": cid, "text": text, "active_rid": active_rid, "priority": priority})
        self._wake.set()
        if self.event_cb:
            try: self.event_cb({"kind": "interjection", "user": user, "cid": cid, "active_rid": active_rid, "account": self.config().get("account", "")})
            except Exception: pass

    # --- Executive Tool Actions (called by ExecutiveTools inside executive_tick) ---

    def act_inspect(self, rid: str, tail: int = 15) -> dict:
        r = self.av.director.runs.get(rid)
        if not r: return {"error": f"no run {rid!r}"}
        live_preview = {k: (v[-4:] if isinstance(v, list) else str(v)[:1200]) for k, v in (r.live or {}).items() if k != "steer"}
        return {"summary": _run_summary(r, time.time()), "journal_tail": _read_tail(r, int(tail)), "live": live_preview}

    def act_steer(self, rid: str, note: str, mode: str = "inject", where: str = "") -> dict:
        r = self.av.director.runs.get(rid)
        if not r: return {"error": f"no run {rid!r}"}
        if mode == "pause_and_bookmark":
            self.av.director.stop(rid, now=False)
            bm = {"t": round(time.time(), 1), "where": where or f"""state={r.meta.get("state")}""", "note": note, "session": r.data.get("session") or ""}
            r.keep_live("bookmark", bm)
            r.note("executive_bookmark", **bm)
            return {"ok": True, "mode": "pause_and_bookmark", "rid": rid, "bookmark": bm}
        q = list(r.live.get("steer") or [])
        q.append({"t": round(time.time(), 1), "by": "executive", "block": steer_block(where or "active run", note)})
        r.keep_live("steer", q)
        r.note("executive_steer", note=note[:300])
        return {"ok": True, "mode": "inject", "rid": rid, "queued": len(q)}

    def act_tweak(self, rid: str, values: dict, actor: str = "") -> dict:
        try: redo = self.av.director.tweak(rid, values, actor=actor or self.config().get("account", os.getenv("AI_USER", "aviary")))
        except (ValueError, PermissionError, KeyError) as e: return {"error": str(e)}
        return {"ok": True, "rid": rid, "redo": redo}

    async def act_stop_and_report(self, rid: str, reason: str, suggestion: str = "", user: str = "", cid: str = "") -> dict:
        r = self.av.director.runs.get(rid)
        if not r: return {"error": f"no run {rid!r}"}
        self.av.director.stop(rid, now=True)
        r.note("executive_stop", reason=reason, suggestion=suggestion)
        msg = f"""Stopped `{rid}` ({r.meta.get("label") or r.plan.get("name") or rid}): {reason}""" + (f"""\nSuggested adjustment: {suggestion}""" if suggestion else "")
        u, c = user or r.meta.get("owner", ""), cid or r.meta.get("notify_cid", "")
        if self.stream_reply_cb and u and c:
            await self.stream_reply_cb(u, c, msg, "executive")
        return {"ok": True, "rid": rid, "reported": bool(self.stream_reply_cb and u and c)}

    async def act_reply(self, user: str, cid: str, text: str) -> dict:
        if not (self.stream_reply_cb and user and cid): return {"error": "no stream callback or target conversation"}
        await self.stream_reply_cb(user, cid, text, "executive")
        return {"ok": True}

    async def act_wake_main(self, user: str, cid: str, summary: str, kind: str = "status") -> dict:
        """Calls the main stream to give a periodic status update or recover/re-delegate from a failed or context-exhausted sub-agent."""
        if not (self.wake_main_cb and user and cid): return {"error": "no wake_main callback or target conversation"}
        await self.wake_main_cb(user, cid, summary, kind)
        return {"ok": True, "woken": True, "kind": kind}

    # --- One Executive Tick (Regular Cycle OR Special Interjection Turn) ---

    async def tick(self, interjections: list = None, idle_check: bool = False, after: dict = None) -> dict:
        """One look: after a response (after), for messages written into a busy stream (interjections), on the clock while branches run, or the slow idle check. Skipped while the live conversation is answering, except for interjections."""
        just_started, self._just_started = self._just_started, False   # taken before anything can skip this look: left standing, the loop would call again at once, without end, and nothing else in the portal would get a turn
        if self._busy: return {"skipped": "already ticking"}
        cfg = self.calibrate()
        if self.lifecycle() == "off" and not interjections: return {"skipped": "off"}
        interjections, runs = list(interjections or []), self.active_runs()
        if after and self.av.router._served_slots(self.av, self._branch_of_stream().get("bound") or {}) == 1: return {"skipped": "one slot only: it belongs to the conversation"}
        if not interjections and any(r.plan.get("id") in ("ai_user_turn", "chat_turn") for r in runs): return {"skipped": "interactive_turn_active"}
        if not interjections and not runs and not idle_check and not just_started and not after: return {"skipped": "idle"}
        self._busy, t0 = True, time.time()
        kind = "interjection" if interjections else "after reply" if after else "startup" if just_started else "idle check" if idle_check else "cycle"
        self.now = {"kind": kind, "t": t0, "rid": ""}
        self._did = []
        try:
            telem, base = self.telemetry(t0), self._branch_of_stream()
            user = interjections[-1]["user"] if interjections else self.stream.get("user") or (runs[0].meta.get("owner", "") if runs else "")
            cid = interjections[-1]["cid"] if interjections else self.stream.get("cid") or (runs[0].meta.get("notify_cid", "") if runs else "")
            state = "\n\n".join(filter(None, [
                "A PERSON WROTE WHILE YOU WERE BUSY (handle this first):\n" + "\n".join(f"""- [{x["user"]}] (while {x.get("active_rid") or "nothing"} ran): {x["text"]}""" for x in interjections) if interjections else "",
                f"""Now: {time.strftime("%A %Y-%m-%d %H:%M:%S")}{f" (your response ended {t0 - after['t']:.0f} s ago)" if after else ""}""",
                f"Your last note: {self.note()}",
                f"State:\n{json.dumps(telem, ensure_ascii=False)}"]))
            pins = {"main": {k: base["bound"][k] for k in ("provider", "asset") if k in base["bound"]}} if base.get("bound") else {"main": cfg["role_pin"]} if cfg.get("role_pin") else self._identity_pin()
            rid = self.now["rid"] = await self.av.start("executive_tick", {
                "messages": [*base.get("messages", []), {"role": "user", "content": LOOK.format(kind=kind, rounds=int(cfg["max_rounds"]), state=state)}] if base else [{"role": "user", "content": f"TICK KIND: {kind}\n\n{state}"}],
                "system": base["system"] if base else EXEC_SYSTEM,
                "max_tokens": int(cfg["max_write_tokens"]), "rounds": int(cfg["max_rounds"]), "think": bool(cfg.get("think", False)),
                "target_user": user, "target_cid": cid, "session": f"""exec-{cfg["account"]}""", "id_slot": int(cfg["id_slot"]),
                **({"num_ctx": int(base["num_ctx"]), "kv_pool": base["kv_pool"], "kv_clone_from": 1} if base else {}),
            }, owner=user, pins=pins, priority=2 if interjections else int(cfg["priority"]), notify_cid=cid)
            state_, run = await self.av.director.wait(rid), self.av.director.runs[rid]
            self._cycle_count += 1
            rec = {"kind": kind, "rid": rid, "state": state_, "actual_s": round(time.time() - t0, 2), "cycle_s": cfg["cycle_s"], "active_runs": telem["active_count"], "interjections": len(interjections), "did": self._did, "error": run.meta.get("error", "")}
        except Exception as e:
            rec = {"kind": kind, "state": "error", "actual_s": round(time.time() - t0, 2), "cycle_s": cfg["cycle_s"], "did": self._did, "error": f"{type(e).__name__}: {e}"}
            print(f"[executive] look failed: {type(e).__name__}: {e}", flush=True)
        finally:
            self._busy, self._last_tick_end, self.now = False, time.time(), {}
        self._log(rec)
        self.recent = [*self.recent, {"t": t0, "kind": kind, "seconds": rec["actual_s"], "did": rec["did"], "note": self.note() if "keep_note" in rec["did"] else "", "state": rec["state"], "error": rec["error"]}][-20:]
        if self.event_cb: self.event_cb({"kind": "tick_end", "user": self.stream.get("user", ""), "cid": self.stream.get("cid", ""), "account": cfg.get("account", ""), "tick_kind": kind, **{k: v for k, v in rec.items() if k != "kind"}})
        return rec

    def _identity_pin(self) -> dict:
        """Uses the primary identity's model/pool if configured, else lets Aviary place automatically."""
        if self.av.lib.has("identity", "primary") and (m := self.av.lib.get("identity", "primary").get("model")):
            if str(m).startswith("~pool|"): return {"main": {"pool": str(m).split("|", 1)[1]}}
            if "|" in str(m): p, a = str(m).split("|", 1); return {"main": {"provider": p, "asset": a}}
        return {}

    async def loop(self):
        """Main background loop: sleeps at 0 tokens when idle; wakes on deterministic cycle_s when runs are live, or immediately on user interjection (which absorbs the next cycle and resets the clock)."""
        while True:
            cfg = self.calibrate()
            if not cfg.get("enabled", True):
                await asyncio.sleep(5.0)
                continue
            lc = self.lifecycle()
            if lc == "off":
                self._wake.clear()
                try: await asyncio.wait_for(self._wake.wait(), timeout=10.0)
                except asyncio.TimeoutError: pass
                continue
            if self._just_started:
                await self.tick()
                continue
            due = (self._after["t"] + float(cfg["after_reply_s"]) - time.time()) if self._after else None
            self._wake.clear()
            timed_out = False
            try: await asyncio.wait_for(self._wake.wait(), timeout=max(0.05, due) if due is not None else float(cfg["cycle_s"]) if self.active_runs() else float(cfg.get("idle_cycle_s") or 900.0))
            except asyncio.TimeoutError: timed_out = True
            if self._interject_q:
                pending, self._interject_q[:] = self._interject_q[:], []
                await self.tick(interjections=pending)
            elif self.lifecycle() == "off": continue
            elif self._after:
                if time.time() - self._after["t"] < float(cfg["after_reply_s"]): continue   # woken early: the delay runs on
                after, self._after = self._after, None
                await self.tick(after=after)   # skipped when a new message is being answered already: that answer brings its own look
            elif timed_out: await self.tick(idle_check=not self.active_runs())


# --- Executive Toolset (registered into Aviary's agent_loop for executive_tick) ---

class ExecutiveTools:
    """Tools exposed ONLY to the executive_tick pipeline (cfg["executive"] = True)."""
    def __init__(self, cfg, ctx):
        self.cfg, self.ctx = cfg, ctx
        self.ex = ctx.director.aviary.executive
        self.user = str(cfg.get("target_user") or ctx.run.meta.get("owner") or "")
        self.cid = str(cfg.get("target_cid") or "")

    async def open(self) -> str:
        return ""

    async def tools(self) -> list:
        from . import agent_loop as AL
        return [
            AL._tool("inspect_run", "Read recent journal rounds, errors, and live transcript/state of an active run.", {"rid": AL._p("string", "run id"), "tail": AL._p("integer", "recent journal lines (default 15)")}, ["rid"], read_only=True),
            AL._tool("steer_run", "Inject a 'Where you were / New info / Direction' context block into a live run's next round (preserving KV cache), or cleanly pause_and_bookmark it.", {"rid": AL._p("string", "run id"), "note": AL._p("string", "new information or steering guidance"), "mode": AL._p("string", "'inject' (default) or 'pause_and_bookmark'"), "where": AL._p("string", "short summary of where the run was")}, ["rid", "note"]),
            AL._tool("tweak_run", "Update declared tunable parameters mid-run (Director.tweak), invalidating only downstream steps.", {"rid": AL._p("string", "run id"), "values": {"type": "object", "description": "key: new_value map"}}, ["rid", "values"]),
            AL._tool("stop_and_report", "Stop a stalled, looping, or drifting run immediately and post a summary + fix suggestion to the user's stream.", {"rid": AL._p("string", "run id"), "reason": AL._p("string", "why it was stopped"), "suggestion": AL._p("string", "concrete adjustment for restarting")}, ["rid", "reason"]),
            AL._tool("reply_to_stream", "Post an immediate concise reply or status update into the user's stream (use during user interjections when the main turn is busy).", {"text": AL._p("string", "concise message to the user")}, ["text"]),
            AL._tool("wake_main_stream", "Wake the main stream (when free) to deliver a periodic status update or hand off a failed/context-limit sub-agent's notes & proposals so the entity can tweak and re-delegate.", {"summary": AL._p("string", "status or recovery packet (include run id, notes, proposed files, error, and suggested next step)"), "kind": AL._p("string", "'status' or 'recovery'"), "respond": AL._p("boolean", "true (default): the live conversation answers it now. false: it is written there and only known by the next turn")}, ["summary"]),
            *([AL._tool("refresh_cache", "Have the live conversation read into Slot 1 again when that is free (a low-priority Prepare), so the next answer starts at once. For when its cache is said to be stale.", {})] if self.ex.refresh_cb else []),
            AL._tool("keep_note", "Save your short recycled self-note (~1-4 sentences) for the next executive cycle.", {"note": AL._p("string", "what you are watching, what you nudged, what you expect next")}, ["note"]),
        ]

    async def call(self, name: str, a: dict):
        self.ex._did.append(name)
        if name == "refresh_cache": return True, json.dumps({"ok": True, "said": await self.ex.refresh_cb(self.user, self.cid)}, ensure_ascii=False)
        if name == "inspect_run": return True, json.dumps(self.ex.act_inspect(a["rid"], a.get("tail") or 15), ensure_ascii=False, default=str)[:6000]
        if name == "steer_run": return True, json.dumps(self.ex.act_steer(a["rid"], a["note"], a.get("mode") or "inject", a.get("where") or ""), ensure_ascii=False)
        if name == "tweak_run": return True, json.dumps(self.ex.act_tweak(a["rid"], a.get("values") or {}), ensure_ascii=False)
        if name == "stop_and_report": return True, json.dumps(await self.ex.act_stop_and_report(a["rid"], a["reason"], a.get("suggestion") or "", self.user, self.cid), ensure_ascii=False)
        if name == "reply_to_stream": return True, json.dumps(await self.ex.act_reply(self.user, self.cid, a["text"]), ensure_ascii=False)
        if name == "wake_main_stream": return True, json.dumps(await self.ex.act_wake_main(self.user, self.cid, a["summary"], "note" if a.get("respond") is False else a.get("kind") or "status"), ensure_ascii=False)
        if name == "keep_note": self.ex.save_note(a["note"]); return True, json.dumps({"ok": True, "saved": True})
        return False, f"unknown executive tool {name!r}"

    async def close(self, status) -> dict: return {}


def register():
    from . import agent_loop as AL
    AL.register_toolset("executive", ExecutiveTools, lambda cfg: bool(cfg.get("executive")))
