"""director.py - carries out general sDAG plans (plan.py). The plan says what; the director decides how: straight sequential segments execute as a lightweight linked-list fast path, branched segments run concurrently as a graph network across lanes and priorities.
Runs are durable folders (<root>/<run id>/: plan.json, run.json, kept/<key>.json, live/<key>.json, once/<step id>, journal.jsonl).
Supports partial restart, amend() on stopped runs, and live mid-run tweak() on tunable keys (marking only downstream steps stale without disturbing unrelated branches)."""
import shutil, json, time, uuid, asyncio
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, unquote
from . import plan as P

LIVE = ("running", "stopping")

class Run:
    def __init__(self, folder: Path):
        self.dir, self.id, self.plan, self.meta = folder, folder.name, json.loads((folder / "plan.json").read_text()), json.loads((folder / "run.json").read_text())
        self.data, self.busy = {unquote(f.stem): json.loads(f.read_text()) for f in (folder / "kept").glob("*.json")}, {}
        self.live = {unquote(f.stem): json.loads(f.read_text()) for f in (folder / "live").glob("*.json")}
        self.watchers, self.state_listeners, self.rest = [], [], asyncio.Event()
        if self.meta["state"] not in LIVE: self.rest.set()

    def note(self, what: str, **more):
        with open(self.dir / "journal.jsonl", "a") as f: f.write(json.dumps({"t": round(time.time(), 3), "what": what, **more}, ensure_ascii=False) + "\n")

    def emit(self, step: dict, event: dict):
        for fn in self.watchers: fn(step, event)

    def state(self, state: str, **more):
        self.meta.update(state=state, **more)
        self.rest.clear() if state in LIVE else self.rest.set()
        (self.dir / "run.json").write_text(json.dumps(self.meta, indent=1))
        self.note("state", state=state, **more)
        for fn in list(self.state_listeners):
            try: fn(self, state)
            except Exception as e: print(f"[director] state listener error: {e}", flush=True)

    def keep(self, values: dict):
        for k, v in values.items():
            tmp = self.dir / "kept" / f"""{quote(k, safe="")}.tmp"""
            tmp.write_text(json.dumps(v, ensure_ascii=False))
            tmp.replace(tmp.with_suffix(".json"))

    def keep_live(self, key: str, value):
        (self.dir / "live").mkdir(exist_ok=True)
        tmp = self.dir / "live" / f"""{quote(key, safe="")}.tmp"""
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(tmp.with_suffix(".json"))
        self.live[key] = value

    def view(self) -> dict:
        have = set(self.data)
        return {**self.meta, "id": self.id, "name": self.plan.get("name", ""), "done": [s["id"] for s in self.plan["steps"] if P.mark(s) in have], "busy": sorted(self.busy), "course": P.course(self.plan, have), "segments": P.segments(self.plan, have), "unreached": P.unreached(self.plan, have)}

def _named(plan: dict, k: str) -> str: return f"""{(plan.get("params") or {}).get(k, {}).get("label") or k} ({k})"""

class Director:
    def __init__(self, root: Path, types: dict, lane=None, caps: dict = None, on_restart: str = "ask", place=None, resolve=None):
        self.root, self.types, self.lane, self.caps, self.runs, self.held = Path(root), types, lane or (lambda run, step: None), caps or {}, {}, {}
        self.place, self.placing, self.resolve, self.on_state = place, set(), resolve, []
        self.on_restart = on_restart   # "ask" | "go" | "continue"
        self.root.mkdir(parents=True, exist_ok=True)

    # --- Runs ---

    def create(self, plan: dict, inputs: dict = None, owner: str = "", priority: int = 0, rid: str = "", overrides: dict = None) -> str:
        inputs = P.start_keys(plan, inputs)
        if miss := sorted(P.given(plan) - set(inputs)): raise ValueError(f"""this plan needs: {", ".join(_named(plan, k) for k in miss)} - set it where the run is started""")
        verbatim = {name: fn.verbatim for name, fn in self.types.items() if hasattr(fn, "verbatim")}
        plan = P.expand(plan, inputs, verbatim, resolve=self.resolve, overrides=overrides)
        # Ensure sub-pipeline internal defaults added during expansion are present in starting data
        inputs = P.start_keys(plan, inputs)
        P.check(plan, self.types)
        folder = self.root / (rid or f"""{time.strftime("%Y%m%d-%H%M%S")}-{uuid.uuid4().hex[:4]}""")
        for d in ("kept", "once"): (folder / d).mkdir(parents=True)
        (folder / "plan.json").write_text(json.dumps(plan, indent=1))
        (folder / "run.json").write_text(json.dumps({"state": "new", "owner": owner, "priority": int(priority), "created": time.time()}, indent=1))
        self.runs[folder.name] = run = Run(folder)
        run.state_listeners.extend(self.on_state)
        run.keep(inputs)
        run.data.update(inputs)
        run.note("created", owner=owner, plan=plan.get("id", ""))
        return run.id

    def open(self) -> list:
        """Reads every run folder at startup. Interrupted runs auto-resume when on_restart is "go" or "continue"."""
        on = []
        for folder in sorted(d for d in self.root.iterdir() if (d / "run.json").exists()):
            self.runs[folder.name] = run = Run(folder)
            run.state_listeners.extend(self.on_state)
            if run.meta["state"] not in LIVE: continue
            run.state("interrupted")
            if run.plan.get("on_restart", self.on_restart) in ("go", "continue") and not run.meta.get("parent"): on.append(run.id)
        return on

    def go(self, rid: str):
        run = self.runs[rid]
        for k in ("error", "held_at"): run.meta.pop(k, None)
        run.state("running")
        self._fill()

    async def wait(self, rid: str) -> str:
        await self.runs[rid].rest.wait()
        return self.runs[rid].meta["state"]

    def stop(self, rid: str, now: bool = False):
        run = self.runs[rid]
        run.state("stopping" if run.busy else "stopped")
        if now: [t.cancel() for t in run.busy.values()]

    def amend(self, rid: str, values: dict, source: dict, overrides: dict = None) -> list:
        """Changes inputs on a stopped run and invalidates only affected downstream steps."""
        run = self.runs[rid]
        if run.meta["state"] in LIVE: raise ValueError(f"{rid} is under way: stop it first")
        changed = {k: v for k, v in values.items() if k in P.given(source) and run.data.get(k) != v}
        verbatim = {name: fn.verbatim for name, fn in self.types.items() if hasattr(fn, "verbatim")}
        plan = P.expand(source, {**{k: run.data[k] for k in P.given(source) if k in run.data}, **changed}, verbatim, resolve=self.resolve, overrides=overrides)
        P.check(plan, self.types)
        old = {s["id"]: s for s in run.plan["steps"]}
        if set(old) != {s["id"] for s in plan["steps"]}: raise ValueError(f"""the steps of {plan.get("name") or rid} have changed since this run started: run it again instead""")
        redo = {s["id"] for s in plan["steps"] if s.get("config") != old[s["id"]].get("config") or P.needs(s) & set(changed)}
        redo |= P.downstream(plan, {k for s in plan["steps"] if s["id"] in redo for k in P.gives(s)})
        for k in {x for s in plan["steps"] if s["id"] in redo for x in (P.mark(s), *P.gives(s))}:
            run.data.pop(k, None)
            (run.dir / "kept" / f"""{quote(k, safe="")}.json""").unlink(missing_ok=True)
        (run.dir / "plan.json").write_text(json.dumps(plan, indent=1))
        run.plan = plan
        run.keep(changed)
        run.data.update(changed)
        run.state("stopped")
        run.note("amended", keys=sorted(changed), redo=sorted(redo))
        return sorted(redo)

    def tweak(self, rid: str, values: dict, actor: str = "") -> list:
        """Mid-run change-point tweak for tunable keys (works while a run is live or paused).
        Validates against plan['tunable'] specs when declared (writers, range, choices), updates the keys, invalidates only non-busy downstream steps, and keeps unrelated/upstream work intact."""
        run = self.runs[rid]
        tunable = run.plan.get("tunable") or {}
        changed = {}
        for k, v in values.items():
            if tunable and k not in tunable: raise ValueError(f"{k!r} is not declared tunable in this plan (tunable: {sorted(tunable)})")
            if spec := tunable.get(k):
                if (w := spec.get("writers")) and actor and actor not in w: raise PermissionError(f"{actor} may not tweak {k!r} (writers: {w})")
                if (rng := spec.get("range")) and not (rng[0] <= v <= rng[1]): raise ValueError(f"{k!r}: {v} outside range {rng}")
                if (ch := spec.get("choices")) and v not in ch: raise ValueError(f"{k!r}: {v!r} not in choices {ch}")
            if run.data.get(k) != v: changed[k] = v
        if not changed: return []
        redo = P.downstream(run.plan, set(changed)) - set(run.busy)
        for k in {x for s in run.plan["steps"] if s["id"] in redo for x in (P.mark(s), *P.gives(s))}:
            run.data.pop(k, None)
            (run.dir / "kept" / f"""{quote(k, safe="")}.json""").unlink(missing_ok=True)
        run.keep(changed)
        run.data.update(changed)
        run.note("tweaked", keys=sorted(changed), redo=sorted(redo), actor=actor)
        if run.meta["state"] == "running": self._fill()
        return sorted(redo)

    def remove(self, rid: str):
        if self.runs[rid].meta["state"] in LIVE: raise ValueError(f"{rid} is under way: stop it first")
        for r in [r for r in self.runs if r == rid or r.startswith(rid + "~")]: shutil.rmtree(self.runs.pop(r).dir)

    def decide(self, rid: str, step_id: str, again: bool = False, values: dict = None):
        run = self.runs[rid]
        step = next(s for s in run.plan["steps"] if s["id"] == step_id)
        if again: (run.dir / "once" / step_id).unlink()
        else:
            out = {**(values or {}), P.mark(step): True}
            run.keep(out)
            run.data.update(out)
        run.note("decided", step=step_id, again=again)

    # --- Enactment (segmented: linked-list fast path on width-1 chains, graph dispatch on branches) ---

    def _try_start(self, run: Run, step: dict) -> str:
        """Attempts to start one step. Returns 'started', 'held', 'placing', or 'waiting'."""
        if step.get("once") and (run.dir / "once" / step["id"]).exists():
            run.state("held", held_at=step["id"], error=f"""{step["id"]} was started before and its end was not kept: decide whether it may run again""")
            return "held"
        if self.place and (todo := P.roles_of(run.plan, step) - set(run.meta.setdefault("bound", {}))):
            if (run.id, step["id"]) not in self.placing:
                self.placing.add((run.id, step["id"]))
                asyncio.ensure_future(self._placed(run, step, todo))
            return "placing"
        lane = self.lane(run, step)
        if lane and len(self.held.setdefault(lane, set())) >= self.caps.get(lane, 1): return "waiting"
        if lane: self.held[lane].add((run.id, step["id"]))
        if step.get("once"): (run.dir / "once" / step["id"]).touch()
        run.busy[step["id"]] = asyncio.ensure_future(self._step(run, step, lane))
        return "started"

    def _fill(self):
        for run in sorted((r for r in self.runs.values() if r.meta["state"] == "running"), key=lambda r: (-r.meta["priority"], r.meta["created"])):
            ready = P.ready(run.plan, set(run.data), run.busy)
            for step in ready:
                if self._try_start(run, step) == "held": break
            if run.meta["state"] == "running" and not run.busy and not ready:
                run.state("done", ended=time.time(), unreached=P.unreached(run.plan, set(run.data)))

    async def lend(self, run: Run, step: dict, coro):
        lane = self.lane(run, step)
        if not lane or (run.id, step["id"]) not in self.held.get(lane, set()): return await coro
        self.held[lane].discard((run.id, step["id"]))
        self._fill()
        try: return await coro
        finally:
            while len(self.held.setdefault(lane, set())) >= self.caps.get(lane, 1): await asyncio.sleep(0.2)
            self.held[lane].add((run.id, step["id"]))

    async def _placed(self, run: Run, step: dict, todo: set):
        try: await self.place(run, todo)
        except Exception as e:
            if run.meta["state"] == "running" and not run.busy: run.state("unplaced", error=f"""{step["id"]}: {e}""")
            elif run.meta["state"] == "running": run.meta["error"] = f"""{step["id"]}: {e}"""
        self.placing.discard((run.id, step["id"]))
        self._fill()

    async def _step(self, run: Run, step: dict, lane):
        run.note("start", step=step["id"], lane=lane)
        t0, out, err = time.time(), None, None
        took = {**{k: run.data[k] for k in P.needs(step)}, **{name: [run.data[k] for k in ks] if isinstance(ks, list) else run.data[ks] for name, ks in step.get("from", {}).items()}}
        warm, fn = run.meta.get("warm"), self.types[step["type"]]
        try:
            out = {**({k: None for k in P.gives(step)} if warm and not getattr(fn, "warm", False) else {step.get("as", {}).get(k, k): v for k, v in (await fn(step.get("config") or {}, took, SimpleNamespace(run=run, step=step, director=self)) or {}).items()}), P.mark(step): True}
        except asyncio.CancelledError:
            err = "stopped"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            if warm:
                out, err = {**{k: None for k in P.gives(step)}, P.mark(step): True}, None
                run.note("warm_skip", step=step["id"], why=f"{type(e).__name__}: {e}")
        if lane: self.held[lane].discard((run.id, step["id"]))
        del run.busy[step["id"]]
        if out:
            if P.keeps(run.plan, step) and not warm: run.keep(out)
            run.data.update(out)
        run.note("end", step=step["id"], seconds=round(time.time() - t0, 3), kept=bool(out) and P.keeps(run.plan, step), **({"error": err} if err else {}))
        if err and err != "stopped" and run.meta["state"] == "running": run.state("failed", error=f"""{step["id"]}: {err}""")
        if run.meta["state"] == "stopping" and not run.busy: run.state("stopped")
        # Linked-list fast path: if only this run is active and exactly one successor is ready in a straight chain, start it immediately without scanning all runs.
        if run.meta["state"] == "running" and not run.busy and len([r for r in self.runs.values() if r.meta["state"] == "running"]) == 1:
            nxt = P.ready(run.plan, set(run.data), run.busy)
            if len(nxt) == 1:
                if self._try_start(run, nxt[0]) == "started": return
        self._fill()
