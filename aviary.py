"""aviary.py - Aviary, the portal's general sDAG workflow & AI resource tool: carries out plans for anyone in the portal, with no screens of its own.
What it holds: a library (pipelines, binding profiles, providers, anything else kept as JSON objects), a director for runs (with sub-pipeline resolution, linked-list fast paths, and live tweak), step types, and measurements."""
import json, time, asyncio
from pathlib import Path
from .providers import ProviderError
from . import plan as P, roles, steps, providers, access, agent_loop, agents, reach, code_index, seen, catalog, fit, router as pre_router
from .library import Library
from .director import Director
from .measure import Measure
from .schedule import Schedule
from .resources import Resources
from .executive import Executive, register as _register_exec

TOOL_META = {"label": "Aviary", "icon": "&#x2699;", "description": "Carries out sDAG pipelines: general plans as data, roles bound to providers, resumable runs"}
AVIARY = None
TIDY_S = 3600   # how often what is older than the policy keeps is cleared; the first time that long after a start

class Aviary:
    def __init__(self, data: Path, shipped: list = (), on_restart: str = "ask"):
        self.data, self.lib, self.types = Path(data), Library(Path(data) / "library", shipped), dict(steps.TYPES)
        self.types["agent"], agent_loop.SPACES_DIR, code_index.INDEX_DIR = agent_loop.agent, self.data / "agent_spaces", self.data / "code_index"
        self.types["ingress_route"], self.types["spawn_branch"] = pre_router.step_ingress_route, pre_router.step_spawn_branch
        agent_loop.SPACES_DIR.mkdir(parents=True, exist_ok=True)
        self.director = Director(Path(data) / "runs", self.types, lane=self._lane, on_restart=on_restart, place=self.bind, resolve=lambda pid: self.lib.get("pipeline", pid))
        providers.translator = lambda tid: self.lib.get("translator", tid)
        self.director.aviary, self.bi = self, None
        self.access = access
        self.schedule = Schedule(self, Path(data))
        self.seen = seen.Seen(Path(data) / "seen.json")
        self.catalog, catalog.DIR = catalog, self.data / "catalog"
        self.resources = Resources(Path(data) / "resources.db", self.lib)
        roles.SPEED = self.resources.speed
        roles.RESOURCES = self.resources
        self.measure = Measure(Path(data) / "measure.db", self.director)
        self.router, self.tidied = pre_router, {}
        self.executive = Executive(self, Path(data))
        _register_exec()

    def status(self, kind: str, oid: str) -> str: return self.schedule.status(oid) if kind == "schedule" else ""
    def _lane(self, run, step: dict): return ((run.meta.get("bound") or {}).get((step.get("config") or {}).get("role")) or {}).get("lane")

    async def bind(self, run, todo: set):
        start, bound = {k: run.data[k] for k in P.given(run.plan) if k in run.data}, run.meta.setdefault("bound", {})
        for role in sorted(todo):
            need = run.plan["roles"][role]
            cands, pin = roles.candidates(self.lib, role, run.meta.get("profiles", [])), (run.meta.get("pins") or {}).get(role)
            if need.get("optional") and not pin and (not cands or need.get("pinned_only")) and not need.get("own_first"): bound[role] = None
            elif need.get("own_first") and not pin: bound[role] = await self._own_first(run, role, need, cands, start)
            else: bound[role] = await roles.place(self.lib, role, need, cands, pin, roles.facts(need, start, run.meta.get("case")), owner=run.meta.get("owner", ""))
            self.director.caps.update({x["lane"]: await self._streams(x) for x in ((bound[role], *bound[role].get("also", [])) if bound[role] else ())})
            if bound[role]: run.note("placed", role=role, provider=bound[role]["provider"], asset=bound[role]["asset"], fits=bound[role]["fits"], will=bound[role].get("will", ""), need_gb=bound[role].get("need_gb"), pinned=bound[role].get("pinned", False))
        run.meta["bound"] = bound

    async def _own_first(self, run, role: str, need: dict, cands: list, start: dict):
        o, bound = need["own_first"], run.meta.setdefault("bound", {})
        if o not in bound: await self.bind(run, {o})
        if (b := bound.get(o)):
            try: return {**await roles._fit_all(self.lib, need.get("needs") or [], {"provider": b["provider"], "asset": b["asset"]}, run.meta.get("owner", "")), "pinned": False, "passed": [], "own": o}
            except ValueError: pass
        try: return await roles.place(self.lib, role, need, cands, None, roles.facts(need, start, run.meta.get("case")), owner=run.meta.get("owner", ""))
        except ValueError: return None

    async def _streams(self, x: dict) -> int:
        if x.get("streams"): return int(x["streams"])
        try: return int(next((a.get("slots") or 1 for a in await providers.assets(self.lib.get("provider", x["provider"])) if a["name"] == x["asset"]), 1))
        except providers.ProviderError: return 1

    async def start(self, plan, inputs: dict = None, owner: str = "", profiles: list = (), pins: dict = None, priority: int = 0, watch=None, may: list = (), case: dict = None, overrides: dict = None, notify_cid: str = "") -> str:
        rid = self.director.create(self.lib.get("pipeline", plan) if isinstance(plan, str) else plan, inputs, owner, priority, overrides=overrides)
        self.director.runs[rid].meta.update(profiles=list(profiles), pins=pins or {}, may=list(may), case=case or {}, **({"notify_cid": notify_cid} if notify_cid else {}))
        if watch: self.director.runs[rid].watchers.append(watch)
        await self.go(rid)
        return rid

    def tweak(self, rid: str, values: dict, actor: str = "") -> list:
        """Writes tunable keys mid-run, marking only downstream steps stale."""
        return self.director.tweak(rid, values, actor=actor)

    async def warm(self, plan, inputs: dict = None, owner: str = "", profiles: list = (), pins: dict = None, roles: list = (), may: list = (), case: dict = None, hold: bool = False) -> dict:
        rid = self.director.create(self.lib.get("pipeline", plan) if isinstance(plan, str) else plan, inputs, owner)
        run = self.director.runs[rid]
        run.meta.update(profiles=list(profiles), pins=pins or {}, may=list(may), case=case or {}, warm=True, warm_roles=list(roles), **({"warm_hold": {"by": owner}} if hold else {}))
        try:
            await self.go(rid)
            await self.director.wait(rid)
            return {**run.meta.get("warmed", {}), **({"_unplaced": run.meta["error"]} if run.meta.get("error") else {})}
        finally:
            if run.meta["state"] in ("running", "stopping"): self.director.stop(rid, now=True)
            if run.meta["state"] not in ("running", "stopping"): self.director.remove(rid)

    async def sub(self, parent, rid: str, plan: dict, inputs: dict, roles: dict = None, priority: int = None, pins: dict = None) -> str:
        if roles and (todo := {m for m in roles.values() if m in (parent.plan.get("roles") or {}) and m not in (parent.meta.get("bound") or {})}): await self.bind(parent, todo)
        if rid not in self.director.runs: self._made(parent, rid, plan, inputs, roles, priority=priority, own_pins=pins, parent=parent.id)
        child = self.director.runs[rid]
        if parent.emit not in child.watchers: child.watchers.append(parent.emit)
        if child.meta["state"] != "done": await self.go(rid)
        return await self.director.wait(rid)

    def _made(self, by, rid: str, plan: dict, inputs: dict, roles: dict = None, /, priority: int = None, own_pins: dict = None, **meta):
        """A run made from another one (by), with its people, profiles and models; meta goes into the new run's own ("by" there is the account it works as). own_pins: models or pools of its own, which stand above what it would have from there."""
        prio = by.meta.get("priority", 0) if priority is None else int(priority)
        self.director.create(plan, inputs, by.meta.get("owner", ""), prio, rid=rid)
        same = {r: {k: by.meta["bound"][mine][k] for k in ("provider", "asset", "also") if k in by.meta["bound"][mine]} for r, mine in (roles or {}).items() if (by.meta.get("bound") or {}).get(mine)}
        self.director.runs[rid].meta.update(profiles=by.meta.get("profiles", []), pins={**by.meta.get("pins", {}), **same, **(own_pins or {})}, may=by.meta.get("may", []), case=by.meta.get("case", {}), **({"notify_cid": by.meta["notify_cid"]} if by.meta.get("notify_cid") else {}), **meta)

    async def beside(self, parent, rid: str, plan: dict, inputs: dict, roles: dict = None, label: str = "", priority: int = None, pins: dict = None) -> str:
        self._made(parent, rid, plan, inputs, roles, priority=priority, own_pins=pins, started_by=parent.id, label=label)
        await self.go(rid)
        return self.director.runs[rid].meta["state"]

    def policy(self) -> dict:
        return {k: v for root in self.lib.shipped if (root / "policy" / "aviary.json").exists() for k, v in json.loads((root / "policy" / "aviary.json").read_text()).items()} | (self.lib.get("policy", "aviary") if self.lib.origin("policy", "aviary") == "mine" else {})

    def allows(self, what: str, user: str, admin: bool) -> bool:
        rule = self.policy().get(what, "nobody")
        return rule == "everyone" or (rule == "admins" and admin) or (isinstance(rule, list) and user in rule)

    def space(self, sid: str, owner: str = "") -> tuple:
        root = self.lib.get("space", sid)["root"]
        if "{owner}" in root and not owner: raise ValueError(f"the space {sid} is each person's own folder, and this work belongs to nobody")
        root, store = Path(root.replace("{owner}", Path(owner).name)), self.data / "proposals" / sid / (Path(owner).name if "{owner}" in root else "")
        if (root / "_shadow").is_dir() and not store.exists():
            store.parent.mkdir(parents=True, exist_ok=True)
            (root / "_shadow").rename(store)
        fm = self.bi.FileManager(root)
        return fm, self.bi.ShadowStore(fm, store)

    async def go(self, rid: str):
        run = self.director.runs[rid]
        run.meta["bound"] = {r: b for r, b in run.meta.get("bound", {}).items() if r in (run.meta.get("pins") or {})}
        first = {r for st in P.ready(run.plan, set(run.data)) for r in P.roles_of(run.plan, st)}
        try: await self.bind(run, first - set(run.meta["bound"]))
        except (ValueError, ProviderError) as e: return run.state("unplaced", error=str(e))
        run.meta.pop("error", None)
        self.director.go(rid)

    async def open(self):
        for rid in [r for r in self.director.open() if not self.director.runs[r].meta.get("warm")]: await self.go(rid)
        for rid in [r for r, x in self.director.runs.items() if x.meta.get("warm")]:
            self.director.runs[rid].state("stopped")
            self.director.remove(rid)

    def view(self, rid: str) -> dict: return self.director.runs[rid].view()

    # --- What is kept, and for how long ---

    async def tidy(self) -> dict:
        """Clears what is older than the policy keeps (keep_runs_days, keep_figures_days; 0: for ever): the folders of runs that are over, then measurements and the executive's log. A run's figures are read before its folder goes. {"t", "runs", "work", "log"}."""
        pol, now, out = self.policy(), time.time(), {"runs": 0, "work": 0, "log": 0}
        if days := float(pol["keep_runs_days"]):
            if old := self.director.ended_before(now - days * 86400): self.measure.sync()
            for rid in old:
                if rid in self.director.runs: self.director.remove(rid); out["runs"] += 1
                await asyncio.sleep(0)   # one at a time: the portal goes on answering
        if days := float(pol["keep_figures_days"]): out.update(work=self.measure.forget(now - days * 86400), log=self.executive.forget(now - days * 86400))
        self.tidied = {"t": now, **out}
        if any(out.values()): print(f"""[aviary] cleared by age: {out["runs"]} runs, {out["work"]} measurements, {out["log"]} log lines""", flush=True)
        return self.tidied

    async def keeping(self):
        while True:
            await asyncio.sleep(TIDY_S)
            await self.tidy()

def _old_data(data: Path):
    old = data.parent / "engine"
    if not old.is_dir() or any(data.iterdir()): return
    data.rmdir()
    old.rename(data)
    if (data / "library" / "policy" / "engine.json").exists(): (data / "library" / "policy" / "engine.json").rename(data / "library" / "policy" / "aviary.json")
    print(f"--- aviary: data moved from {old} to {data} ---")

def init_module(env):
    global AVIARY
    _old_data(Path(env["data_dir"]))
    AVIARY = Aviary(Path(env["data_dir"]), [Path(__file__).parent / "library"])
    AVIARY.bi = env["tools"]["built_ins"]
    AVIARY.env = env   # what the portal gives its tools: the other tools, the push to a person's open pages
    env["register_startup"](AVIARY.open)
    env["register_startup"](AVIARY.schedule.loop)
    env["register_startup"](AVIARY.executive.loop)
    env["register_startup"](AVIARY.keeping)
    print(f"""[aviary] ready | shipped pipelines: {sorted(f.stem for f in (Path(__file__).parent / "library" / "pipeline").glob("*.json")) or "NONE"}""")
    for f in AVIARY.lib.stale(): print(f"--- aviary: {f} is retired (no longer shipped) and ignored; it can be deleted ---")
