"""roles.py - a plan names roles, never machines or models. A role is what a plan needs: {"needs": [capabilities], "about", "facts": {name: expression over the run's starting keys, or {"is": that expression, "label": what it means to a person, "kind": "number" | "yes/no"}}}.
What fills a role is a list of candidates, in order of preference: [{"asset", "provider", "when": expression, "body": {request defaults}, "streams": n, "note"}]. A candidate may name a "pool" (access.py) instead of an asset: any member of that set that fits, so the choice among machines and models is made when the work starts, from what is free. "also": further candidates used together with it, for a role that takes several assets at once. "when" says the cases a candidate is for, over the role's facts and the caller's own (the run's "case": speed wanted, how private, ...); none = always. One role can so be a small quick model by default, a larger one for a long prompt and another when images come with it.
Candidates come from profiles (library kind "bindings": {"id", "inherits", "roles": {role: [candidates] or one candidate}}); a later profile's list for a role replaces an earlier one's. A pin ({role: candidate}, from the run) stands above all of it: it is used or the run is not placed, nothing is switched.
Without a pin the first candidate whose case holds, which a provider offers and which fits there (the provider's own plan) is taken, and the ones passed over are recorded with the reason. Nothing is guessed: a role with nothing said and several possible assets is refused with the choices."""
import re, asyncio
from . import providers, access

_SAFE = {"len": len, "str": str, "int": int, "float": float, "bool": bool, "min": min, "max": max, "sum": sum, "any": any, "all": all, "isinstance": isinstance}

def chain(lib, ids: list) -> list:
    """The profiles in the order they apply: each one's "inherits" before itself."""
    out = []
    for i in ids:
        prof = lib.get("bindings", i)
        out += [*chain(lib, [prof["inherits"]] if prof.get("inherits") else []), prof]
    return out

def candidates(lib, role: str, profiles: list) -> list:
    """The role's candidates as the profiles leave them (the last profile that speaks of the role decides)."""
    said = [p["roles"][role] for p in chain(lib, profiles) if p.get("roles", {}).get(role)]
    return [c for c in (said[-1] if isinstance(said[-1], list) else [said[-1]]) if c.get("asset") or c.get("provider") or c.get("pool")] if said else []

def facts(need: dict, start: dict, case: dict = None) -> dict:
    """The case a role is filled for: the role's own facts worked out from the run's starting keys, then what the caller said of the case."""
    return {**{k: eval(x if isinstance(x, str) else x["is"], {"__builtins__": _SAFE, **start}) for k, x in (need.get("facts") or {}).items()}, **(case or {})}

def holds(when: str, case: dict) -> bool:
    """A name the case does not have makes the condition not hold (a candidate for "images" is not for a run that says nothing of images)."""
    try: return bool(eval(when, {"__builtins__": _SAFE, **case})) if when else True
    except NameError: return False

SPEED = lambda name, provider: 0.0   # decode speed of a model on a provider, measured or estimated (set by the engine to its resources' speed); among things that fit equally, the faster is taken
ANY = {"id": "*", "name": "anything that fits", "members": ["*|*"]}   # the pool of everything: a role filled by whatever can do it now, among what the run's owner may use

CAN = ("yes", "wait")   # a machine's plan that needs nothing changed: it starts the work at once, or holds it until its own work in progress ends and then makes room by itself
def pl_wait(pl: dict) -> bool: return pl.get("fits") == "wait"   # among machines that can, one that starts at once goes before one that waits
def _short(pl: dict) -> float: return float(pl.get("need_gb") or 0) - float((pl.get("have") or {}).get("free_if_alone_gb") or 0)   # how far an estimate says a machine is from holding it, everything else stopped

def _try(c: dict, p: dict, asset: str, pl: dict, **more) -> dict:
    """A machine's plan said no (or only if changed), from an estimate: the work is sent anyway - the real load decides, and fails with its own reason if it cannot. The plan's verdict goes with it as a warning, on the run and in the trace."""
    return {**c, "provider": p["id"], "asset": asset, "fits": "try", "will": f"Tried although its plan says it does not fit as set - the load decides. {_verdict(p, pl)}", "need_gb": pl.get("need_gb"), "lane": f"""{p["id"]}/{asset}""", **more}

async def _from_pool(lib, caps: list, c: dict, pool: dict, found: list) -> dict:
    """A pool's member for the role: of those offered that fit as things stand, one already running first, then the fastest as measured (or estimated) in the resources, then the pool's own order; a pool that says "prefer": "listed" keeps its own order alone."""
    opts = sorted(((p, n) for p, names in found for n in names), key=lambda o: access.rank(pool, o[0]["id"], o[1]))[:24]
    plans = await asyncio.gather(*(providers.ask(p, "plan", body={"capability": caps[0], "model": n, "want": c.get("body") or {}}) for p, n in opts), return_exceptions=True) if caps else [{"fits": "yes"}] * len(opts)
    fit = sorted((i for i, pl in enumerate(plans) if isinstance(pl, dict) and pl.get("fits") in CAN), key=lambda i: (pl_wait(plans[i]), pool.get("prefer", "running") == "running" and not plans[i].get("running"), pool.get("prefer") != "listed" and -SPEED(opts[i][1], opts[i][0]["id"]), i))
    if not fit:
        near = sorted((i for i, pl in enumerate(plans) if isinstance(pl, dict)), key=lambda i: (_short(plans[i]), i))   # nothing fits by its plan: the one nearest to fitting is tried
        if not near: raise ValueError(f"""nothing in the pool {pool.get("name") or pool["id"]} answered: """ + "; ".join(f"""{n} on {p.get("name") or p["id"]}: {pl}""" for (p, n), pl in zip(opts, plans)))
        (p, n), pl = opts[near[0]], plans[near[0]]
        return _try(c, p, n, pl, running=False, speed=SPEED(n, p["id"]), chosen_from=[f"""{q.get("name") or q["id"]}: {m}""" for q, m in opts], fit_count=0)
    (p, n), pl = opts[fit[0]], plans[fit[0]]
    return {**c, "provider": p["id"], "asset": n, "fits": pl["fits"], "will": pl.get("will", ""), "need_gb": pl.get("need_gb"), "lane": f"""{p["id"]}/{n}""", "running": bool(pl.get("running")), "speed": SPEED(n, p["id"]), "chosen_from": [f"""{q.get("name") or q["id"]}: {m}""" for q, m in opts], "fit_count": len(fit)}

def _not_here(caps: list, per: list, names: list, kept: list, c: dict, pool, owner: str) -> str:
    """Why one machine that answered does not count for a candidate, in words."""
    able = set.intersection(*per) if per else set()
    if not able: return "offers nothing for " + " and ".join(caps) + (f""" ({", ".join(f"{k}: {len(x)}" for k, x in zip(caps, per))}; one model has to do all of them)""" if len(caps) > 1 else "")
    if c.get("asset"): return f"""{c["asset"]} is not among the {len(names)} it offers for this"""
    if kept and not names and pool is ANY: return f"""its {len(kept)} are kept by a pool's users from {owner or "work without an owner"}"""
    return f"""none of its {len(able)} is in the pool {pool.get("name") or pool["id"]}"""

def _own(lib, assets: list) -> list:
    """What a machine offers as its own: a model it only passes on from another machine of this portal (its "remote" program, named <that machine>/<model>) is that machine's own and offered there, so it is not counted again here - a route would add a hop through this machine and hide which machine does the work (as in Corvid's choices)."""
    routed = {re.sub(r"[^A-Za-z0-9_-]", "_", q["id"])[:40] for q in lib.list("provider")}
    return [a for a in assets if not (a.get("adapter") == "remote" and str(a.get("name", "")).split("/", 1)[0] in routed)]

async def _fit(lib, caps: list, c: dict, owner: str = "") -> dict:
    """One candidate completed (provider decided, the provider's plan, its lane), or ValueError with why not. A candidate names an asset, or a pool whose members it may be any of. Assets a pool keeps from the run's owner are passed over as if not offered, and said when one was asked for by name."""
    found, plans, pool, why = [], [], ANY if c.get("pool") == "*" else lib.get("pool", c["pool"]) if c.get("pool") else None, []   # found: (provider, asset names it offers for every capability the role needs); why: what each machine that did not count said
    for p in ([lib.get("provider", c["provider"])] if c.get("provider") else lib.list("provider")):
        pn = p.get("name") or p["id"]
        try: per = [{a["name"] for a in _own(lib, await providers.assets(p, cap))} for cap in caps]
        except providers.ProviderError as e:
            if c.get("provider"): raise ValueError(str(e))
            why.append(f"{pn}: not reached ({e})")
            continue
        names = sorted(set.intersection(*per)) if per else []
        if c.get("asset") in names and not access.allowed(lib, owner, p["id"], c["asset"]): raise ValueError(access.why_not(lib, owner, p["id"], c["asset"]))
        kept = [n for n in names if not access.allowed(lib, owner, p["id"], n)]
        names = [n for n in names if n not in kept and (not pool or access.holds(pool, p["id"], n))]
        if (c.get("asset") in names) if c.get("asset") else names: found.append((p, names))
        else: why.append(f"{pn}: {_not_here(caps, per, names, kept, c, pool, owner)}")
    if not found: raise ValueError(f"""nothing offers {c.get("asset") or ("a member of the pool " + (pool.get("name") or pool["id"]) if pool is not ANY and pool else "a model")} for {", ".join(caps)}: """ + ("; ".join(why) or "no machines are set up (Settings > Machines)") + (" - where every machine offers nothing, either no machine has the program for it installed and active, or the program finds no model file it can use (Settings > Machines > What each machine runs: the program and what it says it looks for)" if why and all("offers nothing" in w for w in why) else ""))
    if pool and not c.get("asset"): return await _from_pool(lib, caps, c, pool, found)
    if not c.get("asset") and (len(found) > 1 or len(found[0][1]) > 1): return await _from_pool(lib, caps, c, ANY, found)   # nothing chosen: as "anything that fits" - every offer is weighed, none has to be set up first
    asset = c.get("asset") or found[0][1][0]
    for p, _ in found:
        pl = await providers.ask(p, "plan", body={"capability": caps[0], "model": asset, "want": c.get("body") or {}}) if caps else {"fits": "yes"}   # want: the binding's own request values (its context size), so the plan is for what will be asked
        plans.append((p, pl))
        if pl["fits"] == "yes": return {**c, "provider": p["id"], "asset": asset, "fits": "yes", "will": pl.get("will", ""), "need_gb": pl.get("need_gb"), "lane": f"""{p["id"]}/{asset}"""}
    if (later := next(((p, pl) for p, pl in plans if pl["fits"] == "wait"), None)): return {**c, "provider": later[0]["id"], "asset": asset, "fits": "wait", "will": later[1].get("will", ""), "lane": f"""{later[0]["id"]}/{asset}"""}   # none can start it at once; this one gets there by itself when its work in progress ends
    p, pl = min(plans, key=lambda x: _short(x[1]))   # none fits by its plan: the machine nearest to fitting is tried
    return _try(c, p, asset, pl)

def _verdict(p: dict, pl: dict) -> str:
    """One machine's answer in full: what it says it would need, what it has, and the ways it offers (each with the setting it changes)."""
    h, ways = pl.get("have") or {}, [w for w in pl.get("ways", []) if w.get("fits")]
    room = f""" It would need about {pl["need_gb"]} GB; free now {h.get("free_gb")} GB, {h.get("free_if_alone_gb")} GB if everything else stopped (of {h.get("ram_total_gb")} GB, {h.get("reserve_gb")} GB kept for the system).""" if pl.get("need_gb") is not None else ""
    plan = pl.get("needs") or {}
    how = (f""" Its parts ({plan.get("source", "estimated")}): {", ".join(f"{k} {v} GB" for k, v in plan["parts"].items())}.""" if plan.get("parts") else f""" ({plan.get("source")})""" if plan.get("source") else "") + "".join(f" {n}" for n in plan.get("notes") or [])   # the node's own breakdown (weights, KV for the context it planned, buffers), so a figure that looks wrong can be traced
    how += "".join(f" {x}" for x in [plan.get("loads_as") or "", plan.get("checked") or "", *(f"Could load: {c['label']}." for c in plan.get("choices") or [])] if x)   # what the program's own planner weighed (context and KV cache type for llama), and whether its estimate was checked against a real load
    said = "; ".join(w["label"] + (" (setting " + ", ".join(f"{k} = {v}" for k, v in w["set"].items()) + ")" if w.get("set") else "") for w in ways) or "none"   # each way with the setting it changes: Settings > Machines > Its settings
    return f"""{p.get("name") or p["id"]}: {pl.get("will", "")}{room}{how} Ways: {said}"""

async def _fit_all(lib, caps: list, c: dict, owner: str) -> dict:
    """A candidate with those that go with it ("also": further candidates for the same role, where a role takes several assets at once - knowledge groups asked together). Every one has to fit."""
    return {**await _fit(lib, caps, {k: v for k, v in c.items() if k != "also"}, owner), **({"also": [await _fit(lib, caps, a, owner) for a in c["also"]]} if c.get("also") else {})}

async def place(lib, role: str, need: dict, cands: list, pin: dict = None, case: dict = None, owner: str = "") -> dict:
    """Who fills the role now: {"provider", "asset", "lane", "fits", "will", "pinned", "passed": [{"asset", "why"}], "also": [the same for each further asset], ...the candidate's own fields}. owner: whose work it is - what a pool keeps from that person is not used. ValueError says what stands in the way."""
    caps = need.get("needs") or []
    if pin:
        try: return {**await _fit_all(lib, caps, pin, owner), "pinned": True, "passed": []}
        except ValueError as e: raise ValueError(f"role {role!r} is pinned to {pin.get('asset')}: {e}")
    passed, tried = [], None
    for c in cands or [{"pool": "*"}]:   # nothing said for the role: placement over everything that can do it (D-01); a profile's candidates only narrow it
        if not holds(c.get("when", ""), case or {}):
            passed.append({"asset": c.get("asset", ""), "why": f"""not its case ({c["when"]})"""})
            continue
        try: got = await _fit_all(lib, caps, c, owner)
        except ValueError as e:
            passed.append({"asset": c.get("asset") or ("" if c.get("pool") == "*" else f"""pool {c.get("pool", "")}"""), "why": str(e)})   # placement over everything needs no name of its own in the reason
            continue
        if got["fits"] != "try" and all(a["fits"] != "try" for a in got.get("also", [])): return {**got, "pinned": False, "passed": passed}
        tried = tried or got   # a later candidate that fits by its plan is taken first; this one is sent only when none does
    if tried: return {**tried, "pinned": False, "passed": passed}
    why = "; ".join((x["asset"] + ": " if x["asset"] else "") + x["why"] for x in passed)
    raise ValueError(f"""role `{role}` ({", ".join(f"`{c}`" for c in caps)}) is not filled: {why}""")
