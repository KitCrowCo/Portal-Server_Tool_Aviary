"""roles.py - a plan names roles, never machines or models. A role is what a plan needs: {"needs": [capabilities], "about", "facts": {...}}.
Candidates come from profiles (library kind "bindings") or a pin ({role: candidate}).
Portal Server calculates fit natively via fit.py (1 GET /node snapshot + Aviary.resources facts) and attaches its execution override (`portal_plan: True`, `num_ctx`, `parallel`, `ngl`, `kv_cache_type`, `strategy`) into the binding's body so Magpie enacts Portal's decision."""
import re, asyncio
from . import providers, access, fit
from .expressions import value_of

_SAFE = {"len": len, "str": str, "int": int, "float": float, "bool": bool, "min": min, "max": max, "sum": sum, "any": any, "all": all, "isinstance": isinstance}

def chain(lib, ids: list) -> list:
    out = []
    for i in ids:
        prof = lib.get("bindings", i)
        out += [*chain(lib, [prof["inherits"]] if prof.get("inherits") else []), prof]
    return out

def candidates(lib, role: str, profiles: list) -> list:
    said = [p["roles"][role] for p in chain(lib, profiles) if p.get("roles", {}).get(role)]
    return [c for c in (said[-1] if isinstance(said[-1], list) else [said[-1]]) if c.get("asset") or c.get("provider") or c.get("pool")] if said else []

def facts(need: dict, start: dict, case: dict = None) -> dict:
    return {**{k: value_of(x if isinstance(x, str) else x["is"], start, _SAFE) for k, x in (need.get("facts") or {}).items()}, **(case or {})}

def holds(when: str, case: dict) -> bool:
    try: return bool(value_of(when, case, _SAFE)) if when else True
    except NameError: return False

SPEED = lambda name, provider: 0.0
RESOURCES = None   # set by Aviary to its Resources instance so fit.py reads stored model facts
ANY = {"id": "*", "name": "anything that fits", "members": ["*|*"]}
CAN = ("yes", "wait")

def pl_wait(pl: dict) -> bool: return pl.get("fits") == "wait"
def _short(pl: dict) -> float: return float(pl.get("need_gb") or 0) - float((pl.get("have") or {}).get("free_if_alone_gb") or 0)

def _with_override(c: dict, pl: dict) -> dict:
    """Merges Portal's computed execution override into the binding's body.options (explicit request/binding options still win)."""
    ov = pl.get("override") if isinstance(pl, dict) else None
    if not ov: return c
    body = dict(c.get("body") or {})
    opts = {**ov, **(body.get("options") or {})}
    return {**c, "body": {**body, "options": opts}}

def _asset_meta(asset_map: dict, pid: str, asset: str) -> dict:
    a = (asset_map or {}).get((pid, asset)) or {}
    return {**({"adapter": a["adapter"]} if a.get("adapter") else {}), **({"asset_facts": a["facts"]} if isinstance(a.get("facts"), dict) else {})}

def _try(c: dict, p: dict, asset: str, pl: dict, **more) -> dict:
    c = _with_override(c, pl)
    return {**c, "provider": p["id"], "asset": asset, "fits": "try", "will": f"Tried although its plan says it does not fit as set - the load decides. {_verdict(p, pl)}", "need_gb": pl.get("need_gb"), "lane": f"""{p["id"]}/{asset}""", **more}

async def _from_pool(lib, caps: list, c: dict, pool: dict, found: list, asset_map: dict = None) -> dict:
    asset_map = asset_map or {}
    opts = sorted(((p, n) for p, names in found for n in names), key=lambda o: access.rank(pool, o[0]["id"], o[1]))[:24]
    plans = await asyncio.gather(*(fit.plan_for(p, caps[0], n, c.get("body") or {}, resources=RESOURCES, asset=asset_map.get((p["id"], n))) for p, n in opts), return_exceptions=True) if caps else [{"fits": "yes"}] * len(opts)
    fit_i = sorted((i for i, pl in enumerate(plans) if isinstance(pl, dict) and pl.get("fits") in CAN), key=lambda i: (pl_wait(plans[i]), pool.get("prefer", "running") == "running" and not plans[i].get("running"), pool.get("prefer") != "listed" and -SPEED(opts[i][1], opts[i][0]["id"]), i))
    if not fit_i:
        near = sorted((i for i, pl in enumerate(plans) if isinstance(pl, dict)), key=lambda i: (_short(plans[i]), i))
        if not near: raise ValueError(f"""nothing in the pool {pool.get("name") or pool["id"]} answered: """ + "; ".join(f"""{n} on {p.get("name") or p["id"]}: {pl}""" for (p, n), pl in zip(opts, plans)))
        (p, n), pl = opts[near[0]], plans[near[0]]
        return _try(c, p, n, pl, **_asset_meta(asset_map, p["id"], n), running=False, speed=SPEED(n, p["id"]), chosen_from=[f"""{q.get("name") or q["id"]}: {m}""" for q, m in opts], fit_count=0)
    (p, n), pl = opts[fit_i[0]], plans[fit_i[0]]
    c = _with_override(c, pl)
    return {**c, "provider": p["id"], "asset": n, **_asset_meta(asset_map, p["id"], n), "fits": pl["fits"], "will": pl.get("will", ""), "need_gb": pl.get("need_gb"), "lane": f"""{p["id"]}/{n}""", "running": bool(pl.get("running")), "speed": SPEED(n, p["id"]), "chosen_from": [f"""{q.get("name") or q["id"]}: {m}""" for q, m in opts], "fit_count": len(fit_i)}

def _not_here(caps: list, per: list, names: list, kept: list, c: dict, pool, owner: str) -> str:
    able = set.intersection(*per) if per else set()
    if not able: return "offers nothing for " + " and ".join(caps) + (f""" ({", ".join(f"{k}: {len(x)}" for k, x in zip(caps, per))}; one model has to do all of them)""" if len(caps) > 1 else "")
    if c.get("asset"): return f"""{c["asset"]} is not among the {len(names)} it offers for this"""
    if kept and not names and pool is ANY: return f"""its {len(kept)} are kept by a pool's users from {owner or "work without an owner"}"""
    return f"""none of its {len(able)} is in the pool {pool.get("name") or pool["id"]}"""

def _own(lib, assets: list) -> list:
    """What a machine offers as its own: excludes remote routes to other portal machines AND excludes pool~* proxies (Aviary resolves pools directly to real member nodes)."""
    routed = {re.sub(r"[^A-Za-z0-9_-]", "_", q["id"])[:40] for q in lib.list("provider")}
    return [a for a in assets if a.get("format") != "pool" and not str(a.get("name", "")).startswith("pool~") and not (a.get("adapter") == "remote" and str(a.get("name", "")).split("/", 1)[0] in routed)]

async def _fit(lib, caps: list, c: dict, owner: str = "") -> dict:
    if isinstance(c.get("asset"), str) and c["asset"].startswith("pool~") and not c.get("pool"):
        c = {k: v for k, v in c.items() if k not in ("asset", "provider")} | {"pool": c["asset"][5:]}
    found, plans, pool, why, asset_map = [], [], ANY if c.get("pool") == "*" else lib.get("pool", c["pool"]) if c.get("pool") else None, [], {}
    for p in ([lib.get("provider", c["provider"])] if c.get("provider") else lib.list("provider")):
        pn = p.get("name") or p["id"]
        try:
            per = []
            for cap in caps:
                own_list = _own(lib, await providers.assets(p, cap))
                for a in own_list: asset_map[(p["id"], a["name"])] = a
                per.append({a["name"] for a in own_list})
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
    if pool and not c.get("asset"): return await _from_pool(lib, caps, c, pool, found, asset_map)
    if not c.get("asset") and (len(found) > 1 or len(found[0][1]) > 1): return await _from_pool(lib, caps, c, ANY, found, asset_map)
    asset = c.get("asset") or found[0][1][0]
    for p, _ in found:
        pl = await fit.plan_for(p, caps[0], asset, c.get("body") or {}, resources=RESOURCES, asset=asset_map.get((p["id"], asset))) if caps else {"fits": "yes"}
        plans.append((p, pl))
        if pl["fits"] == "yes":
            c_ov = _with_override(c, pl)
            return {**c_ov, "provider": p["id"], "asset": asset, **_asset_meta(asset_map, p["id"], asset), "fits": "yes", "will": pl.get("will", ""), "need_gb": pl.get("need_gb"), "lane": f"""{p["id"]}/{asset}"""}
    if (later := next(((p, pl) for p, pl in plans if pl["fits"] == "wait"), None)):
        c_ov = _with_override(c, later[1])
        return {**c_ov, "provider": later[0]["id"], "asset": asset, **_asset_meta(asset_map, later[0]["id"], asset), "fits": "wait", "will": later[1].get("will", ""), "lane": f"""{later[0]["id"]}/{asset}"""}
    p, pl = min(plans, key=lambda x: _short(x[1]))
    return _try(c, p, asset, pl, **_asset_meta(asset_map, p["id"], asset))

def _verdict(p: dict, pl: dict) -> str:
    h, ways = pl.get("have") or {}, [w for w in pl.get("ways", []) if w.get("fits")]
    room = f""" It would need about {pl["need_gb"]} GB; free now {h.get("free_gb")} GB, {h.get("free_if_alone_gb")} GB if everything else stopped (of {h.get("ram_total_gb")} GB, {h.get("reserve_gb")} GB kept for the system).""" if pl.get("need_gb") is not None else ""
    plan = pl.get("needs") or {}
    how = (f""" Its parts ({plan.get("source", "estimated")}): {", ".join(f"{k} {v} GB" for k, v in plan["parts"].items())}.""" if plan.get("parts") else f""" ({plan.get("source")})""" if plan.get("source") else "") + "".join(f" {n}" for n in plan.get("notes") or [])
    how += "".join(f" {x}" for x in [plan.get("loads_as") or "", plan.get("checked") or "", *(f"Could load: {c['label']}." for c in plan.get("choices") or [])] if x)
    said = "; ".join(w["label"] + (" (setting " + ", ".join(f"{k} = {v}" for k, v in w["set"].items()) + ")" if w.get("set") else "") for w in ways) or "none"
    return f"""{p.get("name") or p["id"]}: {pl.get("will", "")}{room}{how} Ways: {said}"""

async def _fit_all(lib, caps: list, c: dict, owner: str) -> dict:
    return {**await _fit(lib, caps, {k: v for k, v in c.items() if k != "also"}, owner), **({"also": [await _fit(lib, caps, a, owner) for a in c["also"]]} if c.get("also") else {})}

async def place(lib, role: str, need: dict, cands: list, pin: dict = None, case: dict = None, owner: str = "") -> dict:
    caps = need.get("needs") or []
    if pin:
        try: return {**await _fit_all(lib, caps, pin, owner), "pinned": True, "passed": []}
        except ValueError as e: raise ValueError(f"""role {role!r} is pinned to {pin.get("asset") or ("pool " + str(pin.get("pool") or ""))}: {e}""")
    passed, tried = [], None
    for c in cands or [{"pool": "*"}]:
        if not holds(c.get("when", ""), case or {}):
            passed.append({"asset": c.get("asset", ""), "why": f"""not its case ({c["when"]})"""})
            continue
        try: got = await _fit_all(lib, caps, c, owner)
        except ValueError as e:
            passed.append({"asset": c.get("asset") or ("" if c.get("pool") == "*" else f"""pool {c.get("pool", "")}"""), "why": str(e)})
            continue
        if got["fits"] != "try" and all(a["fits"] != "try" for a in got.get("also", [])): return {**got, "pinned": False, "passed": passed}
        tried = tried or got
    if tried: return {**tried, "pinned": False, "passed": passed}
    why = "; ".join((x["asset"] + ": " if x["asset"] else "") + x["why"] for x in passed)
    raise ValueError(f"""role `{role}` ({", ".join(f"`{c}`" for c in caps)}) is not filled: {why}""")
