"""reach.py - what an AI account may reach, top down or bottom up per category, and the agent step's config filled from it; an AI member's profile narrows it as a mask.
An AI account's reach is one record (<data>/reach/<account>.json). Each category is "open" (everything less "except") or "closed" (nothing except "only").
Spawning sub-agents and background runs (delegate / background) is governed by resource priority ceiling (priority_max: -1 background, 0 normal, 1 interactive) rather than arbitrary count caps: most=0 (default) means uncapped, and spawned runs never exceed this account's own authority."""
import json, os
from . import agent_loop as AL

PRIMARY = os.getenv("AI_USER", "aviary")
PARTS = {
    "portal": ("As a portal user", "What the portal gives this account like any user, person or AI: the portal's shared stores and pipelines it may call. Narrowed here, never widened."),
    "own": ("Of its own", "Its own folder, written without asking."),
    "shared": ("What you share with it", "From your own files and projects, shared for collaboration: it reads them, and every change waits for review (a proposal) unless a project's mask lets it write directly."),
    "operations": ("Spawning sub-agents & background runs (within its own authority)", "Permission to spawn sub-agents or background tool runs under this account's own authority ceiling. Cutting access to a file or project cuts it for spawned runs immediately. Governed by priority ceiling (priority_max: -1 background, 0 normal, 1 interactive) rather than hard count caps (most=0 means uncapped)."),
}
CATEGORIES = {
    "common": {"default": "open", "label": "The portal's shared files", "about": "Library spaces in the portal's own stores (data/_common, made media ...): read, and changed by proposal.", "cfg": "files", "part": "portal"},
    "tools": {"default": "open", "label": "Tools (pipelines)", "about": "Library pipelines it may call as tools, by group or one by one. Turn pipelines are not tools.", "cfg": "tools", "part": "portal"},
    "own_space": {"default": "open", "label": "Its own space", "about": "Its own folder in the users' store (data/_users/<account>) for notes, drafts and plans, written without asking. Sub-agents write under _sub/.", "cfg": "space", "part": "own"},
    "shared": {"default": "closed", "label": "Your files", "about": "Library spaces from your own files (My files, code spaces): read directly, changed only by proposal.", "cfg": "files", "part": "shared"},
    "projects": {"default": "closed", "label": "Projects", "about": "Muninn projects, worked through their per-user masks: open = every project whose mask lets this account in; closed = only listed slugs.", "cfg": "projects", "part": "shared"},
    "delegate": {"default": "closed", "label": "Sub-agents", "about": "Spawning a sub-agent (sync or background) strictly within a subset of this account's own reach. most=0 is uncapped; priority_max (-1 background, 0 normal, 1 interactive) caps its resource priority.", "cfg": "delegate", "part": "operations"},
    "background": {"default": "closed", "label": "Background tool runs", "about": "Starting granted tools as background runs under this account's authority. most=0 is uncapped; priority_max caps resource priority.", "cfg": "background", "part": "operations"},
}
LIMITS = {"delegate": {"most": 0, "rounds": 60, "priority_max": -1}, "background": {"most": 0, "priority_max": -1}}   # most=0: uncapped (governed by priority & machine capacity, I-252); priority_max=-1: background class yields to interactive household users

def _limit_narrow(k: str, asked, have) -> int:
    """Narrows a numeric limit key: for `most`, 0 means uncapped (infinity), so a child asking 0 never widens a parent cap > 0; for rounds/priority_max, standard min()."""
    a, h = int(asked if asked not in (None, "") else have), int(have)
    if k == "most":
        if h <= 0: return max(0, a)
        return h if a <= 0 else min(a, h)
    return min(a, h)

def _file(aviary, account: str): return aviary.data / "reach" / f"{account}.json"
def record(aviary, account: str) -> dict: return json.loads(f.read_text()) if (f := _file(aviary, account)).is_file() else {"*": "open"} if account == PRIMARY else {}
def save(aviary, account: str, rec: dict):
    _file(aviary, account).parent.mkdir(exist_ok=True)
    _file(aviary, account).write_text(json.dumps(rec, indent=1, ensure_ascii=False))

def setting(rec: dict, cat: str) -> dict:
    base = {"how": rec.get("*") or CATEGORIES[cat]["default"]}
    own = rec.get(cat) or (rec.get("files") if cat in ("common", "shared") else None)
    if cat == "tools" and own is None: return {**base, "except": sorted(_DEFAULT_OFF_TOOLS)}
    return {**base, **(own or {})}

def masked(aviary, have: dict, mask: dict) -> dict:
    """What a mask leaves of what its account has (effective): a mask can only take away."""
    out = {}
    for cat, spec in CATEGORIES.items():
        k, s = spec["cfg"], {"how": mask.get("*", "closed"), **(mask.get(cat) or {})}
        if k not in have or s["how"] != "open" and not s.get("only"): continue
        if isinstance(have[k], list) and cat in ("common", "shared"): out[k] = [*out.get(k, []), *(x for x in have[k] if x in {i for i, _, _ in items(aviary, cat)} and (x not in (s.get("except") or []) if s["how"] == "open" else x in s["only"]))]
        elif isinstance(have[k], list): out[k] = [x for x in have[k] if x not in (s.get("except") or [])] if s["how"] == "open" else [x for x in have[k] if x in s["only"]]
        elif isinstance(have[k], dict): out[k] = {n: _limit_narrow(n, s.get(n, v), v) for n, v in have[k].items()}
        elif cat == "projects" and s["how"] != "open": out[k] = list(s["only"]) if have[k] is True else [x for x in have[k] if x in s["only"]]
        else: out[k] = have[k]
    return {k: v for k, v in out.items() if v not in ([], None)}

def part_of(space: dict) -> str: return space.get("part") or ("portal" if str(space.get("root", "")).replace("\\", "/").lstrip("./").startswith("data/_") and not str(space.get("root", "")).replace("\\", "/").lstrip("./").startswith("data/_users") else "shared")

_NON_AGENT_TOOLS = frozenset({"hear", "speak", "attend", "executive_tick"})
_DEFAULT_OFF_TOOLS = frozenset({"web_search", "web_read", "web_research", "python_script"})   # off until a person ticks them: they reach outside the portal, or run code with every right it has

def items(aviary, cat: str) -> list:
    """[(id, name, group)] of what a category holds."""
    return aviary.lib.derived("space" if cat in ("common", "shared") else "pipeline", f"reach:{cat}", lambda: _items(aviary, cat))

def _items(aviary, cat: str) -> list:
    lib = aviary.lib
    if cat in ("common", "shared"): return [(s["id"], s.get("name") or s["id"], "") for s in lib.list("space") if s["id"] != "agent_spaces" and part_of(s) == CATEGORIES[cat]["part"]]
    if cat == "tools": return [(p["id"], p.get("name") or p["id"], f"""{"yours" if lib.origin("pipeline", p["id"]) == "mine" else "common"} / {p.get("group") or "other"}""") for p in lib.list("pipeline") if "messages" not in (p.get("params") or {}) and p["id"] not in _NON_AGENT_TOOLS]
    return []

def _picked(s: dict, all_: list) -> list:
    hit = lambda names, x: x[0] in names or f"group:{x[2]}" in names or f"""group:{x[2].split(" / ", 1)[-1]}""" in names
    return [x[0] for x in all_ if not hit(s.get("except") or [], x)] if s["how"] == "open" else [x[0] for x in all_ if hit(s.get("only") or [], x)]

def effective(aviary, account: str) -> dict:
    rec, out = record(aviary, account), {}
    for cat in ("common", "shared", "tools"):
        if got := _picked(setting(rec, cat), items(aviary, cat)): out[CATEGORIES[cat]["cfg"]] = [*out.get(CATEGORIES[cat]["cfg"], []), *got]
    if setting(rec, "own_space")["how"] == "open": out["space"] = account
    if (s := setting(rec, "projects"))["how"] == "open": out["projects"] = True
    elif s.get("only"): out["projects"] = list(s["only"])
    for cat, base in LIMITS.items():
        if (s := setting(rec, cat))["how"] == "open": out[cat] = {k: int(s[k]) if s.get(k) not in (None, "") else v for k, v in base.items()}
    if out.get("projects") and out.get("tools"): out["tools"] = [t for t in out["tools"] if not t.startswith("project_")]
    return out

def grants_as_reach(pr: dict) -> dict:
    from .agents import grants
    g = grants(pr)
    return {**{k: v if isinstance(v, (list, dict, bool)) else [v] for k, v in g.items() if k in ("files", "tools", "projects", "delegate", "background") and v}, **({"space": g["space"]} if g.get("space") else {})}

def summary(aviary, account: str) -> str:
    rec, eff = record(aviary, account), effective(aviary, account)
    def one(cat):
        s, got = setting(rec, cat), eff.get(CATEGORIES[cat]["cfg"])
        n = f"{sum(1 for x in items(aviary, cat) if x[0] in (got or []))} of {len(items(aviary, cat))}" if items(aviary, cat) else "yes" if got else "no"
        return f"""{CATEGORIES[cat]["label"]}: {n} ({s["how"]}{", except " + ", ".join(s["except"]) if s["how"] == "open" and s.get("except") else ""}{", only " + ", ".join(s["only"]) if s["how"] == "closed" and s.get("only") else ""})"""
    return "\n".join(one(c) for c in CATEGORIES)

def _narrow(asked, have):
    if asked in (None, "", [], False): return have
    if isinstance(have, dict) and isinstance(asked, dict): return {k: _limit_narrow(k, asked.get(k, v), v) for k, v in have.items()}
    if have is True: return asked
    if isinstance(have, list):
        asked_l = asked if isinstance(asked, list) else [asked]
        if out := [x for x in asked_l if x not in have]: raise PermissionError(f"""outside this AI's reach: {", ".join(map(str, out))}""")
        return asked_l
    if asked in (True, have): return have
    raise PermissionError(f"outside this AI's reach: {asked}")

def _within(cfg: dict, eff: dict) -> dict:
    out = {k: v for k, v in cfg.items() if k not in [c["cfg"] for c in CATEGORIES.values()]}
    out.update({c["cfg"]: _narrow(cfg.get(c["cfg"]), eff[c["cfg"]]) for c in CATEGORIES.values() if c["cfg"] in eff})
    return out

def prepare(cfg: dict, ctx) -> dict:
    av = ctx.director.aviary
    if cfg.get("reach"):
        acct = str(cfg["reach"])
        return {**_within(cfg, effective(av, acct)), "as": cfg.get("as") or f"ai:{acct}", "author": cfg.get("author") or f"ai:{acct}", **({"space_in": "users"} if effective(av, acct).get("space") else {})}
    pr = cfg.get("_profile") or {}
    if "reach" not in pr: return cfg
    eff = masked(av, effective(av, pr.get("account") or PRIMARY), pr["reach"])
    if "space" in eff: eff["space"] = f"""{eff["space"]}/_sub/{pr["id"]}"""
    return {**_within({k: v for k, v in cfg.items() if k != "space"}, eff), **({"space_in": "users"} if "space" in eff else {})}

AL.PREPARE.append(prepare)
