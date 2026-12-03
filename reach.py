"""reach.py - what an AI account may reach, top down or bottom up per category, and the agent step's config filled from it; an AI member's profile narrows it as a mask.
An AI account's reach is one record (<data>/reach/<account>.json). Each category is set one of two ways, chosen per category and mixable: "open" (everything of it, less what "except" names) or "closed" (nothing of it, but what "only" names). A category the record does not name follows "*" when the record has one (older records), else its own default (CATEGORIES "default"): what any user of the portal has (its shared stores, tools) and its own space open; what the owner shares (his files, his projects) and work it starts closed until given. The portal's own AI account (AI_USER, else aviary) with no record is open everywhere. Either is narrowed or widened from there.
Categories are by what things do, grouped by where the reach comes from (PARTS): as a portal user - common (spaces in the portal's own stores), tools (library pipelines as tools; except / only take pipeline ids or "group:<group>"); of its own - own_space (its own notes, written directly); what the owner shares - shared (spaces from the owner's files), projects (Muninn, through their masks); operations - delegate (sub-agents), background (tasks it starts and does not wait for). common and shared both give its files (read, changed by proposal).
This is the Corvid side of reach (what is opened to AI). It never adds to what the portal's own rights allow where those are enforced (the review store's owners, project masks)."""
import json, os
from . import agent_loop as AL

PRIMARY = os.getenv("AI_USER", "aviary")   # the portal's AI account, as the core makes it at start
PARTS = {   # where each category's reach comes from, in the order a person reads them
    "portal": ("As a portal user", "What the portal gives this account like any of its users, person or AI: the portal's own shared stores and the pipelines it may call. Narrowed here, never widened: the account's own portal rights stay the ceiling."),
    "own": ("Of its own", "Its own folder, written without asking."),
    "shared": ("What you share with it", "From your own files and projects, as you would share them with another person: it reads them, and every change it makes waits for review (a proposal) unless a project's mask lets it write directly."),
    "operations": ("Work it starts (operations)", "Sub-agents and tasks of its own: triggers any user could be given, the same mechanisms a person uses, offered to it through tools. Granted here for now; planned: asked of another AI user given these triggers (aviary), which decides within what you grant it.")}
CATEGORIES = {
    "common": {"default": "open", "label": "The portal's shared files", "about": "Library spaces in the portal's own stores (data/_common, made media ...): what every user of the portal may have. Read, and changed by proposal.", "cfg": "files", "part": "portal"},
    "tools": {"default": "open", "label": "Tools (pipelines)", "about": "Library pipelines it may call as tools, by group or one by one. Turn pipelines (those answering a conversation) are not tools.", "cfg": "tools", "part": "portal"},
    "own_space": {"default": "open", "label": "Its own space", "about": "Its own folder in the users' store (data/_users/<account>) for notes, drafts and plans, written without asking. A sub-agent's is under it (_sub/), kept until someone decides otherwise.", "cfg": "space", "part": "own"},
    "shared": {"default": "closed", "label": "Your files", "about": "Library spaces from your own files (My files, folders of yours made spaces in Designer > Parts): read, and changed only by proposal - each change waits for your review.", "cfg": "files", "part": "shared"},
    "projects": {"default": "closed", "label": "Projects", "about": "Muninn projects, worked through their masks: what a mask lets it write directly, the rest proposed. Open: every project its masks let it into; closed: only the projects named (their slugs).", "cfg": "projects", "part": "shared"},
    "delegate": {"default": "closed", "label": "Sub-agents", "about": "Handing a task to a sub-agent that works as it, with a part of its reach and never more.", "cfg": "delegate", "part": "operations"},
    "background": {"default": "closed", "label": "Tasks it starts", "about": "Starting its tools as tasks of their own that go on while it answers, checking on them and stopping them.", "cfg": "background", "part": "operations"}}
LIMITS = {"delegate": {"most": 3, "rounds": 30}, "background": {"most": 3}}   # how much a category opens with, until the record says otherwise

def _file(aviary, account: str): return aviary.data / "reach" / f"{account}.json"
def record(aviary, account: str) -> dict: return json.loads(f.read_text()) if (f := _file(aviary, account)).is_file() else {"*": "open"} if account == PRIMARY else {}   # an account with no record: each category's own default (CATEGORIES "default")
def save(aviary, account: str, rec: dict):
    _file(aviary, account).parent.mkdir(exist_ok=True)
    _file(aviary, account).write_text(json.dumps(rec, indent=1, ensure_ascii=False))

def setting(rec: dict, cat: str) -> dict: return {"how": rec.get("*") or CATEGORIES[cat]["default"], **(rec.get(cat) or (rec.get("files") if cat in ("common", "shared") else None) or {})}   # a record saved before files were split into the portal's and yours: its "files" holds for both until saved again   # {"how": "open" | "closed", "except": [...], "only": [...], and a category's own numbers}

def masked(aviary, have: dict, mask: dict) -> dict:
    """What a mask (an AI member's "reach", the same shape as an account's record) leaves of what its account has (effective): open - all of it less except; closed - only what it names. A mask can only take away. A category the mask does not name follows its "*", and a mask with no "*" is closed: something new starts able to do nothing."""
    out = {}
    for cat, spec in CATEGORIES.items():
        k, s = spec["cfg"], {"how": mask.get("*", "closed"), **(mask.get(cat) or {})}
        if k not in have or s["how"] != "open" and not s.get("only"): continue
        if isinstance(have[k], list) and cat in ("common", "shared"): out[k] = [*out.get(k, []), *(x for x in have[k] if x in {i for i, _, _ in items(aviary, cat)} and (x not in (s.get("except") or []) if s["how"] == "open" else x in s["only"]))]   # two categories give files: each masks its own part
        elif isinstance(have[k], list): out[k] = [x for x in have[k] if x not in (s.get("except") or [])] if s["how"] == "open" else [x for x in have[k] if x in s["only"]]
        elif isinstance(have[k], dict): out[k] = {n: min(int(s.get(n, v)), int(v)) for n, v in have[k].items()}
        elif cat == "projects" and s["how"] != "open": out[k] = list(s["only"]) if have[k] is True else [x for x in have[k] if x in s["only"]]
        else: out[k] = have[k]
    return {k: v for k, v in out.items() if v not in ([], None)}

def part_of(space: dict) -> str: return space.get("part") or ("portal" if str(space.get("root", "")).replace("\\", "/").lstrip("./").startswith("data/_") and not str(space.get("root", "")).replace("\\", "/").lstrip("./").startswith("data/_users") else "shared")   # a space in the portal's own stores (data/_<store>, not a user's) is the portal's; any other is someone's files; a space's own "part" decides first

def items(aviary, cat: str) -> list:
    """(id, label, group) of everything a category can hold on this portal."""
    lib = aviary.lib
    if cat in ("common", "shared"): return [(s["id"], s.get("name") or s["id"], "") for s in lib.list("space") if s["id"] != "agent_spaces" and part_of(s) == CATEGORIES[cat]["part"]]   # the AI spaces are reached through own_space
    if cat == "tools": return [(p["id"], p.get("name") or p["id"], f"""{"yours" if lib.origin("pipeline", p["id"]) == "mine" else "common"} / {p.get("group") or "other"}""") for p in lib.list("pipeline") if "messages" not in (p.get("params") or {})]   # grouped top-down: yours (made or changed here) or common (shipped), then the pipeline's group
    return []

def _picked(s: dict, all_: list) -> list:
    """The ids a setting lets through: open - all less except; closed - only. An entry "group:<g>" stands for every item of that group."""
    hit = lambda names, x: x[0] in names or f"group:{x[2]}" in names or f"""group:{x[2].split(" / ", 1)[-1]}""" in names   # a group named whole (common / web) or by its own name (web)
    return [x[0] for x in all_ if not hit(s.get("except") or [], x)] if s["how"] == "open" else [x[0] for x in all_ if hit(s.get("only") or [], x)]

def effective(aviary, account: str) -> dict:
    """The account's reach as agent step config: files [spaces], space, tools [pipelines], projects (True or [slugs]), delegate {most, rounds}, background {most}. A category it may not use is left out."""
    rec, out = record(aviary, account), {}
    for cat in ("common", "shared", "tools"):
        if got := _picked(setting(rec, cat), items(aviary, cat)): out[CATEGORIES[cat]["cfg"]] = [*out.get(CATEGORIES[cat]["cfg"], []), *got]   # the portal's and your files are both its files
    if setting(rec, "own_space")["how"] == "open": out["space"] = account
    if (s := setting(rec, "projects"))["how"] == "open": out["projects"] = True   # projects are listed by Muninn, not here: open is every project its masks let this account into
    elif s.get("only"): out["projects"] = list(s["only"])
    for cat, base in LIMITS.items():
        if (s := setting(rec, cat))["how"] == "open": out[cat] = {k: int(s.get(k, v)) for k, v in base.items()}
    return out

def grants_as_reach(pr: dict) -> dict:
    """An AI member's older grant fields (agents.py grants) in the shape effective() answers, to show what a member without a mask may reach."""
    from .agents import grants
    g = grants(pr)
    return {**{k: v if isinstance(v, (list, dict, bool)) else [v] for k, v in g.items() if k in ("files", "tools", "projects", "delegate", "background") and v}, **({"space": g["space"]} if g.get("space") else {})}

def summary(aviary, account: str) -> str:
    """One line per category: what it may reach, for a person to read."""
    rec, eff = record(aviary, account), effective(aviary, account)
    def one(cat):
        s, got = setting(rec, cat), eff.get(CATEGORIES[cat]["cfg"])
        n = f"{sum(1 for x in items(aviary, cat) if x[0] in (got or []))} of {len(items(aviary, cat))}" if items(aviary, cat) else "yes" if got else "no"   # of this category's own items (two categories give files)
        return f"""{CATEGORIES[cat]["label"]}: {n} ({s["how"]}{", except " + ", ".join(s["except"]) if s["how"] == "open" and s.get("except") else ""}{", only " + ", ".join(s["only"]) if s["how"] == "closed" and s.get("only") else ""})"""
    return "\n".join(one(c) for c in CATEGORIES)

def _narrow(asked, have):
    """What a run asks of one category, inside what the reach has: nothing asked - all of it; a list - the part of it the reach has (a name outside it is refused); a limit - the smaller numbers."""
    if asked in (None, "", [], False): return have
    if isinstance(have, dict) and isinstance(asked, dict): return {k: min(int(asked.get(k, v)), int(v)) for k, v in have.items()}
    if have is True: return asked
    if isinstance(have, list):
        asked_l = asked if isinstance(asked, list) else [asked]
        if out := [x for x in asked_l if x not in have]: raise PermissionError(f"outside this AI's reach: {', '.join(map(str, out))}")
        return asked_l
    if asked in (True, have): return have
    raise PermissionError(f"outside this AI's reach: {asked}")

def _within(cfg: dict, eff: dict) -> dict:
    """cfg with each category narrowed to eff: what it asks nothing of is all of eff's, what it asks is checked against it, what eff lacks is closed."""
    out = {k: v for k, v in cfg.items() if k not in [c["cfg"] for c in CATEGORIES.values()]}
    out.update({c["cfg"]: _narrow(cfg.get(c["cfg"]), eff[c["cfg"]]) for c in CATEGORIES.values() if c["cfg"] in eff})
    return out

def prepare(cfg: dict, ctx) -> dict:
    """An agent step that names "reach" (an AI account) works with that account's reach, acting as ai:<account>, its own space in the users' store. A step whose AI member (profile, applied before this) has a "reach" mask works with that mask over its account's reach ("account", default the portal's AI account): its older grant fields are then checked inside it. A member without a mask keeps its grant fields as they are."""
    av = ctx.director.aviary
    if cfg.get("reach"):
        acct = str(cfg["reach"])
        return {**_within(cfg, effective(av, acct)), "as": cfg.get("as") or f"ai:{acct}", "author": cfg.get("author") or f"ai:{acct}", **({"space_in": "users"} if effective(av, acct).get("space") else {})}
    pr = cfg.get("_profile") or {}
    if "reach" not in pr: return cfg
    eff = masked(av, effective(av, pr.get("account") or PRIMARY), pr["reach"])
    if "space" in eff: eff["space"] = f"""{eff["space"]}/_sub/{pr["id"]}"""   # a member's own space is its own, under its account's
    return {**_within({k: v for k, v in cfg.items() if k != "space"}, eff), **({"space_in": "users"} if "space" in eff else {})}

AL.PREPARE.append(prepare)
