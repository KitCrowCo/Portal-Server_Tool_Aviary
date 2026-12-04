"""plan.py - a plan is general sDAG data: what is to be done and what each step needs and gives. Nothing here runs anything, reads a file, knows a machine, or assumes AI.
How a plan gets carried out (waves, linked-list fast paths for straight segments, graph execution for branches, lanes, priorities) is the director's business (director.py).

A plan: {"id", "name", "objective", "params": {name: {...}}, "keep": bool, "on_restart": "ask" | "go" | "continue", "tunable": {key: {"writers"?, "range"?, "choices"?, "read_at"?}}, "steps": [step]}
A step: {"id", "type", "config", "needs": [keys], "gives": [keys], "keep": bool, "once": bool}
  needs / gives  keys of the run's shared data. They are the only wiring: a step can run when every key it needs is there.
  type "sub"     nested sDAG sub-pipeline expanded inline during expand(): {"id", "type": "sub", "pipeline": id | "plan": dict, "in": {inner_key: outer_key}, "out": {outer_key: inner_key}, "roles": {inner_role: outer_role}}.
                 Swapping a sub-pipeline (via overrides={step_id: replacement_plan}) preserves top-level ingoing/outgoing keys while automatically solving internal keys and roles.
  keep / once    per-step durability and idempotency guards.
  each           {"var": [values] or "{list_name}"} + optional "in_turn": true.
  from / as      {step_type_name: run_data_key} for renaming without changing step types.
"""
import re, copy, itertools

def mark(step: dict) -> str: return f"""@{step["id"]}"""
def needs(step: dict) -> set: return set(step.get("needs", []))
def gives(step: dict) -> set: return set(step.get("gives", []))

def roles_of(plan: dict, step: dict) -> set:
    """The plan's roles a step works through: config's role/from/to plus any nested dict's role (speakers, judge)."""
    c, mine = step.get("config") or {}, plan.get("roles") or {}
    inner = [x.get("role") for v in c.values() for x in (v if isinstance(v, list) else [v]) if isinstance(x, dict)]
    return {r for r in [*(c.get(k) for k in ("role", "from", "to")), *inner] if isinstance(r, str) and r in mine}

def keeps(plan: dict, step: dict) -> bool: return bool(step.get("keep", plan.get("keep", False)))
def given(plan: dict) -> set: return {*(plan.get("params") or {}), *(plan.get("data") or {})}

def render(node, env: dict):
    """{name} filled from env through dicts and lists. Exact single {name} keeps its Python type; unknown names stay as written."""
    if isinstance(node, dict): return {k: render(v, env) for k, v in node.items()}
    if isinstance(node, list): return [render(v, env) for v in node]
    if not isinstance(node, str): return node
    if (m := re.fullmatch(r"\{([\w.@~]+)\}", node)) and m.group(1) in env: return env[m.group(1)]
    return re.sub(r"\{([\w.@~]+)\}", lambda m: str(env[m.group(1)]) if m.group(1) in env else m.group(0), node)

def start_keys(plan: dict, inputs: dict = None) -> dict:
    """What a run starts with: plan data, each parameter's default, then caller inputs."""
    return {**(plan.get("data") or {}), **{k: v["default"] for k, v in (plan.get("params") or {}).items() if "default" in v}, **(inputs or {})}

def _remap_str(s: str, kmap: dict) -> str:
    return re.sub(r"\{([\w.@~]+)\}", lambda m: "{" + kmap[m.group(1)] + "}" if m.group(1) in kmap else m.group(0), s)

def _remap_node(node, kmap: dict):
    if isinstance(node, dict): return {k: _remap_node(v, kmap) for k, v in node.items()}
    if isinstance(node, list): return [_remap_node(v, kmap) for v in node]
    return _remap_str(node, kmap) if isinstance(node, str) else node

def _remap_roles(cfg: dict, rmap: dict) -> dict:
    """Rewrites role references in a sub-pipeline step's config according to rmap {inner_role: outer_role}."""
    out = dict(cfg)
    for k in ("role", "from", "to"):
        if isinstance(out.get(k), str) and out[k] in rmap: out[k] = rmap[out[k]]
    for k, v in list(out.items()):
        if isinstance(v, dict) and isinstance(v.get("role"), str) and v["role"] in rmap: out[k] = {**v, "role": rmap[v["role"]]}
        elif isinstance(v, list): out[k] = [{**x, "role": rmap[x["role"]]} if isinstance(x, dict) and isinstance(x.get("role"), str) and x["role"] in rmap else x for x in v]
    return out

def _remap_step_cfg(step_type: str, cfg: dict, kmap: dict) -> dict:
    """Updates key-name references inside step configs (expr, routes, when, of, from/give maps) when a sub-pipeline is expanded inline."""
    out = _remap_node(cfg, kmap)
    if step_type == "expr":
        if "expr" in out and isinstance(out["expr"], str):
            # Expression runs against step inputs (mapped via `from`), so keep local variable names intact via `from`!
            pass
        if "routes" in out and isinstance(out["routes"], dict):
            out["routes"] = {val: kmap.get(dst, dst) for val, dst in out["routes"].items()}
        if "else" in out and isinstance(out["else"], str):
            out["else"] = kmap.get(out["else"], out["else"])
    if isinstance(out.get("when"), str) and out["when"] in kmap:
        out["when"] = out["when"]  # step reads inputs by local name via `from`
    return out

def _inline_sub(s: dict, outer_roles: dict, outer_data: dict, resolve=None, overrides: dict = None, stack: tuple = ()) -> tuple:
    """Expands one `type: "sub"` step into concrete steps, merged roles, and merged defaults.
    Preserves top-level ingoing (`in`) and outgoing (`out`) keys while isolating internal keys under `<sid>~<key>` so swapping sub-pipelines never collides."""
    sid, cfg = s["id"], s.get("config") or {}
    sub_id = (overrides or {}).get(sid) or s.get("pipeline") or cfg.get("pipeline")
    if isinstance(sub_id, dict): sub_plan = copy.deepcopy(sub_id); sub_name = sub_plan.get("id") or sid
    elif sub_id:
        if not resolve: raise ValueError(f"""step {sid!r} references sub-pipeline {sub_id!r}, but no resolver was provided""")
        if sub_id in stack: raise ValueError(f"""sub-pipeline cycle: {" -> ".join((*stack, sub_id))}""")
        sub_plan = copy.deepcopy(resolve(sub_id)); sub_name = sub_id
    else:
        sub_plan = copy.deepcopy(s.get("plan") or cfg.get("plan") or {}); sub_name = sid
    if not sub_plan.get("steps"): raise ValueError(f"step {sid!r}: sub-pipeline {sub_name!r} has no steps")

    in_map = dict(s.get("in") or cfg.get("in") or {})        # {inner_key: outer_key}
    out_map = dict(s.get("out") or cfg.get("out") or {})     # {outer_key: inner_key}
    role_map = dict(s.get("roles") or cfg.get("roles") or {})  # {inner_role: outer_role}
    # Default identity wiring for any param/give not explicitly mapped
    for k in (sub_plan.get("params") or {}):
        if k not in in_map and k in (s.get("needs") or []): in_map[k] = k
    inv_out = {inner: outer for outer, inner in out_map.items()}
    for k in (s.get("gives") or []):
        if k not in out_map: out_map[k] = k; inv_out[k] = k

    # Merge sub-pipeline roles into outer plan roles (namespaced if not mapped to an outer role)
    merged_roles = dict(outer_roles)
    for rname, rspec in (sub_plan.get("roles") or {}).items():
        if rname in role_map: continue
        if rname in merged_roles: role_map[rname] = rname
        else:
            ns_role = f"{sid}__{rname}"
            role_map[rname] = ns_role
            merged_roles[ns_role] = rspec

    # Merge sub-pipeline data & param defaults (for params not supplied via `in`)
    merged_data = dict(outer_data)
    sub_defaults = start_keys(sub_plan)
    kmap = {}
    for inner_k, outer_k in in_map.items(): kmap[inner_k] = outer_k
    for outer_k, inner_k in out_map.items(): kmap[inner_k] = outer_k
    for inner_k, val in sub_defaults.items():
        if inner_k not in kmap:
            ns_k = f"{sid}~{inner_k}"
            kmap[inner_k] = ns_k
            merged_data[ns_k] = val
    for st in sub_plan["steps"]:
        for k in st.get("gives", []):
            if k not in kmap: kmap[k] = f"{sid}~{k}"

    # Any extra outer gate keys on the sub step itself (e.g. a branch route token) wait on the sub's entry steps
    mapped_outer_ins = set(in_map.values())
    gate_needs = [k for k in (s.get("needs") or []) if k not in mapped_outer_ins]

    expanded_steps = []
    for st in sub_plan["steps"]:
        if st.get("type") == "sub":
            sub_in = {ik: kmap.get(ok, ok) for ik, ok in (st.get("in") or (st.get("config") or {}).get("in") or {}).items()}
            sub_out = {kmap.get(ok, ok): ik for ok, ik in (st.get("out") or (st.get("config") or {}).get("out") or {}).items()}
            sub_roles = {ir: role_map.get(orr, orr) for ir, orr in (st.get("roles") or (st.get("config") or {}).get("roles") or {}).items()}
            nested = {**st, "id": f"""{sid}.{st["id"]}""", "in": sub_in, "out": sub_out, "roles": sub_roles, "needs": [kmap.get(k, k) for k in st.get("needs", [])], "gives": [kmap.get(k, k) for k in st.get("gives", [])]}
            n_steps, merged_roles, merged_data = _inline_sub(nested, merged_roles, merged_data, resolve, overrides, (*stack, sub_name))
            expanded_steps.extend(n_steps)
            continue
        inner_needs = list(st.get("needs", []))
        inner_gives = list(st.get("gives", []))
        outer_needs = [kmap.get(k, k) for k in inner_needs]
        # Attach outer gate keys to steps that don't depend on internal outputs
        if gate_needs and not any(k in {g for prev in sub_plan["steps"] for g in prev.get("gives", [])} for k in inner_needs):
            outer_needs = list(dict.fromkeys([*gate_needs, *outer_needs]))
        outer_gives = [kmap.get(k, k) for k in inner_gives]
        from_map = {**{k: kmap[k] for k in inner_needs if k in kmap and kmap[k] != k}, **{k: kmap.get(v, v) for k, v in (st.get("from") or {}).items()}}
        as_map = {**{k: kmap[k] for k in inner_gives if k in kmap and kmap[k] != k}, **{k: kmap.get(v, v) for k, v in (st.get("as") or {}).items()}}
        st_cfg = _remap_roles(_remap_step_cfg(st.get("type", ""), st.get("config") or {}, kmap), role_map)
        # Keep `give` local so `as` translates local output names to outer names cleanly
        out_step = {**st, "id": f"""{sid}.{st["id"]}""", "sub": sid, "needs": outer_needs, "gives": outer_gives, "config": st_cfg}
        if from_map: out_step["from"] = from_map
        if as_map: out_step["as"] = as_map
        if "keep" not in st and "keep" in s: out_step["keep"] = s["keep"]
        expanded_steps.append(out_step)
    return expanded_steps, merged_roles, merged_data

def expand(plan: dict, inputs: dict = None, verbatim: dict = None, resolve=None, overrides: dict = None) -> dict:
    """Expands nested sDAG `type: "sub"` steps (with optional overrides={step_id: replacement_plan}) and every `each`-step for these inputs, then renders parameters/data into step configs."""
    work_steps, merged_roles, merged_data = [], dict(plan.get("roles") or {}), dict(plan.get("data") or {})
    for s in plan["steps"]:
        if s.get("type") == "sub":
            sub_steps, merged_roles, merged_data = _inline_sub(s, merged_roles, merged_data, resolve=resolve, overrides=overrides)
            work_steps.extend(sub_steps)
        else:
            work_steps.append(s)

    base_plan = {**plan, "roles": merged_roles, "data": merged_data, "steps": work_steps}
    env, steps, fam = start_keys(base_plan, inputs), [], {}

    def fill(t, *envs):
        asis, cfg = (verbatim or {}).get(t.get("type"), ()), t.get("config") or {}
        out = {k: v for k, v in cfg.items() if k not in asis}
        for e in envs: out = render(out, e)
        return {**out, **{k: cfg[k] for k in asis if k in cfg}}

    for s in base_plan["steps"]:
        if "each" not in s:
            steps.append({**s, "config": fill(s, env)})
            continue
        inner = s.get("steps") or [{**{k: v for k, v in s.items() if k not in ("each", "in_turn")}, "id": ""}]
        own, combos = {k for t in inner for k in t.get("gives", [])}, list(itertools.product(*(render(v, env) for v in s["each"].values())))
        name = lambda n, t: ".".join(x for x in (s["id"], str(n), t["id"]) if x)
        for n, combo in enumerate(combos):
            item = dict(zip(s["each"], combo))
            for j, t in enumerate(inner):
                wait = [] if j else [*(s.get("needs", []) if "steps" in s else []), *([f"@{name(n - 1, inner[-1])}"] if s.get("in_turn") and n else [])]
                steps.append({**t, "id": name(n, t), "of": s["id"], "item": item, "config": fill(t, item, env), "needs": [f"{k}.{n}" if k in own else k for k in t.get("needs", [])] + wait, "gives": [f"{k}.{n}" for k in t.get("gives", [])], "as": {k: f"{k}.{n}" for k in t.get("gives", [])}, "from": {k: f"{k}.{n}" for k in t.get("needs", []) if k in own}})
        fam.update({k: [f"{k}.{n}" for n in range(len(combos))] for k in own})
    for t in steps:
        if hit := [k for k in t.get("needs", []) if k in fam]:
            t.update(needs=[x for k in t["needs"] for x in (fam[k] if k in fam else [k])], **{"from": {**t.get("from", {}), **{k: fam[k] for k in hit}}})
    return {**base_plan, "steps": steps}

def check(plan: dict, types=None):
    """ValueError naming everything wrong: duplicate step ids, missing keys, unknown step types."""
    ids, made = [s["id"] for s in plan["steps"]], given(plan).union(*(gives(s) | {mark(s)} for s in plan["steps"]))
    wrong = [f"step id {i!r} is used twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    wrong += [f"""step {s["id"]!r} needs {sorted(needs(s) - made)}, which no step gives and no parameter supplies""" for s in plan["steps"] if needs(s) - made]
    wrong += [f"""step {s["id"]!r}: no step type {s["type"]!r}""" for s in plan["steps"] if types is not None and s["type"] not in types]
    if wrong: raise ValueError("; ".join(wrong))

def wanted(plan: dict, have: set) -> set:
    """Ids of steps that still have to run, given existing keys. Minimal recovery: skips steps whose outputs are no longer needed."""
    todo, want = [s for s in plan["steps"] if mark(s) not in have], set()
    while True:
        new = {s["id"] for s in todo if s["id"] not in want and (not any(needs(t) & gives(s) for t in plan["steps"] if t is not s) or any(t["id"] in want and (needs(t) & gives(s)) - have for t in todo if t is not s))}
        if not new: return want
        want |= new

def downstream(plan: dict, keys: set) -> set:
    """Step ids affected directly or transitively when any key in `keys` changes (for amend and live mid-run tweak)."""
    keys = set(keys)
    hit = {s["id"] for s in plan["steps"] if needs(s) & keys}
    while (more := {s["id"] for s in plan["steps"] if s["id"] not in hit and any(needs(s) & gives(t) for t in plan["steps"] if t["id"] in hit)}):
        hit |= more
    return hit

def ready(plan: dict, have: set, busy=()) -> list:
    want = wanted(plan, have)
    return [s for s in plan["steps"] if s["id"] in want and s["id"] not in busy and needs(s) <= have]

def course(plan: dict, have: set) -> list:
    """Remaining waves of step ids: [[can start now], [after those], ...]."""
    have, waves = set(have), []
    while (wave := ready(plan, have)):
        waves.append([s["id"] for s in wave])
        have = have.union(*(gives(s) | {mark(s)} for s in wave))
    return waves

def segments(plan: dict, have: set) -> list:
    """Partitions remaining waves into sDAG segments: straight width-1 chains as {"kind": "list", "steps": [...]}, parallel/branched regions as {"kind": "graph", "waves": [[...]]}."""
    segs = []
    for wave in course(plan, have):
        if len(wave) == 1:
            if segs and segs[-1]["kind"] == "list": segs[-1]["steps"].append(wave[0])
            else: segs.append({"kind": "list", "steps": [wave[0]]})
        else:
            if segs and segs[-1]["kind"] == "graph": segs[-1]["waves"].append(wave)
            else: segs.append({"kind": "graph", "waves": [wave]})
    return segs

def unreached(plan: dict, have: set) -> list: return sorted(wanted(plan, have) - {i for w in course(plan, have) for i in w})
