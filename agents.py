"""agents.py - AIs that work in the household as members: a profile per AI (library kind "agent"), what it has been granted, and how it hands work to sub-agents within that grant.
An AI is treated like a person who was given access: it reads what it was let see, keeps its own notes without asking, and proposes every change to anything that is not its own. Safety and trust come from the stakes rules (proposals, masks, review), the same for any model behind it.

A profile: {"name", "about", "owner": the portal user who grants it, "users": [others who may work with it],
  "prompts" / "contexts": [library ids], "system": standing instructions,
  "num_ctx", "rounds", "kv_cache_type", "reply_tokens", "think", "temperature",
  "read_first": [{"project", "file"}],
  "grants": {"space", "projects", "files", "tools", "skills", "delegate": {"most", "rounds"}, "background": {"most"}}}
A run names the profile (agent step config "profile"); what the run asks for beyond the grant is refused, what it asks for within it narrows it. A sub-agent works as the same AI (the same masks) with a subset of its grants and never more.
delegate supports background=True (non-blocking via aviary.beside), managed alongside background tasks via task_status, stop_task, and resume_task."""
import json, time, asyncio
from . import agent_loop as AL, steps

def _may_use(pr: dict, who: str) -> bool: return not pr.get("owner") or who in (pr["owner"], *(pr.get("users") or [])) or "*" in (pr.get("users") or [])

GRANTS = ("space", "projects", "files", "tools", "skills", "delegate", "background")
RUNS = {"num_ctx": "num_ctx", "rounds": "rounds"}
OPTIONS = {"kv_cache_type": "kv_cache_type", "reply_tokens": "num_predict", "temperature": "temperature"}

def grants(pr: dict) -> dict:
    """What a profile grants: its fields (library kind agent), over its older "grants" object."""
    g = {**(pr.get("grants") or {}), **{k: pr[k] for k in ("space", "projects", "files", "tools", "skills") if pr.get(k) not in (None, "", [])}}
    if "delegate_most" in pr: g = {k: v for k, v in g.items() if k != "delegate"} | ({"delegate": {"most": int(pr["delegate_most"]), "rounds": int(pr.get("delegate_rounds") or 30)}} if int(pr.get("delegate_most") or 0) > 0 else {})
    if "background_most" in pr: g = {k: v for k, v in g.items() if k != "background"} | ({"background": {"most": int(pr["background_most"])}} if int(pr.get("background_most") or 0) > 0 else {})
    return g

def _lib(ctx): return ctx.director.aviary.lib

def _within(name: str, asked, granted):
    """What a run may have of one grant: the grant itself when it asks nothing, else what it asks if the grant covers it; PermissionError otherwise."""
    if asked in (None, "", [], False): return granted
    if name == "projects" and granted is True: return asked
    if isinstance(granted, list) and isinstance(asked, list) and set(map(str, asked)) <= set(map(str, granted)): return asked
    if isinstance(granted, list) and isinstance(asked, str) and asked in map(str, granted): return [asked]
    if asked == granted: return asked
    raise PermissionError(f"this AI is not granted {name} {asked!r} (granted: {granted!r})")

def prepare(cfg: dict, ctx) -> dict:
    """An agent step's config with its profile applied: grants narrowed by config, identity agent:<id>, standing instructions, skills, and sub-agent rules."""
    if "profile" not in cfg: return cfg
    owner = str(ctx.run.meta.get("owner") or "")
    if not cfg["profile"] and cfg.get("profile_optional"): return {k: v for k, v in cfg.items() if k not in ("profile", "profile_optional")}
    if not cfg["profile"]:
        mine = [x["id"] for x in _lib(ctx).list("agent") if _may_use(x, owner)]
        if len(mine) != 1: raise ValueError(f"""choose which AI works here (its profile){": " + ", ".join(mine) if mine else ": there is none yet (library kind agent)"}""")
        cfg = {**cfg, "profile": mine[0]}
    aid = str(cfg["profile"])
    pr = _lib(ctx).get("agent", aid)
    if not _may_use(pr, owner): raise PermissionError(f"""the AI {aid} works for {pr["owner"]}{" and " + ", ".join(pr["users"]) if pr.get("users") else ""}, not for {owner or "work without an owner"}""")
    g = grants(pr)
    out = {**cfg, **{k: _within(k, cfg.get(k), g.get(k)) for k in GRANTS if k in g or cfg.get(k)}, "as": f"agent:{aid}", "author": cfg.get("author") or f"agent:{aid}"}
    out.update({to: pr[k] for k, to in RUNS.items() if pr.get(k) and not cfg.get(to)})
    out.update({k: [*(pr.get(k) or []), *[x for x in cfg.get(k) or [] if x not in (pr.get(k) or [])]] for k in ("prompts", "contexts", "blocks") if pr.get(k) or cfg.get(k)})
    body, opts = cfg.get("body") or {}, {to: pr[k] for k, to in OPTIONS.items() if pr.get(k) not in (None, "", 0)}
    if opts or pr.get("think"): out["body"] = {**({"think": pr["think"] == "on"} if pr.get("think") else {}), **body, "options": {**opts, **(body.get("options") or {})}}
    skills = "\n\n".join(str(_lib(ctx).get("skill", s).get("text", "")) for s in out.get("skills") or [] if _lib(ctx).has("skill", s))
    out["system"] = "\n\n".join(x for x in (str(pr.get("system") or ""), str(cfg.get("system") or ""), f"Skills:\n{skills}" if skills else "") if x)
    out["_profile"] = {"id": aid, **pr}
    return out

def _self(cfg: dict) -> dict:
    """The profile a run works as: its AI member's, or for an AI account working with its own reach (no member named) one made from the account."""
    if cfg.get("_profile"): return {**cfg["_profile"], "grants": grants(cfg["_profile"])}
    acct = str(cfg.get("as") or "ai").partition(":")[2] or str(cfg.get("as") or "ai")
    return {"id": acct, "name": acct, "grants": {k: cfg[k] for k in GRANTS if cfg.get(k)}}

def notify_tool() -> dict: return AL._tool("notify_main", "Put a progress update or milestone into the primary interaction stream (Slot 1) while you keep working.", {"message": AL._p("string", "concise status or milestone update"), "respond": AL._p("boolean", "true (default): the live conversation answers it now, for something the person should hear about. false: it is only written into the conversation, to be known when the next message comes - use this for routine progress"), "urgent": AL._p("boolean", "true only if it should interrupt an active reply; default false")}, ["message"])

async def notify(ctx, a: dict) -> tuple:
    """notify_main, for every toolset that serves it: the message goes into the stream this run was started from, with or without an answer to it there."""
    ex, u, cid = ctx.director.aviary.executive, ctx.run.meta.get("owner", ""), ctx.run.meta.get("notify_cid", "")
    if not (ex.wake_main_cb and u and cid): return False, "this run was not started from a live stream: there is nowhere to put the message"
    respond = a.get("respond") is not False
    await ex.wake_main_cb(u, cid, f"""[Progress from {ctx.run.meta.get("label") or ctx.run.id}]: {a["message"]}""", "recovery" if a.get("urgent") else "status" if respond else "note")
    return True, json.dumps({"ok": True, "answered_live": respond})

class AgentTools:
    """What the AI has (my_grants); delegate (sync or background=True) and background task control (start_task, task_status, stop_task, resume_task)."""
    def __init__(self, cfg, ctx): self.cfg, self.ctx, self.pr, self.given, self.binding = cfg, ctx, _self(cfg), 0, asyncio.Lock()
    def _have(self) -> dict: return {"you": self.cfg["as"], "name": self.pr.get("name") or self.pr["id"], "working for": self.ctx.run.meta.get("owner") or "nobody", **{k: self.cfg.get(k) for k in GRANTS if self.cfg.get(k)}}

    async def open(self) -> str:
        first = "\n\n".join(self._read_first())
        d = self.cfg.get("delegate")
        del_cap = int(d.get("most") or 0) if d else 0
        del_lim = f"at most {del_cap} per run" if del_cap > 0 else f"""priority <= {int(d.get("priority_max", -1))} (uncapped count)"""
        del_note = f""" You may hand multi-step work to a sub-agent (delegate, {del_lim}): it runs asynchronously in the background by default (background=true) so this main stream stays free. You can pass a specialized profile (library kind agent), skills, focused instructions, or a specific model/pool (e.g. "~pool|subagents" or "<node>|<model>"). Its grants stay strictly inside yours and its proposals wait for review. Check progress with task_status, stop with stop_task, or continue with resume_task.""" if d else ""
        bg_note = " You may start your tools as tasks that go on without you (start_task), check on them (task_status), stop them (stop_task), and resume stopped ones (resume_task); tell the person which tasks you started and what each is for." if self.cfg.get("background") else ""
        return f"""You are {self.pr.get("name") or self.pr["id"]} ({self.cfg["as"]}), a member of this household's system working for {self.ctx.run.meta.get("owner") or "nobody"}. What you have (my_grants repeats it): {json.dumps(self._have(), ensure_ascii=False)}.
How changes work here: your own space is yours (write freely: notes, plans, what you think matters). Everything else you change by proposal - project files beyond what your mask lets you write, code files, shared preferences and skills - and a person accepts or declines each one. Say why in each proposal. Nothing is lost: earlier versions are kept.{del_note}{bg_note}""" + (f"\n\nShared with the person (read at every start; propose changes to them like any file):\n{first}" if first else "")

    def _read_first(self) -> list:
        rf = self.pr.get("read_first") or []
        if not rf or not self.cfg.get("projects"): return []
        from tools.muninn import projects as PJ
        who = (self.cfg["as"], str(self.ctx.run.meta.get("owner") or ""))
        return [f"""--- {x["project"]}/{x["file"]} ---\n{PJ.read(x["project"], x["file"], who)[:12000]}""" for x in rf]

    def _mine(self) -> list: return [r for r in self.ctx.director.runs.values() if r.meta.get("by") == self.cfg["as"] and r.meta.get("owner") == self.ctx.run.meta.get("owner")]

    def _task(self, r) -> dict:
        """A task as the AI reads it: state, active steps, live rounds & working notes (for failure/context-limit recovery), error, and results."""
        v, gives = r.view(), [g for s in r.plan["steps"][-1:] for g in s.get("gives", [])]
        live_rounds, live_notes = None, ""
        kept_agent = r.dir / "agent" / "work.json"
        if kept_agent.exists():
            try:
                wd = json.loads(kept_agent.read_text())
                live_rounds = wd.get("round")
                live_notes = str(wd.get("notes") or "")[:2000]
            except Exception: pass
        return {"task": r.id, "label": r.meta.get("label", ""), "tool": r.meta.get("tool", ""), "state": r.meta["state"], "for_s": round(time.time() - r.meta.get("created", time.time())), "working": v["busy"], **({"rounds_so_far": live_rounds} if live_rounds is not None else {}), **({"notes": live_notes} if live_notes else {}), **({"error": r.meta["error"]} if r.meta.get("error") else {}), **({"results": {k: str(r.data[k])[:4000] for k in gives if r.data.get(k) and not (k == "notes" and live_notes)}} if r.meta["state"] == "done" else {})}

    async def _background(self, name, a):
        """start_task / task_status / stop_task / resume_task: manage background tools and background delegated sub-agents."""
        if name == "task_status":
            rs = [r for r in self._mine() if not a.get("task") or r.id == a["task"]]
            return bool(rs) or not a.get("task"), json.dumps([self._task(r) for r in sorted(rs, key=lambda r: r.meta.get("created", 0))[-20:]] or ("no such task of yours" if a.get("task") else "no tasks started"), ensure_ascii=False, default=str)
        if name == "stop_task":
            r = next((r for r in self._mine() if r.id == a.get("task")), None)
            if not r: return False, f"""no task of yours named {a.get("task")!r} (task_status lists them)"""
            self.ctx.director.stop(r.id, now=bool(a.get("now")))
            return True, json.dumps(self._task(r), ensure_ascii=False, default=str)
        if name == "resume_task":
            r = next((r for r in self._mine() if r.id == a.get("task")), None)
            if not r: return False, f"""no task of yours named {a.get("task")!r} (task_status lists them)"""
            if r.meta["state"] in ("running", "stopping"): return False, f"""task {r.id} is already {r.meta["state"]}"""
            await self.ctx.director.aviary.go(r.id)
            return r.meta["state"] not in ("failed", "unplaced"), json.dumps(self._task(r), ensure_ascii=False, default=str)
        going = [r for r in self._mine() if r.meta["state"] in ("new", "running", "stopping", "held")]
        bg_cap = int(self.cfg["background"].get("most") or 0)
        if bg_cap > 0 and len(going) >= bg_cap: return False, f"""{len(going)} of your tasks are going, your most ({bg_cap}): wait for one (task_status) or stop one"""
        tools = {t["name"]: t for t in (steps._tool(self.ctx.director.aviary, x) for x in self.cfg.get("tools") or [])}
        if a.get("tool") not in tools: return False, f"""start_task runs one of your tools: {", ".join(tools) or "you have none"} - not {a.get("tool")!r}"""
        t, me = tools[a["tool"]], self.ctx.run
        prio = min(int(me.meta.get("priority", 0)), int(self.cfg["background"].get("priority_max", -1)))
        rid = f"""task-{self.pr["id"]}-{int(time.time() * 1000) % 10**10}"""
        st = await self.ctx.director.aviary.beside(me, rid, t["plan"], {**{k: v for k, v in (a.get("arguments") or {}).items() if k in (t["plan"].get("params") or {})}, **t["fixed"]}, self.cfg.get("roles"), label=str(a.get("label") or a["tool"]), priority=prio)
        self.ctx.director.runs[rid].meta.update(by=self.cfg["as"], tool=a["tool"])
        return st not in ("failed", "unplaced"), json.dumps(self._task(self.ctx.director.runs[rid]), ensure_ascii=False, default=str)

    async def tools(self) -> list:
        out = [AL._tool("my_grants", "What you have been granted: your own space, projects, code files, tools, skills, delegate, and background tasks.", {}, read_only=True)]
        if self.cfg.get("delegate"):
            out.append(AL._tool("delegate", "Hand multi-step work (coding, file inspection, research, writing) to a sub-agent. Runs asynchronously in the background by default (background=true) so this main stream stays free. Supports specialized setups via profile, skills, focused instructions, or a different model/pool.", {
                "task": AL._p("string", "the whole task, standing on its own: what to change, where, how to check it"),
                "tools": {"type": "array", "items": {"type": "string"}, "description": "pipelines it may use: a subset of yours (empty: none)"},
                "files": {"description": "true for all your granted file spaces, false for none, or a list of specific space ids (subset of yours)"},
                "projects": {"type": "array", "items": {"type": "string"}, "description": "projects it may work on: a subset of yours (empty: none)"},
                "profile": AL._p("string", "optional specialized AI profile id (library kind agent, e.g. portal-dev) for its instructions and skills; grants stay strictly within yours"),
                "skills": {"type": "array", "items": {"type": "string"}, "description": "optional library skill ids to load (e.g. coding_agent_rules)"},
                "instructions": AL._p("string", "optional task-specific system instructions for this sub-agent (e.g. coding standards, output schema)"),
                "model": AL._p("string", "optional model or pool override: '~pool|<pool>' or '<provider>|<model>' (empty: default model)"),
                "rounds": AL._p("integer", "optional round cap for this sub-agent (clamped to your granted delegate.rounds)"),
                "helper": AL._p("boolean", "true: use the smaller helper model when no explicit model is given"),
                "background": AL._p("boolean", "default true: start asynchronously and return task id immediately; set false only for tiny quick waits"),
                "label": AL._p("string", "short label shown in task_status and runs list")
            }, ["task"], together=True))
        if self.cfg.get("background"):
            out.append(AL._tool("start_task", "Start one of your tools as a background task without waiting for it. Check it with task_status, stop it with stop_task, or resume it with resume_task.", {"tool": AL._p("string", "which of your tools"), "arguments": {"type": "object", "description": "the tool's arguments"}, "label": AL._p("string", "a few words saying what this task is for")}, ["tool", "arguments"]))
        if self.cfg.get("delegate") or self.cfg.get("background"):
            out += [
                AL._tool("task_status", "Your background tasks and background sub-agents: state, rounds so far, active steps, error, and results once done. Name one, or omit for all.", {"task": AL._p("string", "task id; empty: all of yours")}, [], read_only=True),
                AL._tool("stop_task", "Stop one of your background tasks or sub-agents.", {"task": AL._p("string", "its id"), "now": AL._p("boolean", "stop immediately; work under way is lost")}, ["task"]),
                AL._tool("resume_task", "Resume a stopped, interrupted, or failed background task or sub-agent from its kept state.", {"task": AL._p("string", "its id")}, ["task"]),
            ]
        if self.ctx.run.meta.get("notify_cid"):
            out.append(notify_tool())
        return out

    def _delegate_files(self, asked):
        """Resolves delegate's `files` argument strictly within this agent's granted file spaces."""
        granted = self.cfg.get("files")
        if not asked or not granted: return ""
        if asked is True: return granted
        return _within("files", asked, granted if isinstance(granted, list) else [granted])

    async def call(self, name, a):
        if name == "notify_main":
            return await notify(self.ctx, a)
        if name == "my_grants": return True, json.dumps(self._have(), ensure_ascii=False)
        if name in ("start_task", "task_status", "stop_task", "resume_task"): return await self._background(name, a)
        d = self.cfg["delegate"]
        bg = True if a.get("background") is None else bool(a.get("background"))   # async by default so main stream never blocks
        del_cap = int(d.get("most") or 0)
        if del_cap > 0 and self.given >= del_cap: return False, f"""this run has handed on {self.given} tasks, its most ({del_cap}): do the rest yourself or finish"""
        if bg and self.cfg.get("background"):
            going = [r for r in self._mine() if r.meta["state"] in ("new", "running", "stopping", "held")]
            bg_cap = int(self.cfg["background"].get("most") or 0)
            if bg_cap > 0 and len(going) >= bg_cap: return False, f"""{len(going)} of your background tasks are going, your most ({bg_cap}): wait for one (task_status) or stop one"""
        self.given += 1
        n = self.given
        lib = _lib(self.ctx)
        max_rounds = int(d.get("rounds", 60))
        sub_rounds = min(int(a["rounds"]), max_rounds) if a.get("rounds") else max_rounds
        # Optional specialized agent profile (supplies focused instructions & skills while staying strictly within caller's reach)
        sys_parts, skill_ids = [], list(a.get("skills") or [])
        if prof_id := str(a.get("profile") or "").strip():
            if not lib.has("agent", prof_id): return False, f"no AI profile named {prof_id!r} in library"
            sp = lib.get("agent", prof_id)
            if sp.get("system"): sys_parts.append(str(sp["system"]))
            skill_ids = list(dict.fromkeys([*(sp.get("skills") or []), *skill_ids]))
        else:
            if self.cfg.get("system"): sys_parts.append(str(self.cfg["system"]))
        if a.get("instructions"): sys_parts.append(str(a["instructions"]))
        if skill_ids:
            sk_txt = "\n\n".join(str(lib.get("skill", s).get("text", "")) for s in skill_ids if lib.has("skill", s))
            if sk_txt: sys_parts.append(f"Skills:\n{sk_txt}")
        sub = {"role": "main", "task": str(a["task"]), "mode": "task", "as": self.cfg["as"], "author": self.cfg.get("author"), "rounds": sub_rounds,
               "space": (f"""{self.cfg["space"].partition("/_sub/")[0]}/_sub/{self.ctx.run.id}-d{n}""" if self.cfg.get("space_in") == "users" else f"""{self.cfg["space"]}-work""") if self.cfg.get("space") else "",
               "space_in": self.cfg.get("space_in", ""),
               "tools": _within("tools", list(a.get("tools") or []), self.cfg.get("tools") or []) if a.get("tools") else [],
               "projects": _within("projects", list(a.get("projects") or []), self.cfg.get("projects")) if a.get("projects") else False,
               "files": self._delegate_files(a.get("files")),
               "system": "\n\n".join(x for x in sys_parts if x),
               "give": {"summary": "text", "status": "status", "proposed": "proposed", "notes": "notes"}}
        if sub["files"]: sub["check"] = {"tool": "check_files"}
        me, sid = self.ctx.run, self.ctx.step["id"]
        # Optional explicit model/pool override for specialized sub-agent (e.g. coding model on N3)
        model_spec = str(a.get("model") or "").strip()
        model_pin = None
        if model_spec:
            if model_spec.startswith("~pool|"): model_pin = {"pool": model_spec.split("|", 1)[1]}
            elif model_spec.startswith("pool~"): model_pin = {"pool": model_spec[5:]}
            elif "|" in model_spec: prov, asset = model_spec.split("|", 1); model_pin = {"provider": prov, "asset": asset}
            else: return False, f"""model {model_spec!r}: name it as "<provider>|<model>" or "~pool|<pool>" (list_resources lists both)"""
            if (kind := "provider" if model_pin.get("provider") else "pool") and model_pin[kind] != "*" and not lib.has(kind, model_pin[kind]): return False, f"""there is no {"machine" if kind == "provider" else "pool"} {model_pin[kind]!r} (there are: {", ".join(x["id"] for x in lib.list(kind)) or "none"})"""
            if model_pin.get("provider") and not self.ctx.director.aviary.access.allowed(lib, me.meta.get("owner") or "", model_pin["provider"], model_pin["asset"]): return False, f"{model_spec} is not open to {me.meta.get('owner') or 'this run'}"
        role = "helper" if not model_pin and a.get("helper") and "helper" in (me.plan.get("roles") or {}) else "main"
        if not model_pin:
            async with self.binding:
                if role not in (me.meta.get("bound") or {}): await self.ctx.director.aviary.bind(me, {role})
            if not me.meta["bound"].get(role): role = "main"
        plan = {"name": str(a.get("label") or "Delegated task"), "roles": {"main": {"needs": ["chat"], "about": "the sub-agent's model"}}, "params": {}, "steps": [{"id": "work", "type": "agent", "keep": True, "needs": [], "gives": ["summary", "status", "proposed", "notes"], "config": sub}]}
        prio = min(int(me.meta.get("priority", 0)), int(d.get("priority_max", -1)))
        if bg:
            rid = f"""sub-{self.pr["id"]}-{int(time.time() * 1000) % 10**10}"""
            roles_map = {} if model_pin else {"main": role}
            st = await self.ctx.director.aviary.beside(me, rid, plan, {}, roles_map, label=str(a.get("label") or a["task"][:60]), priority=prio, pins={"main": model_pin} if model_pin else None)
            self.ctx.director.runs[rid].meta.update(by=self.cfg["as"], tool="delegate")
            return st not in ("failed", "unplaced"), json.dumps(self._task(self.ctx.director.runs[rid]), ensure_ascii=False, default=str)
        rid = f"{me.id}~{sid}~d{n}"
        st = await self.ctx.director.lend(me, self.ctx.step, self.ctx.director.aviary.sub(me, rid, plan, {}, {} if model_pin else {"main": role}, priority=prio, pins={"main": model_pin} if model_pin else None))
        r = self.ctx.director.runs[rid]
        return st == "done", json.dumps({"status": r.data.get("status", st), "summary": r.data.get("summary") or r.meta.get("error", ""), **({"notes": r.data["notes"]} if r.data.get("notes") and r.data.get("status") != "done" else {}), "proposed": r.data.get("proposed"), "run": rid}, ensure_ascii=False, default=str)

    async def close(self, status) -> dict: return {"delegated": self.given}

AL.PREPARE.append(prepare)
AL.register_toolset("agent", AgentTools, lambda cfg: cfg.get("_profile") or cfg.get("delegate") or cfg.get("background"))
