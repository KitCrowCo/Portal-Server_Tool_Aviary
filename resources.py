"""resources.py - what is available, as it really is (decision D-05): groupings, their parts, models and where their copies are, and every figure with what it is said to be beside what it was measured to be.
One SQLite file (resources.db beside the library):
  groups(id, kind, name, provider)        a machine, a site, an outside service - a grouping of parts, for naming and entering them; the planner reads parts and paths
  parts(id, grp, kind, name, attrs)       cpu, ram, gpu, storage (one per place the machine keeps things), link (a path between two groups: "a~b", measured from a, to_mb_s is a to b)
  models(id, name, facts)                 one row per distinct model file, whatever it is called where (identity: architecture and exact size; name and size where the header cannot be read); facts are its header's
  copies(model, grp, name, location, size, t)   where a copy of it is, under the name that machine uses
  figures(subject, key, stated, measured, n, unit, source, t)   one figure of a part, a model, or a model on a group ("<model>@<group>": decode_tps, prefill_tps, ttft_s, first_s, ram_gb_loaded, gpu_gb_loaded): stated is the label or a value computed from labels (a first guess); measured is the running mean of tests, n how many; confidence = n / (n + 2)
Sync rebuilds groups, parts, models and copies from what the providers report; figures are kept and only added to. Nothing here decides placement: the planner and Asio read it.
estimate(): a figure not measured on one group, guessed from what was measured elsewhere (decode speed from the group's measured memory rate per byte of the model), marked as an estimate."""
import re, json, math, time, sqlite3, asyncio, ipaddress, urllib.parse, httpx
from urllib.parse import quote
from pathlib import Path
from . import providers

SCHEMA = """
CREATE TABLE IF NOT EXISTS groups(id TEXT PRIMARY KEY, kind TEXT, name TEXT, provider TEXT);
CREATE TABLE IF NOT EXISTS parts(id TEXT PRIMARY KEY, grp TEXT, kind TEXT, name TEXT, attrs TEXT);
CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY, name TEXT, facts TEXT);
CREATE TABLE IF NOT EXISTS copies(model TEXT, grp TEXT, name TEXT, location TEXT, size INTEGER, t REAL, PRIMARY KEY(model, grp, name));
CREATE TABLE IF NOT EXISTS figures(subject TEXT, key TEXT, stated REAL, measured REAL, n INTEGER DEFAULT 0, unit TEXT, source TEXT, t REAL, PRIMARY KEY(subject, key));
"""
PORTAL = "portal"   # the group every carried file passes through
NAMING = {"_doc": "How Settings, Models names a model: its base name (rows of the same base are together) and each file's variant (quantization). An instance replaces any key in naming.json beside resources.db (edited from that page, Advanced).", "prefixes": ["hf.co/", "huggingface.co/", "registry.ollama.ai/library/"], "owner": True, "drop": [":latest", ".gguf", "-gguf", "_gguf"], "lower": True, "names": {}}   # owner: the part before the last "/" (a repository's owner) is not part of the name; names: {"a name exactly": {"base": ..., "variant": ...}}
_QUANT = re.compile(r"(?i)(?:^|[-_.:])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|NVFP4))(?=[-_.:]|$)")   # a quant written in a name (Q4_K_M, IQ3_XS, Q8_0, F16, ...), the same tokens as catalog.py

def conf(n: int) -> float: return round(n / (n + 2), 2)

class Resources:
    def __init__(self, path: Path, lib):
        self.path, self.lib = path, lib
        with self._db() as db: db.executescript(SCHEMA)

    def _db(self): return sqlite3.connect(self.path)

    # --- Figures ---

    def state(self, subject: str, key: str, value, unit: str = "", source: str = "label"):
        """What a part or model says it is (or what follows from that by calculation). Measurements are never touched."""
        if value is None: return
        with self._db() as db: db.execute("INSERT INTO figures(subject, key, stated, unit, source, t) VALUES (?,?,?,?,?,?) ON CONFLICT(subject, key) DO UPDATE SET stated=excluded.stated, unit=excluded.unit, source=excluded.source, t=excluded.t", (subject, key, float(value), unit, source, time.time()))

    def measure(self, subject: str, key: str, value: float, unit: str = "", source: str = "test"):
        """One measurement folded into the running mean."""
        with self._db() as db:
            row = db.execute("SELECT measured, n FROM figures WHERE subject=? AND key=?", (subject, key)).fetchone()
            m, n = (row or (None, 0))[0], (row or (None, 0))[1] or 0
            new = value if m is None else (m * n + value) / (n + 1)
            db.execute("INSERT INTO figures(subject, key, measured, n, unit, source, t) VALUES (?,?,?,?,?,?,?) ON CONFLICT(subject, key) DO UPDATE SET measured=?, n=?, source=excluded.source, t=excluded.t, unit=COALESCE(NULLIF(excluded.unit, ''), figures.unit)", (subject, key, new, n + 1, unit, source, time.time(), new, n + 1))

    def figures(self, subject: str = "", prefix: bool = False) -> dict:
        """{subject: {key: {stated, measured, n, conf, unit, source, t, best}}}; best is measured where there is a measurement, else stated."""
        with self._db() as db: rows = db.execute("SELECT subject, key, stated, measured, n, unit, source, t FROM figures" + (" WHERE subject LIKE ?" if prefix else " WHERE subject=?" if subject else ""), (subject + "%",) if prefix else (subject,) if subject else ()).fetchall()
        out = {}
        for s, k, st, me, n, u, src, t in rows: out.setdefault(s, {})[k] = {"stated": st, "measured": me, "n": n or 0, "conf": conf(n or 0), "unit": u, "source": src, "t": t, "best": me if me is not None else st}
        return out

    def per_token(self, mid: str) -> float:
        """Bytes a model reads per generated token: the whole file, or the used share of experts (rough: shared weights not counted apart)."""
        m = self.model(mid) or {}
        return m.get("size", 0) * min(1.0, (m.get("facts", {}).get("experts_used") or 1) / (m.get("facts", {}).get("experts") or 1))

    def rate(self, grp: str) -> dict:
        """A group's effective memory rate while decoding, in bytes/s: measured decode speed x bytes read per token, over the models measured there; else its memory test x 0.6. {} when nothing is known. Shared by estimate() and by anything sizing a model that is not there yet (the catalog)."""
        f = self.figures(prefix=True)
        rates = [d["decode_tps"]["measured"] * self.per_token(s.split("@")[0]) for s, d in f.items() if s.endswith("@" + grp) and d.get("decode_tps", {}).get("measured")]
        rate = sum(rates) / len(rates) if rates else (f.get(f"{grp}/ram", {}).get("mem_gb_s", {}).get("best") or 0) * 1e9 * 0.6   # a memory test reads faster than inference does; 0.6 is a first guess, replaced as soon as one model is measured there
        return {"bytes_s": rate, "from": f"{len(rates)} model(s) measured here" if rates else "the memory test only"} if rate else {}

    def estimate(self, model: str, grp: str) -> dict:
        """Decode speed of a model on a group where it was not measured: the group's effective rate (rate()) over this model's bytes per token. Marked as an estimate; {} when nothing is known."""
        r, per = self.rate(grp), self.per_token(model)
        return {"decode_tps": round(r["bytes_s"] / per, 1), "from": r["from"], "estimate": True} if r and per else {}

    def speed(self, name: str, grp: str) -> float:
        """Decode speed of the copy called name on group grp: measured there, else estimated, else 0 (nothing known). What placement sorts by among things that fit."""
        with self._db() as db: r = db.execute("SELECT model FROM copies WHERE name=? AND grp=?", (name, grp)).fetchone()
        if not r: return 0.0
        f = self.figures(f"{r[0]}@{grp}").get(f"{r[0]}@{grp}", {}).get("decode_tps", {})
        return f.get("measured") or self.estimate(r[0], grp).get("decode_tps") or 0.0

    # --- Groups, parts, models, copies ---

    def _valid_grps(self) -> set:
        if self.lib is None: return set()
        return {PORTAL, *(p["id"] for p in self.lib.list("provider"))}

    def groups(self) -> list:
        with self._db() as db: rows = [dict(zip(("id", "kind", "name", "provider"), r)) for r in db.execute("SELECT id, kind, name, provider FROM groups ORDER BY name")]
        if self.lib is not None:
            out = []
            for g in rows:
                pid = g.get("provider") or g.get("id")
                if pid and pid != PORTAL:
                    if not self.lib.has("provider", pid):
                        continue   # skip deleted providers so panels like Settings > Models never raise KeyError
                    p = self.lib.get("provider", pid)
                    g["name"] = p.get("name") or g["name"]
                    g["kind"] = "server" if p.get("speaks") else "machine"
                out.append(g)
            return sorted(out, key=lambda x: str(x.get("name") or "").lower())
        return rows

    def parts(self, grp: str = "") -> list:
        with self._db() as db: return [{**dict(zip(("id", "grp", "kind", "name"), r[:4])), "attrs": json.loads(r[4] or "{}")} for r in db.execute("SELECT id, grp, kind, name, attrs FROM parts" + (" WHERE grp=?" if grp else ""), (grp,) if grp else ())]

    def model(self, mid: str) -> dict:
        with self._db() as db: r = db.execute("SELECT id, name, facts FROM models WHERE id=?", (mid,)).fetchone()
        return {"id": r[0], "name": r[1], "facts": json.loads(r[2] or "{}"), "size": int(mid.rsplit("-", 1)[-1]) if mid.rsplit("-", 1)[-1].isdigit() else 0} if r else {}

    def models(self) -> list:
        with self._db() as db:
            ms = [{"id": r[0], "name": r[1], "facts": json.loads(r[2] or "{}")} for r in db.execute("SELECT id, name, facts FROM models ORDER BY name")]
            cs = db.execute("SELECT model, grp, name, location, size FROM copies").fetchall()
        valid = self._valid_grps()
        if valid:
            cs = [c for c in cs if c[1] in valid]
        return [m for m in ({**m, "size": int(m["id"].rsplit("-", 1)[-1]), "copies": [dict(zip(("grp", "name", "location", "size"), c[1:])) for c in cs if c[0] == m["id"]]} for m in ms) if m["copies"]]   # a model no machine holds a copy of any more (removed, or once listed only as passed on) is not a model of the set-up; its measured figures stay stored under its id

    def _put(self, db, table: str, row: dict): db.execute(f"""INSERT OR REPLACE INTO {table}({", ".join(row)}) VALUES ({", ".join("?" * len(row))})""", [json.dumps(v) if isinstance(v, (dict, list)) else v for v in row.values()])

    async def _sync_one(self, p: dict) -> dict:
        """One provider's machine as a group of parts, its models and copies. Answers what was found, or the error."""
        g = p["id"]
        try: node, locs, ms = await asyncio.gather(providers.machine(p, "GET", "/node", timeout=25.0), providers.machine(p, "GET", "/locations", timeout=25.0), providers.machine(p, "GET", "/models", timeout=30.0))
        except providers.ProviderError as e: return {"group": g, "error": str(e)}
        hw = node.get("hardware") or {}
        with self._db() as db:
            db.execute("DELETE FROM parts WHERE grp=?", (g,))
            db.execute("DELETE FROM copies WHERE grp=?", (g,))
            self._put(db, "groups", {"id": g, "kind": "machine", "name": p.get("name") or g, "provider": g})
            self._put(db, "parts", {"id": f"{g}/cpu", "grp": g, "kind": "cpu", "name": hw.get("cpu", ""), "attrs": {k: hw.get(k) for k in ("cores", "threads", "arch", "cpu_features")}})
            self._put(db, "parts", {"id": f"{g}/ram", "grp": g, "kind": "ram", "name": "memory", "attrs": {"swap_gb": hw.get("swap_gb"), "limit_gb": hw.get("cgroup_mem_limit_gb")}})
            for i, gpu in enumerate(hw.get("gpus") or []): self._put(db, "parts", {"id": f"{g}/gpu{i}", "grp": g, "kind": "gpu", "name": str(gpu.get("name") if isinstance(gpu, dict) else gpu), "attrs": gpu if isinstance(gpu, dict) else {}})
            for loc in locs.get("locations", []): self._put(db, "parts", {"id": f"""{g}/storage/{loc["name"]}""", "grp": g, "kind": "storage", "name": loc["name"], "attrs": {"path": loc["path"], **(loc.get("disk") or {})}})
            for n in node.get("net") or []: self._put(db, "parts", {"id": f"""{g}/net/{n["name"]}""", "grp": g, "kind": "net", "name": n["name"], "attrs": n})   # an older node reports no interfaces
            for n, src in ((node.get("adapters") or {}).get("remote") or {}).items(): self._put(db, "parts", {"id": f"{g}/source/{n}", "grp": g, "kind": "source", "name": n, "attrs": {k: src.get(k) for k in ("url", "models", "version", "error")}})   # a server this machine passes work on to (an Ollama elsewhere): a resource reached through it
        for n in node.get("net") or []: self.state(f"""{g}/net/{n["name"]}""", "link_mbit", n.get("speed_mbit"), "Mbit/s", "negotiated link, as the driver reports it")
        self.state(f"{g}/cpu", "threads", hw.get("threads"), "threads")
        self.state(f"{g}/ram", "total_gb", hw.get("ram_gb"), "GB")
        for loc in locs.get("locations", []): self.state(f"""{g}/storage/{loc["name"]}""", "total_gb", (loc.get("disk") or {}).get("total_gb"), "GB", "reported by the machine")
        found = 0
        for m in [m for m in ms.get("models", []) if m.get("size") and m.get("adapter") != "remote"]:   # a model the machine only passes on from another server (its "remote" program: <source>/<model>) is not a copy it holds; it is listed where it is kept
            facts = {}
            if "chat" in m.get("capabilities", []) or "embed" in m.get("capabilities", []):
                try: facts = await providers.machine(p, "GET", f"""/api/model/facts?model={m["name"]}""", timeout=20.0)
                except providers.ProviderError as e: facts = {"unread": str(e)}   # a program without header facts (or an older node): the model is still listed, by size, with why its header was not read
            mid = f"""{facts["general.architecture"]}-{m["size"]}""" if facts.get("general.architecture") else f"""{m["name"].replace("-", "_")}-{m["size"]}"""   # the same file under other names is one model; without its header, a name and size are all there is to tell files apart
            with self._db() as db:
                if facts or not db.execute("SELECT 1 FROM models WHERE id=?", (mid,)).fetchone(): self._put(db, "models", {"id": mid, "name": m["name"], "facts": {**{k: v for k, v in facts.items() if k not in ("name", "size", "source")}, "capabilities": m.get("capabilities", [])}})
                self._put(db, "copies", {"model": mid, "grp": g, "name": m["name"], "location": m.get("standby") and f"""{m["standby"]} (off)""" or "", "size": m["size"], "t": time.time()})
            for k, unit in (("params_b", "B params"), ("block_count", "layers"), ("kv_bytes_per_token_f16", "bytes/token (f16 cache)"), ("context_length", "tokens"), ("bpw", "bits/weight")): self.state(mid, k, facts.get(k), unit, "file header" if k != "kv_bytes_per_token_f16" else "computed from the header (to be verified)")
            found += 1
        return {"group": g, "models": found, "parts": len(self.parts(g))}

    async def _sync_server(self, p: dict) -> dict:
        """A server that does not speak the node contract (speaks: ollama, ...) as a group of kind "server": the models it lists, each a copy kept there by the server itself. It says nothing of its machine, and its files are its own to move or remove, so it has no parts and its copies only show where a model is."""
        g = p["id"]
        try: ms = await providers.assets(p, timeout=20.0)
        except providers.ProviderError as e: return {"group": g, "error": str(e)}
        with self._db() as db:
            db.execute("DELETE FROM copies WHERE grp=?", (g,))
            self._put(db, "groups", {"id": g, "kind": "server", "name": p.get("name") or g, "provider": g})
            if (providers.translator(p["speaks"]).get("assets") or {}).get("models") is False:   # a server whose assets are files of its own kind (poses in a pose bridge), not models: counted, not listed with the models
                self._put(db, "parts", {"id": f"{g}/files", "grp": g, "kind": "files", "name": "files", "attrs": {"count": len(ms)}})
                return {"group": g, "models": 0, "files": len(ms), "parts": 1}
            for m in ms:
                mid = f"""{m["name"].replace("-", "_")}-{int(m.get("size") or 0)}"""
                self._put(db, "models", {"id": mid, "name": m["name"], "facts": {**(m.get("facts") or {}), "capabilities": m.get("capabilities", [])}})   # what the server says of it (quant, parameters: its translator's "facts") is all there is, so it is read again each time
                self._put(db, "copies", {"model": mid, "grp": g, "name": m["name"], "location": f"""kept by the {p["speaks"]} server itself""", "size": int(m.get("size") or 0), "t": time.time()})
        return {"group": g, "models": len(ms), "parts": 0}

    async def sync(self) -> list:
        """Every provider read again: prunes deleted providers from groups/parts/copies, then syncs every current provider."""
        provs = self.lib.list("provider")
        keep = {PORTAL, *(p["id"] for p in provs)}
        with self._db() as db:
            self._put(db, "groups", {"id": PORTAL, "kind": "portal", "name": "this portal", "provider": ""})
            stale = [r[0] for r in db.execute("SELECT id FROM groups").fetchall() if r[0] not in keep]
            for gid in stale:
                db.execute("DELETE FROM copies WHERE grp=?", (gid,))
                db.execute("DELETE FROM parts WHERE grp=?", (gid,))
                db.execute("DELETE FROM groups WHERE id=?", (gid,))
        return await asyncio.gather(*((self._sync_server if p.get("speaks") else self._sync_one)(p) for p in provs))

    # --- Names: one base name per model and the variant of each file (Settings, Models groups its rows by them) ---

    def naming(self) -> dict:
        """The naming rules: NAMING, each key replaced by the instance's naming.json beside the store when it has it."""
        own = self.path.parent / "naming.json"
        return {**NAMING, **(json.loads(own.read_text()) if own.exists() else {})}

    def set_naming(self, rules: dict): (self.path.parent / "naming.json").write_text(json.dumps({k: v for k, v in rules.items() if k in NAMING and k != "_doc"}, indent=1))

    def name_of(self, name: str, facts: dict, rules: dict = None) -> tuple:
        """(base, variant) of a model under one of its names. variant: what the file header says (file_type), else what its server says (quant), else the quant written in the name (a tag after ":" that is not a quant, a size or a version, stays in the base); base: the name without prefixes, owner, the dropped words and the variant, separators made one. "names" in the rules sets either for one name exactly."""
        r = rules or self.naming()
        n = next((name[len(x):] for x in r["prefixes"] if name.lower().startswith(x.lower())), name)
        n = n.rsplit("/", 1)[-1] if r["owner"] else n
        for d in r["drop"]: n = re.sub(re.escape(d), "", n, flags=re.I)
        q = _QUANT.search(n)
        variant = str(facts.get("file_type") or facts.get("quant") or (q.group(1) if q else "")).upper().replace("UD-", "")
        base = re.sub(r"[-_.:]+$", "", (n[:q.start()] + n[q.end():]) if q else n)
        base = re.sub(r"[_:\s]+", "-", base.lower() if r["lower"] else base)
        return tuple({"base": base, "variant": variant, **r["names"].get(name, {})}[k] for k in ("base", "variant"))

    # --- Models as movable resources (D-06): copy, move, remove a copy ---

    def copies(self, mid: str) -> list: return [c for m in self.models() if m["id"] == mid for c in m["copies"]]

    async def where(self, p: dict, name: str) -> dict:
        """Where a model's files are on a machine, as the program that reads it says (Magpie /api/model/where): {"files": [{"location", "path", "size", "to"}], "remove", "rename", "program"}. {} when nothing there says (a model an outside server keeps); a Magpie older than the route is named as such."""
        try: return await providers.machine(p, "GET", f"/api/model/where?model={quote(name)}", timeout=20.0)
        except providers.ProviderError as e:
            if "no program here lists" in str(e): return {}
            if "Not Found" in str(e): raise providers.ProviderError(f"""{p.get("name") or p["id"]} runs a Magpie older than /api/model/where: update it (Settings, Machines, Update) to move, remove or rename its models""")
            raise

    async def reach(self, a: dict, b: dict) -> dict:
        """The address a should use to send to b: {"url", "via", "mb_s"}. Of the networks the two share (lanes), the one measured fastest from a to b (Test on either machine); unmeasured lanes after measured ones, b's own url first among those. b's own url as this portal knows it is used only when no lane is found and it does not name this portal's own machine (localhost, 127.x): that address would reach a itself."""
        loop = (urllib.parse.urlsplit(b["url"]).hostname or "") in ("localhost", "::1") or (urllib.parse.urlsplit(b["url"]).hostname or "").startswith("127.")
        try: lanes = await self.lanes(a, b)
        except providers.ProviderError: lanes = []
        figs = self.figures(f"""{a["id"]}~{b["id"]}@""", prefix=True)
        speed = lambda ln: ((figs.get(f"""{a["id"]}~{b["id"]}@{ln["a_if"]}-{ln["b_if"]}""") or {}).get("to_mb_s") or {}).get("best")
        lanes = [ln for ln in lanes if speed(ln) is not None or not ln["b_addr"].startswith("169.254.")]   # a link-local address (an unaddressed cable) is used only once a test went through it: with two such cables the system may send by the other one
        if lanes and (best := max(lanes, key=lambda ln: (speed(ln) is not None, speed(ln) or 0, not loop and ln["url"].split("//")[1].split(":")[0] == urllib.parse.urlsplit(b["url"]).hostname))): return {"url": best["url"], "via": f"""{best["a_if"]} -> {best["b_if"]}""", "mb_s": speed(best)}
        if loop: raise providers.ProviderError(f"""{b.get("name") or b["id"]} is known here as {b["url"]} (this portal's own machine), and no network it shares with {a.get("name") or a["id"]} was found to send over: Test on both machines lists their networks""")
        return {"url": b["url"], "via": "its address as this portal knows it", "mb_s": None}

    async def _relay_file(self, src: dict, dst: dict, f: dict, note=lambda s: None):
        """Streams one file from `src` to `dst` through Portal Server in 1 MB chunks when no direct node-to-node network lane exists (e.g. WSL/loopback Windows host)."""
        import httpx
        to = f["to"]
        su = providers.route_urls(src)[0]
        du = providers.route_urls(dst)[0]
        sh = {"Authorization": f"""Bearer {src["key"]}"""} if src.get("key") else {}
        dh = {"Authorization": f"""Bearer {dst["key"]}"""} if dst.get("key") else {}
        src_url = f"""{su}/files/{quote(f["location"], safe="")}/{quote(f["path"], safe="/")}"""
        dst_url = f"""{du}/files/{quote(to["location"], safe="")}/{quote(to["path"], safe="/")}?overwrite=1"""
        t0, sent = time.perf_counter(), 0
        async with httpx.AsyncClient(timeout=httpx.Timeout(connect=15.0, read=600.0, write=600.0, pool=15.0), trust_env=False, verify=providers.TLS) as c_src, \
                   httpx.AsyncClient(timeout=httpx.Timeout(connect=15.0, read=600.0, write=600.0, pool=15.0), trust_env=False, verify=providers.TLS) as c_dst:
            async with c_src.stream("GET", src_url, headers=sh) as r_in:
                if r_in.status_code != 200:
                    raise providers.ProviderError(f"""relay read failed on {src.get("name") or src["id"]} (HTTP {r_in.status_code})""")
                async def _chunks():
                    nonlocal sent
                    async for ch in r_in.aiter_bytes(1024 * 1024):
                        sent += len(ch)
                        yield ch
                r_out = await c_dst.put(dst_url, content=_chunks(), headers=dh)
                if r_out.status_code not in (200, 201):
                    raise providers.ProviderError(f"""relay write failed on {dst.get("name") or dst["id"]} (HTTP {r_out.status_code}): {r_out.text[:300]}""")
        dt = max(0.01, time.perf_counter() - t0)
        note(f"""relayed {f["path"].rsplit("/", 1)[-1]} via Portal Server ({sent / 1e9:.2f} GB at {sent / 1e6 / dt:.1f} MB/s)""")

    async def copy(self, mid: str, src: dict, name: str, dst: dict, note=lambda s: None) -> dict:
        """Copies a model from `src` to `dst`: uses direct node-to-node transfer when a shared lane exists, and falls back cleanly to streaming via Portal Server whenever no direct lane exists (such as a local Windows host at 127.0.0.1)."""
        if not (w := await self.where(src, name)): raise providers.ProviderError(f"""{src.get("name") or src["id"]} cannot say where {name}'s files are, so it cannot be copied from there (a model an outside server keeps is copied by that server)""")
        way, use_relay = None, False
        try:
            way = await self.reach(src, dst)
            fast = f"""{way["mb_s"]:.1f} MB/s measured""" if way["mb_s"] else "not measured yet"
            note(f"""{src.get("name") or src["id"]} sends direct to {way["url"]} ({way["via"]}, {fast})""")
        except providers.ProviderError as e:
            use_relay = True
            note(f"""no direct node-to-node lane ({e}) - streaming via Portal Server intermediary instead""")
        for f in w["files"]:
            to = f["to"]
            note(f"""sending {f["path"].rsplit("/", 1)[-1]} ({f["size"] / 1e9:.1f} GB) to {to["location"]}/{to["path"]}""")
            if use_relay:
                await self._relay_file(src, dst, f, note)
                continue
            t = await providers.machine(dst, "POST", "/files/ticket", {"location": to["location"], "under": to["path"].rsplit("/", 1)[0] if "/" in to["path"] else to["path"], "seconds": 6 * 3600}, timeout=20.0)
            try:
                await providers.machine(src, "POST", "/files/send", {"from": {"location": f["location"], "path": f["path"]}, "to": {"url": way["url"], "ticket": t["ticket"], "location": to["location"], "path": to["path"]}}, timeout=24 * 3600.0)
            except providers.ProviderError as e:
                if f is not w["files"][0] and "exists" in str(e):
                    note(f"""{to["path"]} is there already: kept as it is (a file the model shares, such as a vision projector another quantization of it brought)""")
                    continue
                if any(k in str(e).lower() for k in ("connect", "unreachable", "timeout", "network", "refused")):
                    note(f"""direct send failed ({str(e)[:120]}) - falling back to streaming via Portal Server""")
                    use_relay = True
                    await self._relay_file(src, dst, f, note)
                else:
                    raise
        await self._sync_one(dst)
        here = [c for c in self.copies(mid) if c["grp"] == dst["id"]]
        note(f"""arrived: {"the same model (size and header agree)" if here else "a file arrived but it does not read as the same model - check it before removing anything"}""")
        return {"copied": bool(here), "to": dst["id"], "files": [f["to"] for f in w["files"]]}

    async def pull(self, p: dict, name: str) -> dict:
        """A model brought onto a server that fetches its own (its translator's "manage.pull": an Ollama pulls from the registry it is set to use - an outside server unless it was pointed elsewhere). Answers when the server is done, which for a large model is long."""
        got = await providers.server_do(p, "pull", name, timeout=6 * 3600.0)
        await self._sync_server(p)
        return got

    async def remove(self, mid: str, p: dict, name: str, last: bool = False) -> dict:
        """One copy's files removed from a machine. The last copy is never removed unless last is said; a model an outside server keeps is removed through that server."""
        if len(self.copies(mid)) <= 1 and not last: return {"removed": False, "why": "this is the only copy: removing it is said separately"}
        if p.get("speaks"):   # kept by a server that is not a node: removed by that server's own act (its translator's "manage.remove"); what it frees it does not say
            await providers.server_do(p, "remove", name)
            await self._sync_server(p)
            return {"removed": True, "freed_gb": 0.0}
        if not await self.where(p, name): return {"removed": False, "why": f"""{p.get("name") or p["id"]} cannot say where its files are: a model an outside server keeps is removed by that server"""}
        got = await providers.machine(p, "POST", "/api/model/remove", {"model": name, "confirm": True}, timeout=120.0)   # the machine removes it as its program keeps it (an Ollama store: the manifest, and blobs no other model uses)
        await self._sync_one(p)
        return {"removed": bool(got.get("removed")), "freed_gb": round(got.get("freed_bytes", 0) / 1e9, 2)}

    async def rename(self, p: dict, name: str, to: str) -> dict:
        """The model on one machine named "to" from now on (its file, folder or Ollama tag renamed there, Magpie /api/model/rename). A server that keeps its own (an outside Ollama) is refused: it is renamed by that server."""
        if p.get("speaks"): raise providers.ProviderError(f"""{p.get("name") or p["id"]} keeps its own models: rename it there (Ollama: copy to the new name, then remove the old)""")
        got = await providers.machine(p, "POST", "/api/model/rename", {"model": name, "to": to}, timeout=30.0)
        await self._sync_one(p)
        return got

    async def unstore(self, p: dict, name: str) -> dict:
        """A model kept in a store on one machine (an Ollama store) made plain files there, where its program reads them directly (Magpie /api/model/unstore): Ollama is not needed for it from then on."""
        got = await providers.machine(p, "POST", "/api/model/unstore", {"model": name, "confirm": True}, timeout=1800.0)   # a move on one disk is instant; a blob another model shares is copied, which takes as long as the disk does
        await self._sync_one(p)
        return got

    async def info(self, p: dict, name: str) -> dict:
        """What a machine knows of one model: where its files are and, for a model whose header its program reads, what the header says (architecture, layers, context, parameters)."""
        out = {"where": await self.where(p, name) if not p.get("speaks") else {}}
        try: out["facts"] = await providers.machine(p, "GET", f"/api/model/facts?model={quote(name)}", timeout=20.0)
        except providers.ProviderError as e: out["facts_error"] = str(e)
        return out

    # --- Tests (the characterizer: Asio's measured side) ---

    PROMPT = "Write a short paragraph about how rivers shape valleys over long spans of time, then list three examples of famous river valleys."   # the same text every time, so runs compare

    async def test_model(self, p: dict, name: str, mid: str, rounds: int = 2) -> dict:
        """A model's prefill and decode speed and time to first token on one machine, from its own figures. Cold against warm: whether it was already loaded is asked first; the first round's whole time is kept as cold_s (not loaded before) or first_s (it was), the later rounds' as warm_s, and their difference as load_s when it started cold."""
        got, s, wall = [], f"""{mid}@{p["id"]}""", []
        cold, watts, wall_w = not any(x.get("model") == name for x in await self._running(p)), [], []
        async def sample():   # the machine's draw once a second while a warm round runs: its chip's sensors, and at the wall when it has an outlet meter
            while True:
                now = ((await providers.machine(p, "GET", "/node", timeout=10.0)).get("now") or {})
                if now.get("power_w"): watts.append(sum(now["power_w"].values()))
                if now.get("outlet_w") is not None: wall_w.append(now["outlet_w"])
                await asyncio.sleep(1.0)
        for i in range(rounds):
            t0 = time.time()
            watch = asyncio.create_task(sample()) if i == rounds - 1 and rounds > 1 else None
            try: out = await providers.run(p, "chat", {"model": name, "messages": [{"role": "user", "content": self.PROMPT}], "options": {"num_predict": 96}, "stream": False}, f"""characterize.{p["id"]}.{int(time.time())}.{i}""")
            finally:
                if watch: watch.cancel()
            wall.append(time.time() - t0)
            u = out.get("usage") or {}
            if i == 0 and rounds > 1: self.measure(s, "cold_s" if cold else "first_s", wall[0], "s (asked to answer, not loaded before: loading included)" if cold else "s (first run, it was loaded already)")
            else: got.append(u)
        if rounds > 1:
            warm = sorted(wall[1:])[len(wall[1:]) // 2]
            self.measure(s, "warm_s", warm, "s (the same request once loaded)")
            if cold: self.measure(s, "load_s", max(wall[0] - warm, 0.0), "s (cold minus warm: what starting it costs)")
            if watts and (u := got[-1] if got else {}).get("gen_n"):
                self.measure(s, "power_w_busy", sum(watts) / len(watts), "W (its own sensors, while answering)")
                self.measure(s, "joules_per_token", sum(watts) / len(watts) * wall[-1] / ((u.get("gen_n") or 0) + (u.get("prompt_n") or 0) or 1), "J per token read or written (its own sensors: the chip, not the outlet)")
            if wall_w and (u := got[-1] if got else {}).get("gen_n"):
                self.measure(s, "power_w_busy_wall", sum(wall_w) / len(wall_w), "W at the wall (its outlet meter, while answering)")
                self.measure(s, "joules_per_token_wall", sum(wall_w) / len(wall_w) * wall[-1] / ((u.get("gen_n") or 0) + (u.get("prompt_n") or 0) or 1), "J per token read or written, at the wall (the whole machine: what the electricity bill sees)")
        await self._loaded(p, name, s)
        for u in got:
            if u.get("gen_ms") and u.get("gen_n"): self.measure(s, "decode_tps", u["gen_n"] / u["gen_ms"] * 1000, "tokens/s")
            if u.get("prompt_ms") and u.get("prompt_n"): self.measure(s, "prefill_tps", u["prompt_n"] / u["prompt_ms"] * 1000, "tokens/s")
            if u.get("ttft_ms"): self.measure(s, "ttft_s", u["ttft_ms"] / 1000, "s")
        return {s: {k: v["measured"] for k, v in self.figures(s).get(s, {}).items()}}

    async def _running(self, p: dict) -> list:
        """The machine's programs that are up now, each with the model it holds (its own account, GET /node)."""
        return [x for x in (await providers.machine(p, "GET", "/node", timeout=10.0)).get("services", []) if x.get("status") == "up"]

    async def _loaded(self, p: dict, name: str, s: str):
        """What the model holds once loaded, read from the machine's own account of its running programs (measured there after loading; resident memory otherwise). The figure depends on the context size it was loaded with, which is kept in the source."""
        sv = next((x for x in (await providers.machine(p, "GET", "/node", timeout=10.0)).get("services", []) if x.get("model") == name), None)
        if not sv: return
        lease, how = sv.get("lease") or {}, f"""loaded with context {sv.get("ctx") or "default"}, cache {sv.get("kv") or "default"}"""
        self.measure(s, "ram_gb_loaded", lease["ram_gb"] if lease.get("measured") else sv.get("rss_gb") or 0, "GB", how)
        if lease.get("gpu_gb"): self.measure(s, "gpu_gb_loaded", lease["gpu_gb"], "GB", how)

    async def test_machine(self, p: dict) -> dict:
        """The machine's own speed test (processor, memory, the models place's disk), as measurements of its parts."""
        sp, g = await providers.machine(p, "POST", "/node/speed", timeout=300.0), p["id"]
        if not await self._running(p):   # at rest only when no program is up
            now = (await providers.machine(p, "GET", "/node", timeout=10.0)).get("now") or {}
            if now.get("power_w"): self.measure(f"{g}/cpu", "power_w_idle", round(sum(now["power_w"].values()), 1), "W (its own sensors, nothing loaded)")
            if now.get("outlet_w") is not None: self.measure(f"{g}/cpu", "power_w_idle_wall", now["outlet_w"], "W at the wall (its outlet meter, nothing loaded)")
        busy = (sp.get("during") or {}).get("jobs")   # work running there while it measured shares the processor and the memory bus: such a test reads low
        for k, v in sp.items():
            if k in ("sig", "t", "during") or not v: continue
            subj, unit = f"""{g}/{"ram" if k.startswith("mem") else "storage/models" if k.startswith("disk") else "cpu"}""", "GB/s" if "gb_s" in k else "MB/s"
            if busy: self.state(subj, k + "_busy", v, unit, f"""the machine's speed test while {busy} request(s) ran there (load {sp["during"].get("load1")} on {sp["during"].get("threads")} threads): not folded into the measured figure""")
            else: self.measure(subj, k, v, unit, "the machine's speed test")
        return sp

    def forget(self, grp: str = "") -> int:
        """Test results cleared - measured figures and speed tests taken while busy; what parts state of themselves stays: of one machine (its parts, its models there, its paths) or of every one. For figures taken before a change that made them wrong; the next test starts the mean again. Answers how many were cleared."""
        where, args = (" AND (subject LIKE ? OR subject LIKE ? OR subject LIKE ? OR subject LIKE ?)", (f"{grp}/%", f"%@{grp}", f"%~{grp}", f"{grp}~%")) if grp else ("", ())
        with self._db() as db:
            n = db.execute("DELETE FROM figures WHERE key LIKE '%\\_busy' ESCAPE '\\'" + where, args).rowcount + db.execute("UPDATE figures SET measured=NULL, n=0 WHERE measured IS NOT NULL" + where, args).rowcount
            db.execute("DELETE FROM figures WHERE measured IS NULL AND stated IS NULL")
        return n

    async def test_link(self, p: dict, mb: int = 32) -> dict:
        """The path between this portal and one machine, both ways, by writing and reading back a file of mb megabytes in its vault (one file, written over by the next test)."""
        data, rel, g = bytes(range(256)) * (mb * 4096), "_characterize/link.bin", p["id"]
        t0 = time.time()
        await providers.put(p, "vault", rel, data, overwrite=True)
        up = mb / (time.time() - t0)
        t0 = time.time()
        await providers.fetch(p, "vault", rel)
        down = mb / (time.time() - t0)
        lid = f"{PORTAL}~{g}"
        with self._db() as db: self._put(db, "parts", {"id": lid, "grp": PORTAL, "kind": "link", "name": f"""this portal ~ {p.get("name") or g}""", "attrs": {"a": PORTAL, "b": g}})
        self.measure(lid, "to_mb_s", up, "MB/s")
        self.measure(lid, "from_mb_s", down, "MB/s")
        trips = []
        for _ in range(10):   # the delay alone: small requests to its open /health
            t0 = time.time()
            await providers.machine(p, "GET", "/health", timeout=10.0)
            trips.append((time.time() - t0) * 1000)
        self.measure(lid, "rtt_ms", sorted(trips)[len(trips) // 2], "ms (median round trip)")
        return {"to_mb_s": round(up, 1), "from_mb_s": round(down, 1), "rtt_ms": round(sorted(trips)[len(trips) // 2], 2)}

    async def test_link_between(self, a: dict, b: dict, mb: int = 32) -> dict:
        """The path between two machines, both ways, measured by a itself (b makes a short-lived ticket, so neither holds the other's key). Kept as the link part "a~b": to_mb_s is a to b."""
        t = await providers.machine(b, "POST", "/node/linktest/ticket", timeout=10.0)
        got, lid = await providers.machine(a, "POST", "/node/linktest", {"url": b["url"], "ticket": t["ticket"], "mb": mb}, timeout=600.0), f"""{a["id"]}~{b["id"]}"""
        with self._db() as db: self._put(db, "parts", {"id": lid, "grp": a["id"], "kind": "link", "name": f"""{a.get("name") or a["id"]} ~ {b.get("name") or b["id"]}""", "attrs": {"a": a["id"], "b": b["id"]}})
        self.measure(lid, "to_mb_s", got["to_mb_s"], "MB/s")
        self.measure(lid, "from_mb_s", got["from_mb_s"], "MB/s")
        if got.get("rtt_ms") is not None: self.measure(lid, "rtt_ms", got["rtt_ms"], "ms (median round trip)")   # an older node does not measure it
        return got

    async def lanes(self, a: dict, b: dict) -> list:
        """Every way a can reach b: for each address of b, the address of a on the same network (from each machine's interfaces as it reports them now). [{"a_if", "a_addr", "b_if", "b_addr", "url"}]; the address in b's own url is one of them when it is on a shared network. An older node reports no interfaces: no lanes."""
        na, nb = await asyncio.gather(providers.machine(a, "GET", "/node", timeout=10.0), providers.machine(b, "GET", "/node", timeout=10.0))
        u, out = urllib.parse.urlsplit(b["url"]), []
        mine = [(i["name"], ipaddress.ip_interface(x)) for i in na.get("net") or [] if i.get("state") != "down" for x in i.get("addrs") or []]
        for i in [i for i in nb.get("net") or [] if i.get("state") != "down"]:
            for x in i.get("addrs") or []:
                there = ipaddress.ip_interface(x)
                if (src := next(((n, m) for n, m in mine if there.ip in m.network), None)): out.append({"a_if": src[0], "a_addr": str(src[1].ip), "b_if": i["name"], "b_addr": str(there.ip), "url": f"""{u.scheme}://{there.ip}:{u.port or (443 if u.scheme == "https" else 80)}"""})
        return out

    async def test_lanes(self, a: dict, b: dict, mb: int = 32) -> list:
        """Each lane from a to b measured on its own (a sends from its address on that network, to b's address there), kept as the link part "a~b@a_if-b_if". What b's url uses is the main path (test_link_between); this shows whether another network between the same two machines is faster, or which one is slow. A lane that fails is answered with its error."""
        out = []
        for ln in await self.lanes(a, b):
            lid = f"""{a["id"]}~{b["id"]}@{ln["a_if"]}-{ln["b_if"]}"""
            try:
                t = await providers.machine(b, "POST", "/node/linktest/ticket", timeout=10.0)
                got = await providers.machine(a, "POST", "/node/linktest", {"url": ln["url"], "ticket": t["ticket"], "mb": mb, "from": ln["a_addr"]}, timeout=600.0)
            except providers.ProviderError as e:
                out.append({**ln, "error": str(e)})
                continue
            with self._db() as db: self._put(db, "parts", {"id": lid, "grp": a["id"], "kind": "lane", "name": f"""{a.get("name") or a["id"]} {ln["a_if"]} ~ {b.get("name") or b["id"]} {ln["b_if"]}""", "attrs": {"a": a["id"], "b": b["id"], **ln}})
            for k, unit in (("to_mb_s", "MB/s"), ("from_mb_s", "MB/s"), ("rtt_ms", "ms (median round trip)")):
                if got.get(k) is not None: self.measure(lid, k, got[k], unit)
            out.append({**ln, **got})
        return out

    def others(self, p: dict) -> list:
        """The other machines a path test from p goes to: every provider that speaks the node contract, but p."""
        return [q for q in self.lib.list("provider") if not q.get("speaks") and q["id"] != p["id"]]

    async def characterize(self, p: dict, models: list, note=lambda s: None, among: list = None, system: bool = True) -> dict:
        """The tests in order: the machine, the path to it from this portal, the paths to the other machines and each lane to them (each network they share; only those in among, provider ids, when given), then each model named ([(name, id)]). Each result is kept as it comes, so a stop keeps what was done; a path a machine cannot test (an older node, one that is off) is noted and passed."""
        out = {}
        if system:   # system False: only the models (the machine and its paths were measured on their own)
            out["machine"] = await self.test_machine(p)
            note("machine tested")
            out["link"] = await self.test_link(p)
            note("path from this portal tested")
        for q in [q for q in self.others(p) if system and (among is None or q["id"] in among)]:
            try: out[f"""link~{q["id"]}"""] = await self.test_link_between(p, q)
            except providers.ProviderError as e: out[f"""link~{q["id"]}"""] = {"error": str(e)}
            try: out[f"""lanes~{q["id"]}"""] = await self.test_lanes(p, q)
            except providers.ProviderError as e: out[f"""lanes~{q["id"]}"""] = {"error": str(e)}   # either machine did not answer for its interfaces
            note(f"""path to {q.get("name") or q["id"]}: {"not tested" if "error" in out[f'link~{q["id"]}'] else "tested"}""")
        for name, mid in models:
            try: out[name] = await self.test_model(p, name, mid)
            except providers.ProviderError as e: out[name] = {"error": str(e)}
            note(f"{name} tested")
        return out

    # --- Parameter-Space Route Mapping & Optimization (Order of Known Routes, Zero Device-Kind Bias) ---

    def _route_score(self, r: dict, objective: str = "balanced") -> float:
        """Scores one reachable candidate route purely from measured performance (never by device kind/name).
        Uses blended bidirectional throughput (`0.65 * avg + 0.35 * min`) so an asymmetric 1000M link
        (e.g. 89 MB/s up, 1.1 MB/s return via a 10M default route) beats a symmetric 10M link (0.9 / 1.1 MB/s)
        rather than losing over 3 ms of RTT."""
        if not r.get("reachable"): return -1.0
        to_mb, fr_mb = float(r.get("to_mb_s") or 0.0), float(r.get("from_mb_s") or 0.0)
        if to_mb > 0 and fr_mb > 0:
            meas_mb = 0.65 * ((to_mb + fr_mb) / 2.0) + 0.35 * min(to_mb, fr_mb)
        else:
            meas_mb = to_mb or fr_mb
        eff_mb = meas_mb if meas_mb > 0 else (float(r.get("negotiated_mbit") or 0) / 8.0)
        rtt = max(0.05, float(r.get("rtt_ms") or 50.0))
        drop_pen = min(0.25, math.log1p(int(r.get("errors_drops") or 0)) * 0.01)
        if objective == "throughput":
            return eff_mb * (1.0 - drop_pen) - (rtt * 0.001)
        if objective == "latency":
            return (1000.0 / (1.0 + rtt)) * (1.0 - drop_pen) + math.log1p(eff_mb) * 0.5
        return (math.log1p(eff_mb) * 12.0) + (8.0 / (1.0 + rtt)) - (drop_pen * 10.0)

    def rank_routes(self, routes: list, objective: str = "balanced") -> list:
        """Returns candidate routes sorted purely by empirical parameter-space score (reachable first, highest score first)."""
        return sorted(routes, key=lambda r: (bool(r.get("reachable")), self._route_score(r, objective), float(r.get("negotiated_mbit") or 0)), reverse=True)

    async def _probe_route(self, base_p: dict, url: str, measure_bw: bool = False, mb: int = 4) -> dict:
        """Directly measures one candidate URL: reachability, median RTT (3 probes), and optional real vault MB/s throughput."""
        hdrs = {"Authorization": f"""Bearer {base_p["key"]}"""} if base_p.get("key") else {}
        rtts = []
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(connect=1.2, read=3.0, write=3.0, pool=1.2), trust_env=False, verify=providers.TLS) as c:
                for _ in range(3):
                    t0 = time.perf_counter()
                    r = await c.get(url.rstrip("/") + "/health", headers=hdrs)
                    if r.status_code != 200: return {"reachable": False}
                    rtts.append((time.perf_counter() - t0) * 1000.0)
        except Exception:
            return {"reachable": False}
        out = {"reachable": True, "rtt_ms": round(sorted(rtts)[len(rtts) // 2], 2)}
        if measure_bw and mb > 0:
            try:
                data = bytes(range(256)) * (mb * 4096)
                rel = f"_characterize/route_{abs(hash(url)) % 100000}.bin"
                t0 = time.perf_counter()
                async with httpx.AsyncClient(timeout=httpx.Timeout(connect=1.5, read=30.0, write=30.0, pool=1.5), trust_env=False, verify=providers.TLS) as c:
                    rw = await c.put(f"{url.rstrip('/')}/files/vault/{rel}?overwrite=1", content=data, headers=hdrs)
                    up = mb / max(time.perf_counter() - t0, 1e-4) if rw.status_code == 200 else 0.0
                    t1 = time.perf_counter()
                    rr = await c.get(f"{url.rstrip('/')}/files/vault/{rel}", headers=hdrs)
                    dn = mb / max(time.perf_counter() - t1, 1e-4) if rr.status_code == 200 else 0.0
                if up > 0: out["to_mb_s"] = round(up, 2)
                if dn > 0: out["from_mb_s"] = round(dn, 2)
            except Exception:
                pass
        return out

    async def map_portal_routes(self, provider_ids: list = None, measure_bw: bool = True, mb: int = 4, objective: str = "balanced", apply_live: bool = True) -> dict:
        """Builds the complete empirical route parameter space from Portal Server to every Magpie node.
        Inspects ALL interfaces (stated supported_max + negotiated speed) and measures ALL candidate routes
        in parallel without device-kind ordering, stores stated & measured figures in resources.db, and
        returns the performance-ordered list of known routes plus any stated-vs-actual hardware deficits."""
        ps = [p for p in self.lib.list("provider") if not p.get("speaks") and (not provider_ids or p["id"] in provider_ids)]
        all_nodes, by_provider, deficits, fails = {}, {}, [], []
        for p in ps:
            pid, pn, cur_url = p["id"], p.get("name") or p["id"], str(p.get("url") or "").rstrip("/")
            try:
                doc = await providers.machine(p, "GET", "/node", timeout=10.0)
                all_nodes[pid] = doc
            except Exception as e:
                fails.append({"pid": pid, "name": pn, "url": cur_url, "error": str(e)})
                continue
            sp_url = urllib.parse.urlsplit(cur_url)
            scheme, port = sp_url.scheme or "http", sp_url.port or (443 if sp_url.scheme == "https" else 80)
            net = doc.get("net")
            ifaces = net if isinstance(net, list) else ((net or {}).get("interfaces") or (net or {}).get("ifaces") or [])
            cands, seen_urls = [], set()
            for x in ifaces:
                nm = str(x.get("name") or "?")
                if x.get("state") == "down": continue
                neg = int(x.get("speed_mbit") or x.get("speed_mbps") or 0)
                supp = int(x.get("supported_max") or neg or 0)
                part = int(x.get("partner_max") or 0)
                errs = sum(int(x.get(k) or 0) for k in ("rx_errors", "tx_errors", "rx_dropped", "tx_dropped"))
                for a in (x.get("addrs") or []):
                    ip = str(a).split("/")[0].strip()
                    if not ip: continue
                    u = f"{scheme}://{ip}:{port}"
                    if u in seen_urls: continue
                    seen_urls.add(u)
                    cands.append({
                        "iface": nm, "kind": str(x.get("kind") or "other"), "ip": ip, "url": u,
                        "stated_mbit": supp, "negotiated_mbit": neg, "partner_mbit": part,
                        "default_route": bool(x.get("default_route")), "errors_drops": errs,
                        "nm_profile": x.get("nm_profile") or "", "nm_profile_speed": x.get("nm_profile_speed") or "",
                        "autoneg": x.get("autoneg") or "", "eee": x.get("eee") or "",
                    })
            if cur_url and cur_url not in seen_urls:
                cands.append({"iface": "configured", "kind": "configured", "ip": sp_url.hostname or "", "url": cur_url, "stated_mbit": 0, "negotiated_mbit": 0, "partner_mbit": 0, "default_route": False, "errors_drops": 0, "nm_profile": "", "nm_profile_speed": "", "autoneg": "", "eee": ""})

            probes = await asyncio.gather(*(self._probe_route(p, c["url"], measure_bw=measure_bw, mb=mb) for c in cands))
            measured_routes = []
            for c, prb in zip(cands, probes):
                row = {**c, **prb}
                row["score"] = round(self._route_score(row, objective), 3)
                measured_routes.append(row)
                rid_key = f"""{PORTAL}~{pid}@{c["iface"]}-{c["ip"]}"""
                with self._db() as db:
                    self._put(db, "parts", {"id": rid_key, "grp": PORTAL, "kind": "route", "name": f"""{pn} {c["iface"]} ({c["ip"]})""", "attrs": row})
                if c["stated_mbit"]: self.state(rid_key, "stated_mb_s", round(c["stated_mbit"] / 8.0, 2), "MB/s", "hardware capability")
                if c["negotiated_mbit"]: self.state(rid_key, "negotiated_mb_s", round(c["negotiated_mbit"] / 8.0, 2), "MB/s", "driver link")
                if prb.get("reachable"):
                    self.measure(rid_key, "rtt_ms", prb["rtt_ms"], "ms", "route probe")
                    if prb.get("to_mb_s"): self.measure(rid_key, "to_mb_s", prb["to_mb_s"], "MB/s", "route probe")
                    if prb.get("from_mb_s"): self.measure(rid_key, "from_mb_s", prb["from_mb_s"], "MB/s", "route probe")

            ordered = self.rank_routes(measured_routes, objective=objective)
            ordered_urls = [r["url"] for r in ordered if r.get("reachable")]
            if apply_live and ordered_urls:
                providers.set_routes(pid, ordered_urls)
            best = ordered[0] if (ordered and ordered[0].get("reachable")) else None
            best_eff_mb = (min(best.get("to_mb_s") or 0, best.get("from_mb_s") or 0) or (best.get("to_mb_s") or best.get("from_mb_s") or (float(best.get("negotiated_mbit") or 0) / 8.0))) if best else 0.0

            for r in measured_routes:
                to_m, fr_m = float(r.get("to_mb_s") or 0), float(r.get("from_mb_s") or 0)
                if to_m > 10.0 and 0 < fr_m < to_m * 0.2:
                    deficits.append({
                        "pid": pid, "name": pn, "iface": r["iface"], "ip": r["ip"],
                        "stated_mbit": r["stated_mbit"], "negotiated_mbit": r["negotiated_mbit"], "partner_mbit": r["partner_mbit"],
                        "cause": f"asymmetric return path ({to_m:.1f} MB/s up vs {fr_m:.1f} MB/s down — return traffic is exiting via a 10M/100M default route NIC; raise metric or unplug slow NIC)",
                        "bypassed": False, "active_route": r["url"], "software_fixable": False, "fix_how": "",
                    })
                if r["stated_mbit"] >= 1000 and 0 < r["negotiated_mbit"] < r["stated_mbit"] * 0.5:
                    bypassed = bool(best and best["url"] != r["url"] and best_eff_mb >= 50.0)
                    cause = "partner/cable advertised cap" if (r["partner_mbit"] and r["partner_mbit"] <= r["negotiated_mbit"]) else ("NM profile cap" if r["nm_profile_speed"] else "negotiation/driver")
                    deficits.append({
                        "pid": pid, "name": pn, "iface": r["iface"], "ip": r["ip"],
                        "stated_mbit": r["stated_mbit"], "negotiated_mbit": r["negotiated_mbit"], "partner_mbit": r["partner_mbit"],
                        "cause": cause, "bypassed": bypassed,
                        "active_route": f"""{best["iface"]} ({best["url"]})""" if best else cur_url,
                        "software_fixable": bool(r["nm_profile_speed"] or r["autoneg"] == "off" or str(r["eee"]).startswith("enabled")),
                        "fix_how": "profile_auto" if r["nm_profile_speed"] else ("eee_off" if str(r["eee"]).startswith("enabled") else "autoneg"),
                    })

            by_provider[pid] = {
                "pid": pid, "name": pn, "current_url": cur_url,
                "ordered_urls": ordered_urls, "best": best,
                "would_change": bool(ordered_urls and ordered_urls[0] != cur_url),
                "routes": ordered,
            }
        return {"nodes": all_nodes, "providers": by_provider, "deficits": deficits, "fails": fails, "objective": objective}

    def apply_ordered_routes(self, route_map: dict, user: str = "") -> list:
        """Commits measured ordered route lists into provider records (url = best route, routes = full ordered failover list)."""
        changed = []
        for pid, info in (route_map.get("providers") or {}).items():
            urls = info.get("ordered_urls") or []
            if not urls or not self.lib.has("provider", pid): continue
            p = self.lib.get("provider", pid)
            if p.get("url") != urls[0] or list(p.get("routes") or []) != urls:
                self.lib.save("provider", {**p, "url": urls[0], "routes": urls}, by=user)
                providers.set_routes(pid, urls)
                providers.forget(pid)
                changed.append(f"""{info["name"]}: active route -> {urls[0]} (ordered failover list: {len(urls)} known route(s))""")
        return changed

    def record_runtime_observation(self, pid: str, model_name: str, obs: dict) -> str:
        """Folds live engine measurements straight into resources.db so fit.py and placement derive limits from tested reality."""
        mid = ""
        with self._db() as db:
            r = db.execute("SELECT model FROM copies WHERE grp=? AND name=?", (pid, model_name)).fetchone()
            if r: mid = r[0]
        if not mid: mid = f"""{model_name.replace("-", "_")}-0"""
        subj = f"{mid}@{pid}"
        units = {"decode_tps": "tokens/s", "prefill_tps": "tokens/s", "ram_gb_loaded": "GB", "gpu_gb_loaded": "GB", "kv_gb_loaded": "GB", "kv_ratio": "x", "warm_s": "s", "load_s": "s", "kv_restore_ms": "ms", "clone_ms": "ms"}
        for k, v in (obs or {}).items():
            if k in units and v is not None and float(v) > 0:
                self.measure(subj, k, float(v), units[k], "live_calibration")
        return subj
