"""library.py - every collection Aviary keeps is the same thing: JSON objects of a kind (pipeline, bindings, provider, prompt, ...), each one file named by its id.
Two places per kind: shipped (comes with a tool or module, never written here) and mine (the data folder). An object in mine with a shipped id replaces it; removing mine brings the shipped one back.
Saving keeps the version it replaces under history/, numbered. Nothing here knows what any kind means.
Reading is asked for many times in every turn and redraw, so what was read is kept, and checked against the disk by time and size only: a file changed, added or taken away by hand counts at the next look. Every caller gets objects of its own, free to change."""
import os, json, time, shutil, marshal
from pathlib import Path

class Library:
    def __init__(self, mine: Path, shipped: list = ()):
        self.mine, self.shipped = Path(mine), [Path(p) for p in shipped]   # shipped: folders that each hold <kind>/<id>.json; a later folder wins over an earlier one
        self._read, self._dirs, self._made = {}, {}, {}   # file -> (its time and size, content); kind -> (its folders' times, id -> file); what derived() made

    @staticmethod
    def _time(path) -> tuple:
        try: return ((s := os.stat(path)).st_mtime_ns, s.st_size)
        except FileNotFoundError: return ()

    def _json(self, f):
        """A file's content, read again only when the file changed."""
        now, had = self._time(f), self._read.get(str(f))
        if not now: self._read.pop(str(f), None)
        if not had or had[0] != now: had = self._read[str(f)] = (now, marshal.dumps(json.loads(Path(f).read_text(encoding="utf-8"))))
        return marshal.loads(had[1])   # a fresh copy, at a fraction of what reading the text again costs

    def derived(self, kind: str, name: str, make):
        """make() - something worked out from every object of a kind, not to be changed by its readers - kept until one of them changes."""
        now = tuple((i, self._time(f)) for i, f in self._files(kind).items())
        if (had := self._made.get((kind, name))) is None or had[0] != now: had = self._made[(kind, name)] = (now, make())
        return had[1]

    def retired(self, kind: str) -> set: return {i for root in self.shipped if self._time(root / "retired.json") for i in self._json(root / "retired.json").get(kind, [])}   # a shipped folder's retired.json {kind: [ids]}: shipped objects it no longer has, ignored if an older copy of the folder still holds them
    def _files(self, kind: str) -> dict:
        roots = (*self.shipped, self.mine)
        now, had = tuple(self._time(f"{root}/{kind}")[:1] + self._time(f"{root}/retired.json") for root in roots), self._dirs.get(kind)   # a folder's own time changes with every file added, taken away or replaced in it
        if not had or had[0] != now:
            old = self.retired(kind)
            had = self._dirs[kind] = (now, {f.stem: f for root in roots for f in sorted((root / kind).glob("*.json")) if root == self.mine or f.stem not in old})
        return had[1]
    def stale(self) -> list: return [f for root in self.shipped for k in self.kinds() for f in (root / k).glob("*.json") if f.stem in self.retired(k)]   # retired files still on disk, to be deleted by hand
    def kinds(self) -> list: return sorted({d.name for root in (*self.shipped, self.mine) if root.exists() for d in root.iterdir() if d.is_dir() and d.name != "history"})
    def origin(self, kind: str, oid: str) -> str: return "mine" if (self.mine / kind / f"{oid}.json").exists() else "shipped"
    def has(self, kind: str, oid: str) -> bool: return oid in self._files(kind)
    def get(self, kind: str, oid: str) -> dict: return {"id": oid, **self._json(self._files(kind)[oid])}
    def list(self, kind: str, tag: str = "") -> list: return [o for o in (self.get(kind, i) for i in self._files(kind)) if not tag or tag in o.get("tags", [])]

    def versions(self, kind: str, oid: str) -> list: return sorted(int(f.stem) for f in (self.mine / "history" / kind / oid).glob("*.json"))
    def version(self, kind: str, oid: str, n: int) -> dict: return json.loads((self.mine / "history" / kind / oid / f"{n}.json").read_text())

    def save(self, kind: str, obj: dict, by: str = "") -> dict:
        """Writes the object to mine. What it replaces there is kept as the next numbered version first."""
        f, hist = self.mine / kind / f"""{obj["id"]}.json""", self.mine / "history" / kind / obj["id"]
        f.parent.mkdir(parents=True, exist_ok=True)
        if f.exists():
            hist.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, hist / f"""{max(self.versions(kind, obj["id"]), default=0) + 1}.json""")
        f.write_text(json.dumps({**obj, "modified": time.time(), "by": by}, indent=1, ensure_ascii=False), encoding="utf-8")
        self._dirs.pop(kind, None); self._read.pop(str(f), None)
        return self.get(kind, obj["id"])

    def remove(self, kind: str, oid: str):
        """Removes mine (kept as a version); a shipped object of that id is in use again."""
        f, hist = self.mine / kind / f"{oid}.json", self.mine / "history" / kind / oid
        hist.mkdir(parents=True, exist_ok=True)
        f.replace(hist / f"{max(self.versions(kind, oid), default=0) + 1}.json")
        self._dirs.pop(kind, None)
