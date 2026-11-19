"""catalog.py - models that exist outside, as facts to choose from (D-13 in claude/data/decisions.md): what a hub lists, each file's size and checksum, how it would fit and run on each machine, and a general capability scale fitted here from public benchmark results.
Nothing here contacts anything: callers fetch through a machine's web_fetch (the node does the outside contact, D-02) and hand the text in. Every fetched text is kept as a dated snapshot, so a choice can be traced to what was read and when, and read again offline.
Sources are data: a hub with the Hugging Face API shape is another base address; the benchmark scale is any table of (model, benchmark, score) rows.
The scale is fitted the way Epoch AI's Capabilities Index is in spirit (a capability per model and a difficulty and slope per benchmark, scores on a logistic curve) but by a small local fit, so its numbers are its own: shown as standard deviations from the mean model, never as Epoch's published ECI values."""
import re, csv, io, json, math, time
from pathlib import Path
from urllib.parse import quote

DIR = Path("./data/_tools/aviary/catalog")   # set by Aviary to its own data folder
HF = "https://huggingface.co"
_QUANT = re.compile(r"(?i)(?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?|NVFP4))(?=[-_.]|$)")
_SHARD = re.compile(r"-\d{5}-of-(\d{5})(?=\.gguf$)")

# --- Addresses ---

def search_url(q: str, limit: int = 12, base: str = HF) -> str: return f"{base}/api/models?search={quote(q)}&filter=gguf&sort=downloads&direction=-1&limit={int(limit)}"
def detail_url(mid: str, base: str = HF) -> str: return f"{base}/api/models/{mid}?blobs=true"
def file_url(mid: str, name: str, base: str = HF) -> str: return f"{base}/{mid}/resolve/main/{quote(name)}"
def page_url(mid: str, base: str = HF) -> str: return f"{base}/{mid}"

# --- Snapshots ---

def keep(source: str, name: str, text: str) -> Path:
    """A fetched text kept under <DIR>/<source>/<time>-<name>; nothing is replaced."""
    p = DIR / source / f"""{time.strftime("%Y%m%d-%H%M%S")}-{re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:120]}"""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p

def latest(source: str, name: str = "") -> tuple:
    """(text, its file) of the newest snapshot of a source (and name), or ("", None)."""
    hits = sorted((DIR / source).glob(f"*-{name}*" if name else "*")) if (DIR / source).exists() else []
    return (hits[-1].read_text(), hits[-1]) if hits else ("", None)

# --- Hub facts ---

def _tagged(tags: list, prefix: str) -> str: return next((t.split(":")[-1] for t in tags if t.startswith(prefix)), "")

def parse_search(text: str) -> list:
    """[{id, downloads, likes, license, base, gated}] from a hub's model search answer."""
    return [{"id": m["id"], "downloads": m.get("downloads", 0), "likes": m.get("likes", 0), "license": _tagged(m.get("tags", []), "license:"), "base": _tagged(m.get("tags", []), "base_model:"), "gated": bool(m.get("gated"))} for m in json.loads(text)]

def quant_of(name: str) -> str: return (m.group(1).upper() if (m := _QUANT.search(Path(name).stem)) else "?")

def parse_detail(text: str) -> dict:
    """One model's facts: parameters, architecture, context, license, base model, and its GGUF files - split files joined into one entry (first part's name, summed size, every part's path), vision projectors marked."""
    d = json.loads(text)
    g, tags, files = d.get("gguf") or {}, d.get("tags", []), {}
    for s in d.get("siblings", []):
        n = s["rfilename"]
        if not n.endswith(".gguf"): continue
        key = _SHARD.sub("", n)
        f = files.setdefault(key, {"name": n, "quant": quant_of(key), "bytes": 0, "sha256": [], "parts": 0, "paths": [], "projector": "mmproj" in n.lower()})
        f["name"], f["bytes"], f["parts"] = min(f["name"], n), f["bytes"] + (s.get("size") or 0), f["parts"] + 1
        f["sha256"].append((s.get("lfs") or {}).get("sha256", ""))
        f["paths"] = sorted(f["paths"] + [n])   # every part's path in the repository: a split model is downloaded part by part, side by side
    return {"id": d["id"], "params": g.get("total") or 0, "arch": g.get("architecture", ""), "ctx": g.get("context_length") or 0, "license": (d.get("cardData") or {}).get("license") or _tagged(tags, "license:"), "base": _tagged(tags, "base_model:"), "gated": bool(d.get("gated")), "downloads": d.get("downloads", 0), "files": sorted(files.values(), key=lambda f: f["bytes"])}

def bits_per_weight(f: dict, params: int) -> float: return round(f["bytes"] * 8 / params, 2) if params else 0.0

# --- Fit on a machine (estimates; a machine's own /plan is exact once the file is there) ---

def fit(file_bytes: int, ram_gb: float, rate_bytes_s: float, reserve_gb: float = 4.0, kv_gb: float = 1.5) -> dict:
    """Whether a file would fit in a machine's memory beside its system (reserve_gb) with a working context (kv_gb), and its decode speed from the machine's effective rate. A mixture-of-experts file reads less per token than its size: this counts the whole file, so it understates their speed."""
    need = file_bytes / 1e9 + kv_gb
    return {"need_gb": round(need, 1), "fits": bool(ram_gb) and need <= ram_gb - reserve_gb, "tps": round(rate_bytes_s / file_bytes, 1) if rate_bytes_s and file_bytes else None}

# --- General capability scale, fitted here from public benchmark results ---

def bench_rows(text: str) -> list:
    """[(model, benchmark, score 0..1)] from a table with columns model (or Model), benchmark and performance."""
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        try: y = float(r.get("performance") or "")
        except ValueError: continue
        if 0.0 <= y <= 1.0 and (m := r.get("model") or r.get("Model")) and r.get("benchmark"): rows.append((m.strip(), r["benchmark"].strip(), y))
    return rows

def fit_scale(rows: list, rounds: int = 200, lr: float = 0.05) -> dict:
    """{model: capability} by a logistic fit: score = 1 / (1 + exp(-slope_b * (capability_m - difficulty_b))), fitted by gradient steps; capabilities are then shown as standard deviations from the mean model. Models with fewer than 2 results are left out (one score cannot place a model)."""
    count = {}
    for m, _, _ in rows: count[m] = count.get(m, 0) + 1
    rows = [r for r in rows if count[r[0]] >= 2]
    c, d, a = {r[0]: 0.0 for r in rows}, {r[1]: 0.0 for r in rows}, {r[1]: 1.0 for r in rows}
    for _ in range(rounds):
        for m, b, y in rows:
            z = a[b] * (c[m] - d[b])
            g = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))) - y
            c[m], d[b], a[b] = c[m] - lr * g * a[b], d[b] + lr * g * a[b], min(5.0, max(0.2, a[b] - lr * g * (c[m] - d[b])))
        mean = sum(c.values()) / len(c)
        c = {m: v - mean for m, v in c.items()}
    sd = math.sqrt(sum(v * v for v in c.values()) / len(c)) or 1.0
    return {m: round(v / sd, 2) for m, v in c.items()}

def _norm(s: str) -> str: return re.sub(r"[^a-z0-9.]", "", s.lower().split("/")[-1])

def scale_of(names: list, scale: dict) -> tuple:
    """(score, the scale's own name for it) for the first of names (a base model, the repository id) that the scale holds under the same name, letters and digits compared; (None, "") when none does. No fuzzy matching: a near name is a different model."""
    by = {_norm(k): k for k in scale}
    return next(((scale[by[_norm(n)]], by[_norm(n)]) for n in names if n and _norm(n) in by), (None, ""))
