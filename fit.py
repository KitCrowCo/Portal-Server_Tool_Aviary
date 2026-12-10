"""fit.py - Portal-side fit solver (Aviary is the brain; Magpie is the hands/informant).
Computes how any model fits on any Magpie node using 1 lightweight GET /node snapshot + model structural facts from Aviary.resources (no bespoke per-engine /plan RPCs required).

Supports three execution strategies generically:
1. nvme_stream (Colibri-style MoE streaming): resident dense weights + bounded hot-expert RAM cache + KV cache, rather than comparing 500 GB disk size against 32 GB RAM.
2. vram_ram_split (llama.cpp-style resident weights): splits layers across VRAM/GTT and System RAM (ngl) under Hard Floors (per-slot context floor, never kicking layers off GPU just to cram slots) + weighted cost function.
3. non_llm (embeddings, speech, image, etc.): simple resident RAM check.

Returns both a human-readable fit verdict (yes / wait / yes_if / no, exact holders to stop/wait/release) and a concrete `override` dict (`portal_plan: True`, `num_ctx`, `parallel`, `ngl`, `kv_cache_type`, `strategy`) that Magpie enacts directly."""
import math, time
from . import providers

GB = 1e9
KV_FACTOR = {"f16": 1.0, "bf16": 1.0, "q8_0": 0.53125, "q5_1": 0.375, "q5_0": 0.34375, "q4_1": 0.3125, "q4_0": 0.28125}
KV_PENALTY = {"f16": 0.0, "bf16": 0.0, "q8_0": 0.01, "q5_1": 0.03, "q5_0": 0.04, "q4_1": 0.06, "q4_0": 0.08}
KV_ORDER = ("q8_0", "f16", "q4_0")
DEFAULT_CTX_PER_SLOT = 32768
NODE_CACHE_S = 2.0
_NODE_CACHE: dict = {}   # provider_id -> (monotonic_t, node_doc)


async def node_snapshot(p: dict, fresh: bool = False) -> dict:
    """Fetches GET /node once per provider (briefly cached during placement/UI sweeps). Returns {} for foreign/translated providers."""
    if p.get("speaks"): return {}
    now = time.monotonic()
    if not fresh and (hit := _NODE_CACHE.get(p["id"])) and now - hit[0] < NODE_CACHE_S:
        return hit[1]
    doc = await providers.machine(p, "GET", "/node", timeout=10.0)
    _NODE_CACHE[p["id"]] = (now, doc)
    return doc


def node_state(doc: dict) -> dict:
    """Extracts physical hardware ceilings, active engines, and exact reclaimable RAM tiers from GET /node."""
    hw = doc.get("hardware") or {}
    now = doc.get("now") or {}
    bgt = doc.get("budget") or {}
    svcs = doc.get("services") or []
    leases = bgt.get("leases") or {}

    ram_total = float(bgt.get("ram_total_gb") or hw.get("ram_gb") or 0.0)
    ram_avail = float(bgt.get("ram_avail_gb") if bgt.get("ram_avail_gb") is not None else now.get("ram_avail_gb") or 0.0)
    reserve = float(bgt.get("reserve_gb") or 2.5)

    # GPU ceiling: prefer Magpie's empirically probed driver heap (llama-server --list-devices) when reported,
    # falling back to sysfs VRAM/GTT. Derive `integrated` empirically when GTT >> VRAM as well as from flag.
    gpus = [g for g in (hw.get("gpus") or []) if isinstance(g, dict)]
    vram_gb = sum(float(g.get("vram_gb") or 0.0) for g in gpus)
    gtt_gb = sum(float(g.get("gtt_gb") or 0.0) for g in gpus)
    integrated = any(g.get("integrated") for g in gpus) or (gtt_gb > max(vram_gb * 2.0, 4.0) and gtt_gb >= ram_total * 0.4)
    llama_ad = (doc.get("adapters") or {}).get("llama") or {}
    probed_gpu = float(llama_ad.get("probed_gpu_gb") or 0.0)
    if probed_gpu > 0:
        gpu_total = min(probed_gpu, max(0.0, ram_total - reserve + vram_gb)) if integrated else probed_gpu
    else:
        gpu_total = min(vram_gb + gtt_gb, max(0.0, ram_total - reserve + vram_gb)) if integrated else vram_gb
    feats = llama_ad.get("features") or {}
    speed_doc = doc.get("speed") or {}

    # Classify current memory holders into idle-stoppable, busy-waitable, and kept/focused
    svc_by_name = {s.get("name"): s for s in svcs}
    holders, idle_gb, busy_gb, kept_gb = [], 0.0, 0.0, 0.0
    idle_names, busy_names, kept_names = [], [], []
    running_models = {}

    for s in svcs:
        if s.get("status") == "up" and s.get("model"):
            running_models[s["model"]] = s

    for sname, l in leases.items():
        gb = float(l.get("ram_gb") or 0.0)
        if gb <= 0: continue
        sv = svc_by_name.get(sname) or {}
        active = bool(sv.get("active"))
        kept = bool(l.get("keep") or l.get("stay"))
        holders.append({"service": sname, "ram_gb": round(gb, 2), "active": active, "kept": kept, "model": sv.get("model") or ""})
        if kept:
            kept_gb += gb; kept_names.append(f"{sname} ({gb:.1f} GB)")
        elif active:
            busy_gb += gb; busy_names.append(f"{sname} ({gb:.1f} GB)")
        else:
            idle_gb += gb; idle_names.append(f"{sname} ({gb:.1f} GB)")

    free_now = round(max(0.0, ram_avail - reserve), 2)
    free_idle = round(min(max(0.0, ram_total - reserve), free_now + idle_gb), 2)
    free_wait = round(min(max(0.0, ram_total - reserve), free_idle + busy_gb), 2)
    free_alone = round(min(max(0.0, ram_total - reserve), free_wait + kept_gb), 2)

    active_mods = {m.get("name") for m in (doc.get("modules") or []) if m.get("state") == "active"}
    return {
        "ram_total_gb": round(ram_total, 2),
        "ram_avail_gb": round(ram_avail, 2),
        "reserve_gb": round(reserve, 2),
        "gpu_total_gb": round(gpu_total, 2),
        "vram_gb": round(vram_gb, 2),
        "gtt_gb": round(gtt_gb, 2),
        "integrated": integrated,
        "free_gb": free_now,
        "free_if_idle_stopped_gb": free_idle,
        "free_if_wait_gb": free_wait,
        "free_if_alone_gb": free_alone,
        "holders": holders,
        "idle_names": idle_names,
        "busy_names": busy_names,
        "kept_names": kept_names,
        "running_models": running_models,
        "active_modules": active_mods,
        "features": feats,
        "mem_gb_s": float(speed_doc.get("mem_gb_s") or 0.0),
        "disk_gb_s": float(speed_doc.get("disk_read_gb_s") or 0.0),
        "probed_gpu_gb": round(probed_gpu, 2),
    }


def _model_facts(resources, pid: str, model_name: str, asset: dict = None) -> dict:
    """Combines stored GGUF header facts, real copy sizes, and empirical measured figures from Aviary.resources with live /models entry."""
    asset = asset or {}
    size = int(asset.get("size") or 0)
    mm_size = int(asset.get("mmproj_size") or 0)
    facts = dict(asset.get("facts") or asset.get("meta") or {})
    measured, mid = {}, ""
    if resources is not None:
        try:
            for m in resources.models():
                cp = next((c for c in (m.get("copies") or []) if c["grp"] == pid and c["name"] == model_name), None)
                if cp:
                    mid = m["id"]
                    size = size or int(cp.get("size") or m.get("size") or 0)
                    facts = {**(m.get("facts") or {}), **facts}
                    break
            if mid:
                measured = (resources.figures(f"{mid}@{pid}") or {}).get(f"{mid}@{pid}") or {}
        except Exception:
            pass
    return {
        "id": mid,
        "name": model_name,
        "size": size,
        "size_gb": round(size / GB, 2) if size else 0.0,
        "mmproj_gb": round(mm_size / GB, 2) if mm_size else 0.0,
        "adapter": asset.get("adapter") or "",
        "format": asset.get("format") or "",
        "capabilities": list(asset.get("capabilities") or facts.get("capabilities") or []),
        "facts": facts,
        "measured": measured,
    }


def _is_nvme_stream(m: dict, ns: dict) -> bool:
    """True when this model runs via Colibri-style NVMe expert streaming rather than loading 100% of weights into RAM."""
    if m["adapter"] == "colibri" or m["format"] == "colibri": return True
    if "colibri" in ns["active_modules"] and m["size_gb"] > max(ns["ram_total_gb"], 16.0) and ("chat" in m["capabilities"] or not m["capabilities"]):
        return True
    return False


def _solve_nvme_stream(m: dict, ns: dict, want: dict, alone: bool) -> dict:
    """Models Colibri-style NVMe expert streaming: resident dense weights + hot-expert RAM cache + KV."""
    fx = m["facts"]
    o = want.get("options") if isinstance(want.get("options"), dict) else {}
    ctx_each = int(o.get("num_ctx") or want.get("num_ctx") or 16384)
    slots = max(1, int(o.get("parallel") or want.get("parallel") or 2))
    # Dense resident weights: explicit fact if known, else ~18 GB for 500B-class MoE or proportional active share
    if fx.get("dense_gb"):
        dense_gb = float(fx["dense_gb"])
    elif m["size_gb"] >= 400:
        dense_gb = 18.0
    elif fx.get("experts") and fx.get("experts_used"):
        dense_gb = round(max(4.0, m["size_gb"] * (float(fx["experts_used"]) / float(fx["experts"])) * 1.4), 2)
    else:
        dense_gb = round(min(18.0, max(4.0, m["size_gb"] * 0.05)), 2)

    kvt = float(fx.get("kv_bytes_per_token_f16") or 32768)
    kv_gb = round((kvt * KV_FACTOR["q8_0"] * ctx_each * slots) / GB, 2)
    min_cache_gb = 2.0
    min_need_gb = round(dense_gb + kv_gb + min_cache_gb + 1.0, 2)

    cap_gb = ns["free_if_alone_gb"] if alone else ns["free_if_idle_stopped_gb"]
    hot_cache_gb = round(max(min_cache_gb, min(16.0, cap_gb - dense_gb - kv_gb - 1.0)), 2) if cap_gb > min_need_gb else min_cache_gb
    need_gb = round(dense_gb + kv_gb + hot_cache_gb + 1.0, 2) if cap_gb > min_need_gb else min_need_gb

    return {
        "strategy": "nvme_stream",
        "need_gb": min_need_gb,
        "target_ram_gb": need_gb,
        "gpu_gb": 0.0,
        "ctx_each": ctx_each,
        "slots": slots,
        "ngl": 0,
        "kv": "q8_0",
        "parts": {"dense weights (resident)": dense_gb, "hot expert RAM cache (NVMe-streamed)": hot_cache_gb, f"KV cache q8_0 ({ctx_each * slots} tok)": kv_gb, "runtime overhead": 1.0},
        "choices": [],
        "loads_as": f"NVMe-streamed MoE ({slots} slot(s), {ctx_each} tok/slot; ~{dense_gb:.1f} GB dense + {hot_cache_gb:.1f} GB hot-expert cache in RAM, rest streamed from SSD)",
        "override": {"portal_plan": True, "strategy": "nvme_stream", "ram_gb": need_gb, "num_ctx": ctx_each, "portal_total_ctx": ctx_each * slots, "parallel": slots},
    }


def _solve_vram_ram_split(m: dict, ns: dict, want: dict, cap_ram_gb: float) -> dict:
    """Solves VRAM/GTT vs System RAM layer split (ngl), KV precision, and concurrent slots under Hard Floors -> Cost Function."""
    fx = m["facts"]
    o = want.get("options") if isinstance(want.get("options"), dict) else {}
    L = int(fx.get("block_count") or 48)
    kvt = float(fx.get("kv_bytes_per_token_f16") or 32768)
    trained = int(fx.get("context_length") or 131072)
    weights_gb = (m["size_gb"] or 4.0) + float(m.get("mmproj_gb") or 0.0)
    kv_ratio = float(((m.get("measured") or {}).get("kv_ratio") or {}).get("best") or 1.0)

    is_decide = (want.get("_capability") == "decide")
    asked_ctx = int(o.get("num_ctx") or want.get("num_ctx") or 0)
    ctx_each = min(trained, asked_ctx or (4096 if is_decide else DEFAULT_CTX_PER_SLOT))
    asked_slots = int(o.get("parallel") or want.get("parallel") or (1 if is_decide else 0))
    max_slots = 1 if is_decide else (asked_slots if asked_slots > 0 else 8)
    asked_kv = o.get("kv_cache_type") or want.get("kv_cache_type") or ""

    gpu_budget = max(0.0, ns["gpu_total_gb"] * 0.92)
    host_budget = max(0.0, cap_ram_gb)
    vram_gb = ns["vram_gb"] * 0.92
    integrated = ns["integrated"]
    wl = weights_gb / (L + 1)

    def mem_for(slots: int, kv: str, ng: int):
        ctx_tot = ctx_each * slots
        kv_gb = (kvt * KV_FACTOR[kv] * kv_ratio * ctx_tot) / GB
        lay = wl + kv_gb / L
        b = min(ng, L)
        comp = 0.9 + 0.002 * (ctx_tot / 1024.0)
        gpu_gb = (comp if ng > 0 else 0.0) + b * lay + (wl if ng > L else 0.0)
        host_gb = 0.5 + (L - b) * lay + (0.0 if ng > L else wl)
        # On unified APUs, GPU GTT allocations consume system RAM too (VRAM carve-out is already excluded from MemTotal)
        ram_gb = host_gb + max(0.0, gpu_gb - vram_gb) if integrated else host_gb
        return round(gpu_gb, 2), round(host_gb, 2), round(ram_gb, 2), round(kv_gb, 2)

    def best_for_slots(slots: int, kvs):
        best = None
        for kv in kvs:
            # Find highest ngl that fits gpu_budget and host_budget
            for ng in range(L + 1, -1, -1):
                g, h, r, kvg = mem_for(slots, kv, ng)
                if g <= gpu_budget and r <= host_budget:
                    b = min(ng, L)
                    speed_cost = 1.0 - (L / max(b + (L - b) * 5.0, 1e-9))
                    qual_cost = KV_PENALTY[kv] * 4.0
                    sc = 0.55 * speed_cost + 0.45 * qual_cost
                    cand = (sc, -ng, kv, ng, g, h, r, kvg)
                    if best is None or cand < best:
                        best = cand
                    break
        return best

    kvs = (asked_kv,) if asked_kv in KV_FACTOR else KV_ORDER
    base1 = best_for_slots(1, kvs)
    if base1 is None:
        # Even 1 slot at ctx_each doesn't fit cap_ram_gb — return minimum 1-slot CPU+GPU estimate for shortfall reporting
        g, h, r, kvg = mem_for(1, "q8_0", 0)
        return {
            "strategy": "vram_ram_split",
            "fits_cap": False,
            "need_gb": r,
            "gpu_gb": g,
            "ctx_each": ctx_each,
            "slots": 1,
            "ngl": 0,
            "kv": "q8_0",
            "parts": {"weights": weights_gb, f"KV q8_0 ({ctx_each} tok)": kvg, "overhead": round(max(0.0, r - weights_gb - kvg), 2)},
            "choices": [],
            "loads_as": f"1 slot, {ctx_each} tok/slot needs ~{r:.1f} GB RAM (weights {weights_gb:.1f} GB + KV {kvg:.1f} GB)",
            "override": {"portal_plan": True, "strategy": "vram_ram_split", "num_ctx": ctx_each, "portal_total_ctx": ctx_each, "parallel": 1, "ngl": 0, "kv_cache_type": "q8_0"},
        }

    base_ngl = base1[3]
    chosen_slots, chosen = 1, base1
    if asked_slots > 1:
        for s in range(asked_slots, 0, -1):
            c_req = best_for_slots(s, kvs)
            if c_req and c_req[3] >= base_ngl:
                chosen_slots, chosen = s, c_req
                break
    else:
        for s in range(2, max_slots + 1):
            cs = best_for_slots(s, kvs)
            if cs and cs[3] >= base_ngl:
                chosen_slots, chosen = s, cs
            else:
                break

    _, _, kv, ng, g, h, r, kvg = chosen
    ngl_flag = 99 if ng > L else ng
    choices = []
    for k in KV_ORDER:
        ck = best_for_slots(chosen_slots, (k,))
        if ck:
            choices.append({
                "kv": k, "ctx": ctx_each * chosen_slots, "ngl": min(ck[3], L), "of_layers": L,
                "gpu_gb": ck[4], "ram_gb": ck[6], "kv_gb": ck[7], "chosen": k == kv,
                "label": f"KV {k}: {chosen_slots}x{ctx_each} tok, {min(ck[3], L)}/{L} layers on GPU - {ck[4]} GB GPU, {ck[6]} GB RAM (KV {ck[7]} GB)" + (" - chosen" if k == kv else ""),
            })
    split_note = "all layers on GPU" if ng > L else f"{ng}/{L} layers on GPU, {L - ng} on CPU RAM"
    return {
        "strategy": "vram_ram_split",
        "fits_cap": True,
        "need_gb": r,
        "gpu_gb": g,
        "ctx_each": ctx_each,
        "slots": chosen_slots,
        "ngl": ngl_flag,
        "kv": kv,
        "parts": {"weights": weights_gb, f"KV {kv} ({chosen_slots}x{ctx_each} tok)": kvg, "compute & overhead": round(max(0.0, r - weights_gb - kvg), 2)},
        "choices": choices,
        "loads_as": f"{chosen_slots} request(s) at once, {ctx_each} tok each ({kv}, {split_note})",
        "override": {"portal_plan": True, "strategy": "vram_ram_split", "num_ctx": ctx_each, "portal_total_ctx": ctx_each * chosen_slots, "parallel": chosen_slots, "ngl": ngl_flag, "kv_cache_type": kv},
    }


def solve(m: dict, ns: dict, capability: str = "chat", want: dict = None) -> dict:
    """Portal-side fit decision for one (model, node_state, capability, want). Returns the same shape expected by roles.py and Corvid/figures.py, plus `override` for Magpie to enact."""
    want = want or {}
    alone = bool(want.get("_empty"))
    running_sv = ns["running_models"].get(m["name"])

    # Determine execution strategy
    if capability in ("chat", "generate", "vision", "decide") or "chat" in m["capabilities"]:
        if _is_nvme_stream(m, ns):
            sol = _solve_nvme_stream(m, ns, want, alone)
        else:
            # Solve against live reclaimable RAM (with 0.5 GB safety margin) when not alone, so Portal never sends an oversized plan to Magpie
            target_cap = ns["free_if_alone_gb"] if alone else max(1.0, ns["free_if_idle_stopped_gb"] - 0.5)
            w_cap = {**want, "_capability": capability}
            sol = _solve_vram_ram_split(m, ns, w_cap, target_cap)
            if not sol.get("fits_cap", True) and not alone and ns["free_if_alone_gb"] > target_cap:
                sol = _solve_vram_ram_split(m, ns, w_cap, ns["free_if_alone_gb"])
    else:
        need = round(max(0.5, m["size_gb"] * 1.2), 2)
        sol = {
            "strategy": "non_llm", "fits_cap": need <= ns["free_if_alone_gb"], "need_gb": need, "gpu_gb": 0.0,
            "ctx_each": 0, "slots": 1, "ngl": 0, "kv": "", "parts": {"model & runtime": need}, "choices": [],
            "loads_as": f"resident (~{need:.1f} GB)", "override": {"portal_plan": True, "strategy": "non_llm"},
        }

    need_gb = float(sol["need_gb"])
    ways = []

    if not alone and running_sv:
        verdict, will = "yes", f"""already running ({running_sv.get("name")})"""
    elif alone:
        if need_gb <= ns["free_if_alone_gb"] and sol.get("fits_cap", True):
            verdict, will = "yes", f"""fits on empty machine ({need_gb:.1f} of {ns["free_if_alone_gb"]:.1f} GB usable)"""
        else:
            verdict, will = "no", f"""needs ~{need_gb:.1f} GB RAM; empty machine has {ns["free_if_alone_gb"]:.1f} GB usable"""
    else:
        if need_gb <= ns["free_gb"] and sol.get("fits_cap", True):
            verdict, will = "yes", "loads now (memory is free)"
        elif need_gb <= ns["free_if_idle_stopped_gb"] and sol.get("fits_cap", True):
            verdict, will = "yes", f"""stops idle {", ".join(ns["idle_names"])} to make room"""
        elif need_gb <= ns["free_if_wait_gb"] and sol.get("fits_cap", True):
            verdict, will = "wait", f"""waits for busy {", ".join(ns["busy_names"])} to finish, then loads"""
        elif need_gb <= ns["free_if_alone_gb"] and sol.get("fits_cap", True):
            verdict, will = "yes_if", f"""fits if held/focused {", ".join(ns["kept_names"])} are released (Let go) or stopped"""
        else:
            verdict, will = "no", f"""needs ~{need_gb:.1f} GB RAM; max usable alone is {ns["free_if_alone_gb"]:.1f} GB"""

    return {
        "fits": verdict,
        "running": bool(running_sv and not alone),
        "will": will,
        "need_gb": need_gb,
        "have": {
            "ram_total_gb": ns["ram_total_gb"],
            "free_gb": ns["free_gb"],
            "reserve_gb": ns["reserve_gb"],
            "free_if_idle_stopped_gb": ns["free_if_idle_stopped_gb"],
            "free_if_alone_gb": ns["free_if_alone_gb"],
            "gpu_total_gb": ns["gpu_total_gb"],
            "holders": ns["holders"],
        },
        "needs": {
            "ram_gb": need_gb,
            "gpu_gb": sol["gpu_gb"],
            "source": f"""portal ({sol["strategy"]})""",
            "parts": sol["parts"],
            "loads_as": sol["loads_as"],
            "choices": sol["choices"],
            "notes": [],
        },
        "ways": ways,
        "override": sol["override"],
    }


async def plan_for(p: dict, capability: str, model_name: str, want: dict = None, resources=None, asset: dict = None) -> dict:
    """Solves fit for one (provider, capability, model) on the Portal side. Falls back to provider /plan only for foreign/translated providers."""
    if p.get("speaks"):
        return await providers.ask(p, "plan", body={"capability": capability, "model": model_name, "want": want or {}})
    doc = await node_snapshot(p)
    ns = node_state(doc)
    m = _model_facts(resources, p["id"], model_name, asset)
    return solve(m, ns, capability, want)


async def evaluate_node(p: dict, assets: list, resources=None) -> list:
    """Evaluates EVERY model on a Magpie node in 1 GET /node call (returns [(asset, now_plan, alone_plan, err)])."""
    try:
        doc = await node_snapshot(p, fresh=True)
    except providers.ProviderError as e:
        return [(a, None, None, str(e)) for a in assets]
    ns = node_state(doc)
    out = []
    for a in assets:
        m = _model_facts(resources, p["id"], a["name"], a)
        cap = (a.get("capabilities") or ["chat"])[0]
        out.append((a, solve(m, ns, cap, {}), solve(m, ns, cap, {"_empty": True}), ""))
    return out


def envelope(m: dict, ns: dict, min_ctx: int = 32768, min_streams: int = 3, kv_types: tuple = ("q8_0", "f16"), alone: bool = True) -> dict:
    """Canonical Portal-side Operating Envelope mapper over the exact same physics + empirical figures as solve()."""
    fx = m.get("facts") or {}
    L = int(fx.get("block_count") or 48)
    kvt = float(fx.get("kv_bytes_per_token_f16") or 32768)
    trained = int(fx.get("context_length") or 131072)
    weights_gb = (m.get("size_gb") or 4.0) + float(m.get("mmproj_gb") or 0.0)
    kv_ratio = float(((m.get("measured") or {}).get("kv_ratio") or {}).get("best") or 1.0)
    cap_ram = ns["free_if_alone_gb"] if alone else max(1.0, ns["free_if_idle_stopped_gb"] - 0.5)
    gpu_budget = max(0.0, ns["gpu_total_gb"] * 0.92)
    vram_gb = ns["vram_gb"] * 0.92
    integrated = ns["integrated"]
    wl = weights_gb / (L + 1)
    has_kvu = bool((ns.get("features") or {}).get("kv_unified"))

    def max_tot_ctx(kv: str, require_full_gpu: bool = True) -> tuple:
        target_ng = (L + 1) if (require_full_gpu and gpu_budget > 0) else 0
        lo, hi, best = 0, min(trained * 8, 1048576), (0, 0, 0.0, 0.0, 0.0)
        while lo <= hi:
            mid = ((lo + hi) // 2 // 4096) * 4096
            if mid < 4096:
                if lo == 0 and hi >= 4096: mid = 4096
                else: break
            kv_gb = (kvt * KV_FACTOR[kv] * kv_ratio * mid) / GB
            lay = wl + kv_gb / L
            b = min(target_ng, L)
            comp = 0.9 + 0.002 * (mid / 1024.0)
            gpu_gb = (comp if target_ng > 0 else 0.0) + b * lay + (wl if target_ng > L else 0.0)
            host_gb = 0.5 + (L - b) * lay + (0.0 if target_ng > L else wl)
            ram_gb = host_gb + max(0.0, gpu_gb - vram_gb) if integrated else host_gb
            if gpu_gb <= gpu_budget and ram_gb <= cap_ram:
                best = (mid, min(target_ng, L), round(gpu_gb, 2), round(ram_gb, 2), round(kv_gb, 2))
                lo = mid + 4096
            else:
                hi = mid - 4096
        return best

    pool_by_kv = {}
    for kv in kv_types:
        res_gpu = max_tot_ctx(kv, require_full_gpu=True)
        pool_by_kv[kv] = res_gpu if res_gpu[0] > 0 else max_tot_ctx(kv, require_full_gpu=False)

    q8_tot, q8_ngl, q8_gpu, q8_ram, q8_kv_gb = pool_by_kv.get("q8_0") or (0, 0, 0.0, 0.0, 0.0)
    f16_tot = (pool_by_kv.get("f16") or (0,))[0]
    floor4k = lambda x: max(0, (int(x) // 4096) * 4096)
    max_streams = max(1, q8_tot // max(1, min_ctx)) if q8_tot else 0
    pts = sorted({min_streams, 4, 6, 8, max(min_streams, min(12, max_streams))})
    rows = []
    for n in pts:
        if n < 1: continue
        per_q8 = floor4k(q8_tot // n)
        per_f16 = floor4k(f16_tot // n)
        u_task = floor4k(max(0, q8_tot - 8192 - min_ctx)) if (has_kvu and n >= 3) else 0
        rows.append({
            "slots": n, "per_q8": per_q8, "per_f16": per_f16,
            "pool_q8": q8_tot, "ngl": q8_ngl, "of_layers": L,
            "meets_floor": per_q8 >= min_ctx, "unified_task_max": u_task,
        })
    rec = next((r for r in rows if r["slots"] == max(4, min_streams) and r["meets_floor"]), None) or next((r for r in rows if r["meets_floor"]), rows[0] if rows else None)
    return {
        "model": m["name"], "weights_gb": round(weights_gb, 2), "layers": L, "kv_b_f16": int(kvt), "kv_ratio": kv_ratio,
        "ram_total_gb": ns["ram_total_gb"], "cap_ram_gb": round(cap_ram, 2), "gpu_budget_gb": round(gpu_budget, 2),
        "kv_room_gb": q8_kv_gb, "pool_q8": q8_tot, "pool_f16": f16_tot, "ngl_max": q8_ngl,
        "max_streams_at_floor": max_streams, "has_kvu": has_kvu, "mem_gb_s": ns.get("mem_gb_s", 0.0), "disk_gb_s": ns.get("disk_gb_s", 0.0),
        "rows": rows, "recommended": rec,
    }


async def envelope_for(p: dict, model_name: str, resources=None, min_ctx: int = 32768, min_streams: int = 3, asset: dict = None) -> dict:
    """Fetches fresh GET /node + empirical resources.db figures and computes the canonical Operating Envelope for (p, model_name)."""
    doc = await node_snapshot(p, fresh=True)
    ns = node_state(doc)
    if asset is None and not p.get("speaks"):
        try:
            ms = await providers.assets(p, "chat")
            asset = next((x for x in ms if x.get("name") == model_name), None)
        except Exception:
            asset = None
    m = _model_facts(resources, p["id"], model_name, asset)
    return {**envelope(m, ns, min_ctx=min_ctx, min_streams=min_streams), "provider": p["id"], "provider_name": p.get("name") or p["id"]}
