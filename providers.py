"""providers.py - a provider is a place that offers capabilities and speaks the node contract: describe, offer, plan, run, state. A provider record is data: {"id", "name", "url", "key", "speaks": a translator, for one that does not speak the contract}.
The contract's source is the provider itself (its /interface): Aviary keeps no copy of any capability's shape. Anything that does not speak the contract is brought to it by a translator in front of it; no other way of talking to a machine exists in the engine."""
import re, json, time, fnmatch, asyncio, contextvars, httpx, urllib.parse

VERBS = {"describe": "/node", "interface": "/interface", "offer": "/node/capabilities", "assets": "/models", "state": "/services", "memory": "/budget", "modules": "/modules", "knobs": "/knobs"}   # the contract's read-only verbs
CONNECT_S = 8.0   # allow busy CPU-bound edge nodes (e.g. RPi500 running a model) time to accept TCP connections before declaring ConnectTimeout

class ProviderError(RuntimeError): pass
class Unreachable(ProviderError): """Nothing answered at its address: off, asleep, or out of reach. Not a fault of the provider or of the request."""

TLS = httpx.create_ssl_context()   # one for every client: reading the certificates takes longer than most requests, and holds everything else up meanwhile
DOWN: dict = {}   # provider id -> (time, why, wait s): ones that did not answer; asked again only after wait, which doubles while it stays silent (DOWN_S up to DOWN_MAX_S), so an asleep or far-away machine does not slow every page and placement
DOWN_S, DOWN_MAX_S = 10.0, 60.0
READ_IDLE_S = 1800.0   # a translated server's longest silence during work, unless its provider ("read_timeout_s") or translator says otherwise
ROUTES: dict = {}   # provider id -> ordered list of known route URLs (ranked by measured performance in resources.py, never by device kind)

TRY_ANYWAY = contextvars.ContextVar("try_anyway", default=False)   # set by a question asked in the background (seen.py), which holds up nothing and so tries a machine marked down as well: that is how one back up is noticed

def set_routes(pid: str, urls: list):
    """Sets the ordered list of known route URLs for provider `pid` (derived from measured route parameter space)."""
    clean = [str(u).rstrip("/") for u in dict.fromkeys(urls or []) if str(u or "").strip()]
    if clean: ROUTES[pid] = clean
    else: ROUTES.pop(pid, None)

def route_urls(p: dict) -> list:
    """Ordered list of known route URLs for `p`.
    If the configured `p['url']` changed (e.g. edited in Connections) and no longer matches the head of
    persisted `p['routes']` or live `ROUTES[pid]`, stale cached routes (like an old localhost:8790) are
    discarded automatically so `p['url']` is ALWAYS tried first."""
    pid = p.get("id", "")
    cfg_url = str(p.get("url") or "").rstrip("/")
    saved = [str(x).rstrip("/") for x in (p.get("routes") or []) if str(x or "").strip()]
    live = [str(x).rstrip("/") for x in (ROUTES.get(pid) or []) if str(x or "").strip()]
    if cfg_url and saved and saved[0] != cfg_url:
        saved = []
    if cfg_url and live and cfg_url not in live:
        ROUTES.pop(pid, None)
        live = []
    raw = [*(live if live else []), *([cfg_url] if cfg_url else []), *saved]
    return [u for u in dict.fromkeys(raw) if u]

def _promote_route(pid: str, good_url: str):
    """Moves a responsive failover route to the front of ROUTES[pid] so subsequent calls do not re-hit a dead route."""
    cur = ROUTES.get(pid)
    if cur and good_url in cur and cur[0] != good_url:
        ROUTES[pid] = [good_url, *(u for u in cur if u != good_url)]

def _client(p: dict, read=60.0, write=60.0) -> httpx.AsyncClient:
    """A client for one provider: connecting may take CONNECT_S, the answer as long as the work needs (read None: no limit). One that did not connect is not tried again until its wait has passed (forget(p) to try now), except by a question asked in the background (TRY_ANYWAY); one that answers again is no longer marked down."""
    if (d := DOWN.get(p["id"])) and d[0] > time.monotonic() - d[2] and not TRY_ANYWAY.get(): raise Unreachable(d[1])
    return httpx.AsyncClient(timeout=httpx.Timeout(connect=CONNECT_S, read=read, write=write, pool=CONNECT_S), trust_env=False, verify=TLS)

HEARD_S = 75.0   # a node says every 15 s that work is still going (a heartbeat, with its phase), however long the work is quiet - reading a long prompt, loading a model; nothing at all for this long means the connection is lost, never that the work is slow
SLOW_S = 2.0   # a machine slower than this to answer a short question is named in the server log, so a slow page can be traced to the machine and the question

def _slow(p: dict, what: str, t0: float):
    if (dt := time.monotonic() - t0) > SLOW_S: print(f"""[aviary] {p.get("name") or p["id"]} took {dt:.1f} s to answer {what}""", flush=True)

def forget(pid = ""):
    """Tries a provider (every one, with no id) again on the next call, clearing BOTH backoff (DOWN) and cached route overrides (ROUTES)."""
    key = pid["id"] if isinstance(pid, dict) else str(pid or "")
    if key:
        DOWN.pop(key, None)
        ROUTES.pop(key, None)
    else:
        DOWN.clear()
        ROUTES.clear()

def _lost(p: dict, e: Exception, what: str, url: str = ""):
    """A failed request said as it was: not answering at all (marked down for DOWN_S, Unreachable), or lost on the way (ProviderError)."""
    u = url or p.get("url") or ""
    if isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
        DOWN[p["id"]] = (time.monotonic(), f"""{p.get("name") or p["id"]} ({u}) is not answering: {type(e).__name__}: {e}""", min(DOWN_MAX_S, DOWN[p["id"]][2] * 2) if p["id"] in DOWN else DOWN_S)
        raise Unreachable(DOWN[p["id"]][1])
    _fail(p, f"""{what} ({u}): {type(e).__name__}: {e}""")

# --- Translators: a provider that does not speak the contract ("speaks": <translator id> in its record) is asked through a translator, which is data (library kind "translator"): where each verb is asked, how a request becomes its body, which parts of its answer are the contract's. What such a provider cannot answer (memory, modules, plans) is said to be unknown, never guessed. ---

translator = None   # fn(id) -> the translator object; set by Aviary when it starts (the library is its)

def _tr(p: dict) -> dict: return translator(p["speaks"]) if p.get("speaks") else None

def _dig(d, path: str):
    """A dotted path into a foreign answer; "" is the item itself (a list of names)."""
    for k in path.split(".") if path else []: d = d.get(k) if isinstance(d, dict) else None
    return d

def _take(d, spec):
    """One part of a foreign answer: a dotted path, or [path, factor] for a number in other units."""
    return (_dig(d, spec[0]) or 0) * spec[1] if isinstance(spec, list) else _dig(d, spec)

def _fill(node, req: dict):
    """A foreign request body from a contract request: {name} filled from the request; a value whose {name} the request does not have is left out, so the foreign side uses its own default."""
    if isinstance(node, dict): return {k: v for k, v in ((k, _fill(v, req)) for k, v in node.items()) if v is not _GONE}
    if isinstance(node, str) and node.startswith("{") and node.endswith("}") and node[1:-1].isidentifier(): return req[node[1:-1]] if req.get(node[1:-1]) not in (None, "") else _GONE
    return node
_GONE = object()

async def _foreign(p: dict, method: str, path: str, body=None, timeout=60.0):
    urls = route_urls(p)
    last_e, last_u = None, urls[0] if urls else p.get("url", "")
    for u in urls:
        last_u = u
        try:
            t0 = time.monotonic()
            async with _client(p, timeout, timeout) as c: r = await c.request(method, u + path, headers=_head(p), json=body)
            _slow(p, f"{method} {path}", t0)
            DOWN.pop(p["id"], None)
            _promote_route(p["id"], u)
            break
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as e:
            if isinstance(e, httpx.ReadTimeout) and u == urls[-1]:
                _lost(p, e, "cannot be reached", u)
            last_e = e
            continue
        except httpx.HTTPError as e:
            _lost(p, e, "cannot be reached", u)
    else:
        _lost(p, last_e or httpx.ConnectError("no routes"), "cannot be reached", last_u)
    if r.status_code != 200: _fail(p, f"{method} {path} answered {r.status_code}: {r.text}")
    return r.json() if r.content.strip() else {}   # some servers answer an act with 200 and nothing (Ollama's delete)

async def server_do(p: dict, verb: str, model: str, timeout: float = 60.0) -> dict:
    """One act on a model that a translator describes for its server ("manage": {verb: {"method", "path", "body"}}, {model} filled in): "remove" a model there, "pull" one onto it. What the translator does not describe is done on the server itself, and the error says so."""
    spec = ((_tr(p) or {}).get("manage") or {}).get(verb)
    if not spec: _fail(p, f"""it speaks {p.get("speaks") or "the node contract"}, which describes no "{verb}" here: that is done on the server itself""")
    return await _foreign(p, spec.get("method", "POST"), spec["path"], {k: v.replace("{model}", model) if isinstance(v, str) else v for k, v in (spec.get("body") or {}).items()}, timeout)

SAID = {}   # (provider, model, its version) -> the capabilities its server says it has (None: it says nothing), asked once per version of a model

async def _said(p: dict, a: dict, x: dict, name: str):
    """What the server itself says one model can do, when the translator describes how to ask ("ask": {"method", "path", "body" ({model} filled in), "list": dotted path of its words, "as": {its word: [capabilities]}, "key": dotted path of the entry's version}); None when it says nothing (an older server, or not described)."""
    if not (q := a.get("ask")): return None
    k = (p["id"], name, _dig(x, q.get("key", "digest")))
    if k not in SAID:
        try: got = _dig(await _foreign(p, q.get("method", "POST"), q["path"], {kk: v.replace("{model}", name) if isinstance(v, str) else v for kk, v in (q.get("body") or {}).items()}, 15.0), q["list"])
        except ProviderError: return None   # not kept: asked again with the next listing
        SAID[k] = sorted({c for w in got for c in q["as"].get(w, [])}) if got else None
    return SAID[k]

async def _tr_assets(p: dict, tr: dict, capability: str) -> list:
    """Its assets in the contract's shape. Which capabilities an asset has, first found wins: the provider record's own "capabilities": {model: [...]} (set by a manager); what the server says of the model (_said); the translator's rule over its name: "capabilities": {"default": [...], "match": {capability: regex over the name - such names have that capability only}, "add": {capability: regex - such names have it as well as the others}}. "capabilities_from" says which one. "facts": {fact: dotted path in the server's entry} for what it says of each (quantization, parameters, family)."""
    import re
    a, rule, own = tr["assets"], tr["assets"]["capabilities"], p.get("capabilities") or {}
    def caps(name): return next(([c] for c, rx in rule.get("match", {}).items() if re.search(rx, name, re.I)), [*rule["default"], *(c for c, rx in rule.get("add", {}).items() if re.search(rx, name, re.I))])
    xs = _dig(await _foreign(p, "GET", a["path"]), a["list"]) or []
    said = await asyncio.gather(*(_said(p, a, x, _dig(x, a["name"])) for x in xs))
    def found(n, s): return (list(own[n]), "set here") if own.get(n) else (s, "its server") if s else (caps(n), "its name")
    rows = [{"name": (n := _dig(x, a["name"])), **dict(zip(("capabilities", "capabilities_from"), found(n, s))), "size": _dig(x, a["size"]) if a.get("size") else 0, "kind": "model", "notes": "through " + p["speaks"], "facts": {k: v for k, path in a.get("facts", {}).items() if (v := _dig(x, path))}} for x, s in zip(xs, said)]
    return [r for r in rows if not capability or capability in r["capabilities"]]

async def fetch(p: dict, location: str, path: str) -> bytes:
    """A file from a provider's own locations (GET /files/<location>/<path>), whole."""
    urls, last_e, last_u = route_urls(p), None, p.get("url", "")
    for u in urls:
        last_u = u
        try:
            async with _client(p, 600.0, 30.0) as c: r = await c.get(f"{u}/files/{location}/{path}", headers=_head(p))
            DOWN.pop(p["id"], None); _promote_route(p["id"], u); break
        except (httpx.ConnectError, httpx.ConnectTimeout) as e: last_e = e; continue
        except httpx.HTTPError as e: _lost(p, e, f"lost fetching {location}/{path}", u)
    else: _lost(p, last_e or httpx.ConnectError("no routes"), f"lost fetching {location}/{path}", last_u)
    if r.status_code != 200: _fail(p, f"""{location}/{path} answered {r.status_code}: {r.text}""")
    return r.content

async def put(p: dict, location: str, path: str, data: bytes, overwrite: bool = False) -> dict:
    """A file written into a provider's own locations (PUT /files/<location>/<path>). A name already taken is refused unless overwrite."""
    urls, last_e, last_u = route_urls(p), None, p.get("url", "")
    for u in urls:
        last_u = u
        try:
            async with _client(p, 600.0, 600.0) as c: r = await c.put(f"{u}/files/{location}/{path}" + ("?overwrite=1" if overwrite else ""), content=data, headers=_head(p))
            DOWN.pop(p["id"], None); _promote_route(p["id"], u); break
        except (httpx.ConnectError, httpx.ConnectTimeout) as e: last_e = e; continue
        except httpx.HTTPError as e: _lost(p, e, f"lost writing {location}/{path}", u)
    else: _lost(p, last_e or httpx.ConnectError("no routes"), f"lost writing {location}/{path}", last_u)
    if r.status_code != 200: _fail(p, f"""writing {location}/{path} answered {r.status_code}: {r.text}""")
    return r.json()

def _head(p: dict) -> dict: return {"Authorization": f"""Bearer {p["key"]}"""} if p.get("key") else {}

def _named(name: str, pat: str) -> bool: return fnmatch.fnmatchcase(name.lower(), pat.lower()) if any(c in pat for c in "*?[") else pat.lower() in name.lower()

def _defaults(p: dict, body: dict) -> dict:
    """The request with the provider's request defaults for its model under it (provider field "model_body": {pattern: request fields}, the first matching pattern in order). A pattern matches regardless of case; without * or ? it matches anywhere in the name ("qwen3.5" matches "hf.co/unsloth/Qwen3.5-4B-GGUF:Q8_0"), with them the whole name. What the request sets itself wins; "options" are merged key by key, so {"options": {"num_gpu": 0}} keeps a model off one machine's GPU wherever it is used."""
    d = next((v for pat, v in (p.get("model_body") or {}).items() if _named(str(body.get("model") or ""), pat)), None)
    return {**d, **body, **({"options": {**d["options"], **body["options"]}} if isinstance(d.get("options"), dict) and isinstance(body.get("options"), dict) else {})} if d else body

async def ask(p: dict, verb: str, query: str = "", body: dict = None, timeout: float = 60.0):
    """One of the contract's verbs (VERBS) or "plan"; ProviderError says which provider and what it answered."""
    if tr := _tr(p):
        if verb == "plan": return {"fits": "yes", "will": f"""It speaks {p["speaks"]}, not the node contract: whether it fits there is not known here; the work is sent as it is."""}
        if verb == "describe": return {"node": p.get("name") or p["id"], "speaks": p["speaks"], **({k: v for k, v in (await _foreign(p, "GET", tr["describe"]["path"], timeout=timeout)).items() if isinstance(v, (str, int, float))} if tr.get("describe") else {})}
        if verb == "assets": return {"models": await _tr_assets(p, tr, query.partition("capability=")[2])}
        if verb == "state" and tr.get("state"): return {"loaded": [{k: _dig(x, path) for k, path in tr["state"]["fields"].items()} for x in _dig(await _foreign(p, "GET", tr["state"]["path"], timeout=timeout), tr["state"]["list"]) or []]}   # what the server holds loaded, in its own words mapped by the translator ("state": {"path", "list", "fields": {name: dotted path}})
        _fail(p, f"""it speaks {p["speaks"]}, which has no {verb}: that is not known for this provider""")
    urls, last_e, last_u = route_urls(p), None, p.get("url", "")
    for u in urls:
        last_u = u
        try:
            t0 = time.monotonic()
            async with _client(p, timeout, timeout) as c: r = await (c.post(f"{u}/plan", headers=_head(p), json=body) if verb == "plan" else c.get(f"{u}{VERBS[verb]}{query}", headers=_head(p)))
            _slow(p, verb, t0)
            DOWN.pop(p["id"], None); _promote_route(p["id"], u); break
        except (httpx.ConnectError, httpx.ConnectTimeout) as e: last_e = e; continue
        except httpx.HTTPError as e: _lost(p, e, "cannot be reached", u)
    else: _lost(p, last_e or httpx.ConnectError("no routes"), "cannot be reached", last_u)
    if r.status_code != 200: raise ProviderError(f"""{p.get("name") or p["id"]} answered {verb} with {r.status_code}: {r.text}""")
    return r.json()

async def assets(p: dict, capability: str = "", timeout: float = 60.0) -> list: return (await ask(p, "assets", f"?capability={capability}" if capability else "", timeout=timeout))["models"]

async def manage(p: dict, method: str, kind: str = "", name: str = "", body: dict = None, query: str = ""):
    """The things a manager makes at a provider, by kind (a knowledge group, ...): GET with no kind = the kinds and what one of each is made of; GET kind = the ones there; PUT kind/name = make or change; DELETE kind/name (query "?confirm=1", "&data=1") = remove."""
    if p.get("speaks"): _fail(p, f"""it speaks {p["speaks"]}: nothing can be made there from here""")
    path = "/assets/" + (f"{kind}/{name}" if name else kind or "kinds") + query
    urls, last_e, last_u = route_urls(p), None, p.get("url", "")
    for u in urls:
        last_u = u
        try:
            async with _client(p, 120.0, 30.0) as c: r = await c.request(method, f"{u}{path}", headers=_head(p), json=body)
            DOWN.pop(p["id"], None); _promote_route(p["id"], u); break
        except (httpx.ConnectError, httpx.ConnectTimeout) as e: last_e = e; continue
        except httpx.HTTPError as e: _lost(p, e, "cannot be reached", u)
    else: _lost(p, last_e or httpx.ConnectError("no routes"), "cannot be reached", last_u)
    if r.status_code != 200: _fail(p, f"""{method} {path} answered {r.status_code}: {r.text}""")
    return r.json()

async def machine(p: dict, method: str, path: str, body: dict = None, timeout: float = 60.0):
    """The provider's own management (its programs: /modules...), for a manager. Only a provider that speaks the contract has one."""
    if p.get("speaks"): _fail(p, f"""it speaks {p["speaks"]}: its programs are managed where it runs, not from here""")
    return await _foreign(p, method, path, body, timeout)

async def machine_lines(p: dict, path: str, body: dict):
    """A management call that answers line by line as it goes (installing a program): each line as the object it is."""
    try:
        async with _client(p, None, 60.0) as c:
            async with c.stream("POST", p["url"] + path, headers=_head(p), json=body) as r:
                if r.status_code != 200: _fail(p, f"""POST {path} answered {r.status_code}: {(await r.aread()).decode(errors="replace")}""")
                async for line in r.aiter_lines():
                    if line.strip(): yield json.loads(line)
    except httpx.HTTPError as e: _lost(p, e, f"lost during {path}")

def address(text: str) -> str:
    """A provider's address as it is stored: with its scheme (http:// when none was typed) and no trailing slash."""
    text = text.strip().rstrip("/")
    return text if "://" in text else f"http://{text}"

def _fail(p: dict, text: str): raise ProviderError(f"""{p.get("name") or p["id"]}: {text}""")

async def run(p: dict, capability: str, body: dict, rid: str = "", on_event=None) -> dict:
    """Does the work while the caller waits and gathers its events: {"text", "thinking", "tool_calls", "result", "usage", "reason", "job"}. on_event sees each event as it comes. If the caller goes away, the provider drops the work."""
    out, body = {"text": "", "thinking": "", "tool_calls": [], "result": None, "usage": {}, "reason": "", "job": ""}, _defaults(p, body)
    if tr := _tr(p): return await _tr_run(p, tr, capability, body, out, on_event)
    urls, last_e, last_u = route_urls(p), None, p.get("url", "")
    for u in urls:
        last_u = u
        for proto_try in range(2):
            try:
                async with _client(p, HEARD_S, 60.0) as c:
                    async with c.stream("POST", f"{u}/run/{capability}?shape=events", headers={**_head(p), **({"X-Request-Id": rid} if rid else {})}, json=body) as r:
                        DOWN.pop(p["id"], None); _promote_route(p["id"], u)
                        if r.status_code != 200: _fail(p, f"""refused {capability} with {r.status_code}: {(await r.aread()).decode(errors="replace")}""")
                        async for line in r.aiter_lines():
                            if not line.strip(): continue
                            ev = json.loads(line)
                            if on_event: on_event(ev)
                            t = ev.get("type")
                            if t in ("text", "thinking"): out[t] += ev["text"]
                            elif t == "tool_calls": out["tool_calls"] += ev["calls"]
                            elif t == "result": out["result"] = ev["data"]
                            elif t == "usage": out["usage"].update({k: v for k, v in ev.items() if k != "type"})
                            elif t == "job": out["job"] = ev.get("id", "")
                            elif t == "done": out["reason"] = ev.get("reason", "")
                            elif t == "error": _fail(p, f"""{capability}: {ev.get("message")}""")
                return out
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                last_e = e
                break
            except httpx.RemoteProtocolError as e:
                if proto_try == 0 and not (out["text"] or out["thinking"] or out["tool_calls"] or out["result"]):
                    await asyncio.sleep(1.5)
                    continue
                if u != urls[-1] and not (out["text"] or out["thinking"] or out["tool_calls"] or out["result"]):
                    last_e = e
                    break
                _lost(p, e, f"lost during {capability}", u)
            except httpx.ReadTimeout: _fail(p, f"""lost during {capability}: no sign from it for {HEARD_S:.0f} s (it says every 15 s that work is going on); the machine or the way to it went away""")
            except httpx.HTTPError as e: _lost(p, e, f"lost during {capability}", u)
    _lost(p, last_e or httpx.ConnectError("no routes"), f"lost during {capability}", last_u)

async def _tr_run(p: dict, tr: dict, capability: str, body: dict, out: dict, on_event) -> dict:
    """The work through a translator: {"method" (POST; GET sends no body), "path" ({name} parts filled from the request, quoted), "body", "stream": "ndjson" (a line per piece) | absent (one answer), "text", "thinking", "tool_calls", "usage": {contract name: part}, "result": part ("" the whole answer), "done": the part that is true on the last line}."""
    if capability not in tr["run"]: _fail(p, f"""it speaks {p["speaks"]}, which does not do {capability} here""")
    w, req = tr["run"][capability], body
    def piece(d):
        for k in ("text", "thinking"):
            if w.get(k) and (t := _take(d, w[k])):
                out[k] += t
                if on_event: on_event({"type": k, "text": t})
        if w.get("tool_calls") and (calls := _take(d, w["tool_calls"])): out["tool_calls"] += calls
        if w.get("usage") and (not w.get("done") or _take(d, w["done"])): out["usage"].update({k: _take(d, x) for k, x in w["usage"].items() if _take(d, x) is not None})
        if "result" in w: out["result"] = _take(d, w["result"])
    try:
        async with _client(p, float(p.get("read_timeout_s") or tr.get("read_timeout_s") or READ_IDLE_S), 60.0) as c:   # the longest silence allowed (between pieces of a stream, or before a whole answer): a server that went quiet fails with that said, instead of holding the run forever
            if not w.get("stream"):
                path, method = re.sub(r"\{(\w+)\}", lambda m: urllib.parse.quote(str(req.get(m.group(1), "")), safe=""), w["path"]), w.get("method", "POST").upper()
                r = await c.request(method, p["url"] + path, headers=_head(p), **({} if method == "GET" else {"json": _fill(w.get("body") or {}, req)}))
                if r.status_code != 200: _fail(p, f"""{capability}: {w["path"]} answered {r.status_code}: {r.text}""")
                piece(r.json())
            else:
                async with c.stream("POST", p["url"] + w["path"], headers=_head(p), json=_fill(w["body"], req)) as r:
                    if r.status_code != 200: _fail(p, f"""{capability}: {w["path"]} answered {r.status_code}: {(await r.aread()).decode(errors="replace")}""")
                    async for line in r.aiter_lines():
                        if line.strip(): piece(json.loads(line))
    except httpx.HTTPError as e: _lost(p, e, f"lost during {capability}")
    out["reason"] = "stop"
    return out

async def warm(p: dict, capability: str, model: str, body: dict, hold: dict = None) -> dict:
    """What a request would use, up ahead of it: {"seconds", "read_ahead"?, "why"?, "how"}. A node loads it through its scheduler (POST /warm). Where that is not offered (a provider behind a translator, an older node), a chat with messages is asked for one token instead - that loads the model and reads the standing start the same way - and anything else says it cannot be warmed from here."""
    t0, body = time.monotonic(), _defaults(p, {**body, "model": model})
    if not p.get("speaks"):
        try: return {"how": "the node's own warm", **await _foreign(p, "POST", "/warm", {"capability": capability, "model": model, "body": body, **({"hold": hold} if hold else {})}, timeout=900.0)}   # hold: {"by"} - kept as that person's main focus until let go
        except ProviderError as e:
            if "answered 404" not in str(e) or "nothing active here" in str(e): raise
    if capability != "chat" or not body.get("messages"): _fail(p, f"""it offers no warm (an older Magpie, or not Magpie): {capability} loads with its first request""")
    await run(p, "chat", {**body, "options": {**(body.get("options") or {}), "num_predict": 1}, "max_tokens": 1})
    return {"seconds": round(time.monotonic() - t0, 2), "read_ahead": True, "how": "a one-token chat (no warm offered)"}

async def run_detached(p: dict, capability: str, body: dict, rid: str) -> dict:
    """The same work, but it goes on at the provider whatever happens to the caller. rid names it: asking again under the same rid joins the work already there (running or finished) instead of starting it twice, which is how a run that was cut finds its answer.
    The answer is taken from the provider once read. A caller that is stopped on purpose (cancelled) stops the work too; one that simply dies does not.
    A provider behind a translator cannot keep work for a caller that is gone: there it is asked attached, and a cut means asking again."""
    if p.get("speaks"): return await run(p, capability, body, rid)
    body = _defaults(p, body)
    try:
        async with _client(p, 90.0, 60.0) as c:
            r = await c.post(f"""{p["url"]}/run/{capability}?background=1""", headers={**_head(p), "X-Request-Id": rid}, json=body)
            if r.status_code != 200: _fail(p, f"refused {capability} with {r.status_code}: {r.text}")
            jid = r.json()["job"]
            try:
                while (d := (await c.get(f"""{p["url"]}/jobs/{jid}?wait=30""", headers=_head(p))).json()).get("phase") != "done":
                    if d.get("error"): _fail(p, f"""{capability}: job {jid} is gone: {d["error"]}""")
            except asyncio.CancelledError:
                await c.post(f"""{p["url"]}/jobs/{jid}/cancel""", headers=_head(p))
                raise
            await c.delete(f"""{p["url"]}/jobs/{jid}""", headers=_head(p))
    except httpx.HTTPError as e: _fail(p, f"""lost during {capability} ({p["url"]}): {type(e).__name__}: {e}. The work may still be going on there; going on with the run asks for it again by the same name.""")
    if d.get("error") or d.get("outcome") != "served": _fail(p, f"""{capability}: {(d.get("error") or {}).get("message") or d.get("reason") or d.get("outcome")}""")
    return {**{k: d.get(k) for k in ("text", "thinking", "tool_calls", "result", "usage", "reason")}, "job": jid}
