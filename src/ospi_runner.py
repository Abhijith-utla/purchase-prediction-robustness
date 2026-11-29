"""Phase 07 resumable, cached, bounded-parallel task runner (generic; contains no OSPI data or models). Frozen in Phase 07 (pending human approval).
A task = {exp_id, spec_sha256, inputs: dict of hashable cache components}. The cache key hashes the task spec and every component that could change the result
(train-id-set hash, code hash, dependency versions, dataset/split hashes). An artifact is reused only if the ledger says DONE, the key matches, and the artifact's own sha256 verifies.
The ledger is append-only JSONL (latest entry per exp_id wins). Workers are processes with single-threaded BLAS/OpenMP; worker count is capped to protect the machine."""
import hashlib, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
THREAD_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
MAX_WORKERS_HARD_CAP = 6
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()
def cache_key(spec_sha256, components):
    """components: dict (train_rowid_sha256, code_sha256, deps, dataset_hashes, ...). Missing or empty components are an error: an incomplete key could reuse a stale result."""
    if not components or any(v in (None, "", {}) for v in components.values()): raise ValueError("incomplete cache components")
    return sha_bytes(json.dumps({"spec": spec_sha256, "c": components}, sort_keys=True).encode())
def read_ledger_all(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip(): out.append(json.loads(line))
    return out
def read_ledger(path):
    """Latest entry per exp_id (the append-only history is kept in the file)."""
    last = {}
    for o in read_ledger_all(path): last[o["exp_id"]] = o
    return last
def append_ledger(path, entry):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f: f.write(json.dumps(entry, sort_keys=True) + "\n"); f.flush(); os.fsync(f.fileno())
def is_cached(entry, key, artifact_path):
    return bool(entry) and entry.get("status") == "DONE" and entry.get("cache_key") == key and os.path.exists(artifact_path) and sha_file(artifact_path) == entry.get("artifact_sha256")
def authoritative(path, artifact_of_id):
    """One authoritative verified result per experiment id. Rules: the LATEST entry is authoritative; it must be DONE, its artifact must exist and hash to the recorded sha256.
    Earlier entries are HISTORICAL (legitimate recomputation) when their cache_key differs from the latest entry's or they FAILED. CONFLICT = two DONE entries with the SAME cache_key but different artifact hashes (non-reproducible result), or an
    authoritative entry whose artifact is missing/modified. Returns (auth {id: entry}, problems [str], n_historical)."""
    hist = {}; problems = []; n_hist = 0
    for o in read_ledger_all(path): hist.setdefault(o["exp_id"], []).append(o)
    auth = {}
    for i, es in hist.items():
        last = es[-1]; by_key = {}
        for e in es:
            if e.get("status") == "DONE": by_key.setdefault(e.get("cache_key"), set()).add(e.get("artifact_sha256"))
        for k, hs in by_key.items():
            if len(hs) > 1: problems.append(f"CONFLICT same inputs, different results: {i}")        # across the WHOLE history, not only against the latest entry
        n_hist += len(es) - 1
        if last.get("status") != "DONE": problems.append(f"{last.get('status')} {i}"); continue
        a = artifact_of_id(i)
        if not os.path.exists(a): problems.append(f"MISSING ARTIFACT {i}")
        elif sha_file(a) != last.get("artifact_sha256"): problems.append(f"ARTIFACT MODIFIED {i}")
        else: auth[i] = last
    return auth, problems, n_hist
def _worker(fn, task, artifact_path):
    for k, v in THREAD_ENV.items(): os.environ[k] = v
    import resource
    t0 = time.time(); c0 = resource.getrusage(resource.RUSAGE_SELF)
    try:
        fn(task, artifact_path)
        if not os.path.exists(artifact_path): raise RuntimeError("task finished without writing its artifact")
        c1 = resource.getrusage(resource.RUSAGE_SELF)
        return {"exp_id": task["exp_id"], "status": "DONE", "artifact_sha256": sha_file(artifact_path), "seconds": round(time.time() - t0, 3), "cpu_seconds": round((c1.ru_utime + c1.ru_stime) - (c0.ru_utime + c0.ru_stime), 3), "max_rss_mb": round(c1.ru_maxrss / (1024 * 1024), 1)}
    except Exception as e:
        return {"exp_id": task["exp_id"], "status": "FAILED", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:], "seconds": round(time.time() - t0, 3)}
def run_tasks(tasks, fn, ledger_path, components, artifact_of, workers=4, force=False, artifact_of_id=None):
    """tasks: dicts (exp_id, spec_sha256, depends_on). Ready when all dependencies are DONE/CACHED in this call, or (ids outside this call) DONE in the ledger with an EXISTING artifact whose ACTUAL sha256 equals the ledger record
    (artifact_of_id is then required; missing or modified dependencies BLOCK the task). The cache key includes the actual sha256 of every dependency artifact, so any upstream change invalidates all downstream results.
    Returns {exp_id: DONE | CACHED | FAILED | BLOCKED}. Worker count is min(workers, hard cap)."""
    workers = max(1, min(int(workers), MAX_WORKERS_HARD_CAP)); ids = [t["exp_id"] for t in tasks]
    if len(ids) != len(set(ids)): raise ValueError("duplicate task ids")
    ledger = read_ledger(ledger_path); status = {}; pending = {t["exp_id"]: t for t in tasks}; dep_sha = {}; keys = {}; ups = {}
    def external_ok(d):
        if d in dep_sha: return True
        e = ledger.get(d)
        if artifact_of_id is None or not e or e.get("status") != "DONE": return False
        a = artifact_of_id(d)
        if not os.path.exists(a) or sha_file(a) != e.get("artifact_sha256"): return False        # missing or modified dependency
        dep_sha[d] = e["artifact_sha256"]; return True
    def resolve(t):
        deps = t.get("depends_on", [])
        for d in deps:
            if status.get(d) in ("FAILED", "BLOCKED"): return "blocked"
            if d in ids and status.get(d) not in ("DONE", "CACHED"): return "wait"
            if d not in ids and not external_ok(d): return "blocked"
        up = {d: dep_sha[d] for d in deps}; comp = dict(components(t)); comp["upstream_artifact_sha256"] = up if up else "none"
        return cache_key(t["spec_sha256"], comp), up
    with ProcessPoolExecutor(max_workers=workers) as ex:
        running = {}
        while pending or running:
            progressed = False
            for i, t in list(pending.items()):
                r = resolve(t)
                if r == "wait": continue
                if r == "blocked": status[i] = "BLOCKED"; pending.pop(i); progressed = True; continue
                keys[i], ups[i] = r
                if not force and is_cached(ledger.get(i), keys[i], artifact_of(t)): status[i] = "CACHED"; dep_sha[i] = ledger[i]["artifact_sha256"]; pending.pop(i); progressed = True; continue
                if len(running) < workers: pending.pop(i); running[ex.submit(_worker, fn, t, artifact_of(t))] = i; progressed = True
            if not running:
                if progressed: continue
                break
            done = next(as_completed(list(running))); i = running.pop(done); r = done.result(); r["cache_key"] = keys[i]; r["upstream_artifact_sha256"] = ups[i]; append_ledger(ledger_path, r); status[i] = r["status"]
            if r["status"] == "DONE": dep_sha[i] = r["artifact_sha256"]
    for i in pending: status[i] = "BLOCKED"
    return status
