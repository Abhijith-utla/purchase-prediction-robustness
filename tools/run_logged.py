#!/usr/bin/env python3
"""Run a command with COMPLETE unfiltered logging and its true exit code (no shell pipeline can hide a failure).
Usage: python3 tools/run_logged.py <name> -- <command> [args...]
Writes logs/<name>.log (stdout+stderr exactly as emitted, warnings included, preceded by a header) and logs/<name>.exit.json
(command, cwd, python, start/end UTC, duration, exit_code, log_sha256, byte count). Prints one summary line; exits with the command's exit code."""
import sys, os, subprocess, json, hashlib, datetime, platform, time
if "--" not in sys.argv or len(sys.argv) < 4: sys.exit("usage: run_logged.py <name> -- <command...>")
i = sys.argv.index("--"); name = sys.argv[1]; cmd = sys.argv[i + 1:]
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.makedirs(os.path.join(root, "logs"), exist_ok=True)
log = os.path.join(root, "logs", name + ".log"); meta = os.path.join(root, "logs", name + ".exit.json")
for p in (log, meta):
    if os.path.exists(p): os.replace(p, p + ".prev." + time.strftime("%Y%m%dT%H%M%S"))      # never overwrite an earlier log; timestamped
t0 = datetime.datetime.now(datetime.timezone.utc)
with open(log, "wb") as f:
    f.write(("# command: %s\n# cwd: %s\n# python: %s\n# start_utc: %s\n# ---- raw output below (unfiltered) ----\n" % (" ".join(cmd), os.getcwd(), platform.python_version(), t0.isoformat())).encode())
    f.flush()
    try: rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=float(os.environ.get("RUN_LOGGED_TIMEOUT_S", "0")) or None).returncode
    except subprocess.TimeoutExpired: rc = -999; f.write(b"\n# TIMEOUT: command killed after RUN_LOGGED_TIMEOUT_S seconds\n")
    except OSError as e: rc = -998; f.write(("\n# LAUNCH FAILURE: %r\n" % e).encode())
t1 = datetime.datetime.now(datetime.timezone.utc); data = open(log, "rb").read()
json.dump({"name": name, "command": cmd, "cwd": os.getcwd(), "python": platform.python_version(), "start_utc": t0.isoformat(), "end_utc": t1.isoformat(), "duration_s": round((t1 - t0).total_seconds(), 2),
           "exit_code": rc, "log": os.path.relpath(log, root), "log_sha256": hashlib.sha256(data).hexdigest(), "log_bytes": len(data)}, open(meta, "w"), indent=1)
print(f"{name}: exit {rc}, log {os.path.relpath(log, root)} ({len(data)} bytes)"); sys.exit(rc)
