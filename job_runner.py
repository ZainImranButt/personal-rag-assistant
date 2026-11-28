"""Job runner: lets Claude run a FIXED list of project commands on this PC, nothing else.

Start it once in a WSL terminal from the project folder (no conda env needed, standard library only):
    python3 job_runner.py
Stop it with Ctrl+C.

How it works
- Claude drops a small JSON file into jobs/inbox/, for example
      {"action": "evaluate", "args": ["--retrieval-only", "--gold", "gold_real2.json"]}
- The runner checks it against the allowed list below. Anything not on the list is refused.
- Allowed jobs run one at a time, in the right conda env, with a time limit.
  Output goes to logs/<job>.log, the result to jobs/done/<job>.json, and one line per job to jobs/history.jsonl.
- Before any job that changes a knowledge base (publish), the knowledge-base folder is copied to backups/.
- To stop a running job: create a file named jobs/CANCEL (Claude can do this too).

What it will never do: delete files, install packages, touch git (other than read-only status/log/diff),
approve or remove documents, or read/write outside this project folder.
"""
import json, os, re, shutil, signal, subprocess, sys, time, urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MINIFORGE = Path("/mnt/d/WSL-ML-project/miniforge3")
ENVS = ("rag-assistant", "doc-convert")
HOUR = 3600

# Flag kinds: None = on/off switch; "text" / "int" = one value; "file" = existing file in the project;
# "files" = one or more existing files; "out" = file inside eval_results/; "kb" = a kb_* folder; "dir" = folder in project.
ACTIONS = {
    "evaluate": dict(env="rag-assistant", script="evaluate.py", timeout=6 * HOUR, flags={
        "--model": "text", "--gold": "file", "--out": "out", "--kb-dir": "kb", "--include-unverified": None,
        "--limit": "int", "--group": "text", "--types": "text", "--sample": "int", "--seed": "int",
        "--ids": "text", "--resume": None, "--progress": "int", "--retrieval-only": None, "--compare": "files"}),
    "convert": dict(env="doc-convert", script="convert_docs.py", timeout=4 * HOUR, positional="doc", flags={
        "--group": "text", "--superseded": None, "--force": None, "--pages-per-part": "int"}),
    # --approve and --remove are deliberately missing: a person does those.
    "publish": dict(env="rag-assistant", script="publish_docs.py", timeout=3 * HOUR, changes_kb=True, flags={
        "--only": "text", "--list": None, "--supersede": "text", "--kb-dir": "kb", "--staging": "dir"}),
}
TESTS = {"test_convert_docs.py": ("doc-convert", []), "test_table_tools.py": ("rag-assistant", ["ground_truth"]),
         "test_evaluate.py": ("rag-assistant", []), "test_publish_docs.py": ("rag-assistant", []),
         "test_scale.py": ("rag-assistant", []), "test_school_search.py": ("rag-assistant", []),
         "test_job_runner.py": ("rag-assistant", []), "test_admin_docs.py": ("rag-assistant", []),
         "test_number_check.py": ("rag-assistant", []), "test_app_extras.py": ("rag-assistant", []),
         "test_multi_value.py": ("rag-assistant", [])}
INFO = {"git_status": ["git", "status", "--short", "--branch"], "git_log": ["git", "log", "--oneline", "-15"],
        "git_diff_stat": ["git", "diff", "--stat"], "gpu": ["nvidia-smi"], "memory": ["free", "-h"],
        "disk": ["df", "-h", "."], "ollama_list": ["ollama", "list"], "ollama_ps": ["ollama", "ps"]}
FORBIDDEN = ("chroma_db", "chat_export", "documents/personal_tests", ".git", "backups", "jobs")
SAFE = re.compile(r"^[A-Za-z0-9_.,:/@+=-]{1,200}$")
APP_PORT = 7860


class Refused(Exception):
    pass


# ------------------------------------------------------------------ checking a job
def inside(root, value, sub=""):
    """Resolve a relative path and make sure it stays inside root/sub and away from private folders."""
    if not SAFE.match(value) or value.startswith("-") or value.startswith("/"):
        raise Refused(f"unsafe path {value!r}")
    p = (root / value).resolve()
    base = (root / sub).resolve()
    if p != base and base not in p.parents:
        raise Refused(f"{value!r} is outside {sub or 'the project'}")
    rel = p.relative_to(root.resolve()).as_posix()
    if any(rel == f or rel.startswith(f + "/") for f in FORBIDDEN):
        raise Refused(f"{value!r} is a private or protected folder")
    if p.is_dir() and any(p in (root / f).resolve().parents for f in FORBIDDEN):
        raise Refused(f"{value!r} contains a private or protected folder; name a subfolder instead")
    return p


def check_value(root, kind, value):
    if kind == "int":
        if not re.fullmatch(r"\d{1,7}", value):
            raise Refused(f"{value!r} is not a whole number")
    elif kind == "text":
        if not SAFE.match(value) or value.startswith("-"):
            raise Refused(f"unsafe value {value!r}")
    elif kind in ("file", "files"):
        if not inside(root, value).is_file():
            raise Refused(f"file not found: {value}")
    elif kind == "out":
        inside(root, value, "eval_results")
    elif kind == "kb":
        p = inside(root, value)
        if not p.name.startswith("kb_"):
            raise Refused(f"{value!r}: knowledge-base folders must be named kb_something")
    elif kind == "dir":
        if not inside(root, value).is_dir():
            raise Refused(f"folder not found: {value}")
    elif kind == "doc":
        p = inside(root, value, "documents")
        if not p.exists():
            raise Refused(f"not found: {value}")


def plan(job, root=ROOT):
    """Turn a job dict into (env, argv, timeout, kb_dir_to_back_up). Raises Refused if anything is off."""
    action = job.get("action")
    if action == "info":
        name = job.get("name")
        if name not in INFO:
            raise Refused(f"unknown info command {name!r}; allowed: {', '.join(INFO)}")
        return None, list(INFO[name]), 60, None
    if action == "test":
        f = job.get("file")
        if f not in TESTS:
            raise Refused(f"unknown test file {f!r}")
        env, extra = TESTS[f]
        return env, [f] + extra, 30 * 60, None
    if action not in ACTIONS:
        raise Refused(f"unknown action {action!r}; allowed: {', '.join(list(ACTIONS) + ['info', 'test', 'app_start', 'app_stop', 'app_status'])}")
    spec = ACTIONS[action]
    args = job.get("args", [])
    if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
        raise Refused("args must be a list of strings")
    flags, i, positional, kb = spec["flags"], 0, [], "kb_chroma"
    while i < len(args):
        a = args[i]
        if a.startswith("-"):
            if a not in flags:
                raise Refused(f"option {a} is not allowed for {action}")
            kind = flags[a]
            if kind is None:
                i += 1
                continue
            vals = []
            i += 1
            while i < len(args) and not args[i].startswith("-"):
                vals.append(args[i])
                i += 1
                if kind != "files":
                    break
            if not vals:
                raise Refused(f"option {a} needs a value")
            for v in vals:
                check_value(root, kind, v)
            if a == "--kb-dir":
                kb = vals[0]
        else:
            if "positional" not in spec:
                raise Refused(f"unexpected value {a!r}")
            check_value(root, spec["positional"], a)
            positional.append(a)
            i += 1
    if spec.get("positional") and not positional:
        raise Refused(f"{action} needs at least one file or folder")
    backup = None
    if spec.get("changes_kb") and "--list" not in args:
        backup = inside(root, kb)
    return spec["env"], [spec["script"]] + args, spec["timeout"], backup


# ------------------------------------------------------------------ running
def env_for(name):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)              # ROS 2 sets this; the conda envs must not see it
    env["PYTHONUNBUFFERED"] = "1"            # so the log fills in as the job runs
    if name:
        prefix = MINIFORGE / "envs" / name
        env["CONDA_PREFIX"] = str(prefix)
        env["CONDA_DEFAULT_ENV"] = name
        env["PATH"] = f"{prefix / 'bin'}:{env.get('PATH', '')}"
    return env


def argv_for(env, argv):
    return [str(MINIFORGE / "envs" / env / "bin" / "python")] + argv if env else argv


def back_up(kb_dir, root=ROOT):
    if not kb_dir.exists():
        return None
    dest = root / "backups" / f"{kb_dir.name}_{datetime.now():%Y%m%d_%H%M%S}"
    dest.parent.mkdir(exist_ok=True)
    shutil.copytree(kb_dir, dest)
    return dest


def stop_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(15)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass


def run_job(name, env, argv, timeout, log_path, cancel_file):
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(f"$ {' '.join(argv)}   (env: {env or 'none'})\n\n")
        log.flush()
        proc = subprocess.Popen(argv_for(env, argv), cwd=ROOT, env=env_for(env), stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        start = time.time()
        while proc.poll() is None:
            try:
                time.sleep(1)
            except KeyboardInterrupt:        # Ctrl+C in the runner also stops the job it is running
                stop_group(proc)
                raise
            if cancel_file.exists():
                stop_group(proc)
                cancel_file.rename(cancel_file.with_name(f"CANCEL_used_{datetime.now():%Y%m%d_%H%M%S}"))
                return "cancelled", proc.returncode
            if time.time() - start > timeout:
                stop_group(proc)
                return "timeout", proc.returncode
    return ("ok" if proc.returncode == 0 else "failed"), proc.returncode


# ------------------------------------------------------------------ the app (runs in the background)
def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def app_action(action, job, jobs, logs):
    pid_file = jobs / "app.pid"
    pid = int(pid_file.read_text()) if pid_file.exists() else None
    running = bool(pid and pid_alive(pid))
    if action == "app_status":
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{APP_PORT}", timeout=3)
            web = "answering"
        except Exception:
            web = "not answering"
        return "ok", f"process {'running (pid %d)' % pid if running else 'not running'}; web page {web}"
    if action == "app_stop":
        if not running:
            return "ok", "app was not running"
        os.killpg(pid, signal.SIGTERM)
        pid_file.rename(jobs / f"app.pid.stopped_{datetime.now():%Y%m%d_%H%M%S}")
        return "ok", f"stopped pid {pid}"
    if running:
        raise Refused(f"app already running (pid {pid}); stop it first")
    argv = ["school_app.py"]
    if job.get("kb_dir"):
        check_value(ROOT, "kb", job["kb_dir"])
        argv += ["--kb-dir", job["kb_dir"]]
    log_path = logs / f"app_{datetime.now():%Y%m%d_%H%M%S}.log"
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(argv_for("rag-assistant", argv), cwd=ROOT, env=env_for("rag-assistant"),
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    pid_file.write_text(str(proc.pid))
    return "ok", f"started pid {proc.pid}, log {log_path.relative_to(ROOT)}"


# ------------------------------------------------------------------ main loop
def unique(folder, stem):
    out, n = folder / f"{stem}.json", 2
    while out.exists():
        out, n = folder / f"{stem}_{n}.json", n + 1
    return out


def read_job(path):
    for _ in range(3):                       # the file may still be arriving from Windows
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            time.sleep(1)
    raise Refused("not valid JSON")


def handle(path, jobs, logs):
    name = re.sub(r"[^A-Za-z0-9_-]", "_", path.stem)[:60]
    running = jobs / "running" / path.name
    try:
        path.rename(running)
    except FileNotFoundError:            # the job was taken back out of the inbox before it started: skip it
        print(f"[{datetime.now():%H:%M:%S}] {name}: withdrawn before it started", flush=True)
        return
    record = {"job": name, "started": datetime.now().isoformat(timespec="seconds")}
    t0 = time.time()
    try:
        job = read_job(running)
        record["request"] = job
        if job.get("action") in ("app_start", "app_stop", "app_status"):
            record["status"], record["message"] = app_action(job["action"], job, jobs, logs)
        else:
            env, argv, timeout, kb = plan(job)
            if kb is not None:
                dest = back_up(kb)
                record["backup"] = str(dest.relative_to(ROOT)) if dest else "nothing to back up (folder did not exist)"
            log_path = unique(logs, name).with_suffix(".log")
            record["log"] = str(log_path.relative_to(ROOT))
            print(f"[{datetime.now():%H:%M:%S}] running {name}: {' '.join(argv)}", flush=True)
            record["status"], record["returncode"] = run_job(name, env, argv, timeout, log_path, jobs / "CANCEL")
    except Refused as e:
        record["status"], record["reason"] = "refused", str(e)
    except Exception as e:                   # never let one bad job stop the runner
        record["status"], record["reason"] = "runner error", f"{type(e).__name__}: {e}"
    record["finished"] = datetime.now().isoformat(timespec="seconds")
    record["seconds"] = round(time.time() - t0, 1)
    done = unique(jobs / "done", name)
    done.write_text(json.dumps(record, indent=1), encoding="utf-8")
    running.rename(done.with_suffix(".request"))
    with open(jobs / "history.jsonl", "a", encoding="utf-8") as h:
        h.write(json.dumps(record) + "\n")
    print(f"[{datetime.now():%H:%M:%S}] {name}: {record['status']} {record.get('reason', record.get('message', ''))}", flush=True)


def main():
    jobs, logs = ROOT / "jobs", ROOT / "logs"
    for d in (jobs / "inbox", jobs / "running", jobs / "done", logs):
        d.mkdir(parents=True, exist_ok=True)
    lock = jobs / "runner.pid"
    if lock.exists() and pid_alive(int(lock.read_text() or 0)):
        sys.exit(f"Another job runner is already running (pid {lock.read_text()}).")
    lock.write_text(str(os.getpid()))
    for stale in (jobs / "running").glob("*.json"):   # left over from a crash or a frozen PC
        stale.rename(unique(jobs / "done", stale.stem + "_INTERRUPTED"))
    for env in ENVS:
        if not (MINIFORGE / "envs" / env / "bin" / "python").exists():
            print(f"WARNING: conda env {env} not found under {MINIFORGE}/envs")
    print(f"Job runner ready in {ROOT}. Watching jobs/inbox/ ... (Ctrl+C to stop)", flush=True)
    try:
        while True:
            for path in sorted((jobs / "inbox").glob("*.json"), key=lambda p: p.stat().st_mtime):
                handle(path, jobs, logs)
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nStopped. If the app was started by a job it keeps running; to stop it:  kill -- -$(cat jobs/app.pid)")
    finally:
        if lock.exists() and lock.read_text() == str(os.getpid()):
            lock.rename(jobs / "runner.pid.last")


if __name__ == "__main__":
    main()
