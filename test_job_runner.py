"""Tests for job_runner.py: it must accept the allowed jobs and refuse everything else.
Run:  python3 test_job_runner.py   (standard library only; any env works)"""
import json, os, tempfile
from pathlib import Path
import job_runner as jr

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
    else:
        failed += 1
        print("FAIL:", name)


def refused(job, root):
    try:
        jr.plan(job, root)
        return False
    except jr.Refused:
        return True


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for d in ("eval_results", "kb_chroma", "staging", "documents/random", "documents/personal_tests", "chroma_db", "ground_truth"):
        (root / d).mkdir(parents=True)
    for f in ("gold_real2.json", "eval_results/a.json", "eval_results/b.json", "documents/random/report2.pdf",
              "documents/personal_tests/scan.pdf", "kb_chroma/chroma.sqlite3"):
        (root / f).write_text("x")

    # ---- allowed jobs
    env, argv, _, kb = jr.plan({"action": "evaluate", "args": ["--retrieval-only", "--gold", "gold_real2.json"]}, root)
    check("evaluate retrieval-only accepted", env == "rag-assistant" and argv[0] == "evaluate.py" and kb is None)
    _, argv, _, _ = jr.plan({"action": "evaluate", "args": ["--model", "qwen2.5:14b", "--ids", "6,19,49", "--out", "eval_results/q.json"]}, root)
    check("model name with colon and id list accepted", "qwen2.5:14b" in argv and "6,19,49" in argv)
    _, argv, _, _ = jr.plan({"action": "evaluate", "args": ["--compare", "eval_results/a.json", "eval_results/b.json"]}, root)
    check("--compare takes several files", argv[-2:] == ["eval_results/a.json", "eval_results/b.json"])
    env, argv, _, _ = jr.plan({"action": "convert", "args": ["documents/random/report2.pdf"]}, root)
    check("convert runs in doc-convert", env == "doc-convert" and argv == ["convert_docs.py", "documents/random/report2.pdf"])
    _, argv, _, _ = jr.plan({"action": "convert", "args": ["documents/random/report2.pdf", "--pages-per-part", "40"]}, root)
    check("convert accepts --pages-per-part", argv[-2:] == ["--pages-per-part", "40"])
    _, _, _, kb = jr.plan({"action": "publish", "args": ["--only", "report2.json"]}, root)
    check("publish backs up kb_chroma", kb == (root / "kb_chroma").resolve())
    _, _, _, kb = jr.plan({"action": "publish", "args": ["--list"]}, root)
    check("publish --list needs no backup", kb is None)
    _, argv, _, _ = jr.plan({"action": "test", "file": "test_table_tools.py"}, root)
    check("test_table_tools gets its ground_truth argument", argv == ["test_table_tools.py", "ground_truth"])
    _, argv, timeout, _ = jr.plan({"action": "info", "name": "gpu"}, root)
    check("info gpu", argv == ["nvidia-smi"] and timeout == 60)

    # ---- refused jobs
    check("unknown action", refused({"action": "shell", "args": ["rm -rf /"]}, root))
    check("unknown info name", refused({"action": "info", "name": "rm"}, root))
    check("unknown test file", refused({"action": "test", "file": "evil.py"}, root))
    check("--approve is for people", refused({"action": "publish", "args": ["--approve", "x.json"]}, root))
    check("--remove is for people", refused({"action": "publish", "args": ["--remove", "x.json"]}, root))
    check("unknown flag", refused({"action": "evaluate", "args": ["--delete-everything"]}, root))
    check("shell characters", refused({"action": "evaluate", "args": ["--model", "llama;rm -rf ~"]}, root))
    check("value that looks like a flag", refused({"action": "evaluate", "args": ["--group", "--x"]}, root))
    check("path escaping the project", refused({"action": "evaluate", "args": ["--gold", "../../etc/passwd"]}, root))
    check("absolute path", refused({"action": "evaluate", "args": ["--gold", "/etc/passwd"]}, root))
    check("results outside eval_results", refused({"action": "evaluate", "args": ["--out", "school_app.py"]}, root))
    check("personal chroma_db as kb", refused({"action": "evaluate", "args": ["--kb-dir", "chroma_db"]}, root))
    check("kb folder not named kb_", refused({"action": "evaluate", "args": ["--kb-dir", "staging"]}, root))
    check("personal_tests never converted", refused({"action": "convert", "args": ["documents/personal_tests/scan.pdf"]}, root))
    check("a normal documents subfolder is fine", not refused({"action": "convert", "args": ["documents/random"]}, root))
    check("whole documents folder refused (it holds personal_tests)", refused({"action": "convert", "args": ["documents"]}, root))
    check("project root refused as a folder", refused({"action": "publish", "args": ["--staging", "."]}, root))
    check("convert outside documents", refused({"action": "convert", "args": ["staging"]}, root))
    check("convert with no file", refused({"action": "convert", "args": []}, root))
    check("missing gold file", refused({"action": "evaluate", "args": ["--gold", "nope.json"]}, root))
    check("option without value", refused({"action": "evaluate", "args": ["--gold"]}, root))
    check("non-number for --limit", refused({"action": "evaluate", "args": ["--limit", "5; ls"]}, root))
    check("args not a list", refused({"action": "evaluate", "args": "--retrieval-only"}, root))

    # ---- backup makes a copy and leaves the original alone
    dest = jr.back_up(root / "kb_chroma", root)
    check("backup copied", dest is not None and (dest / "chroma.sqlite3").read_text() == "x")
    check("original kept", (root / "kb_chroma" / "chroma.sqlite3").exists())
    check("missing kb: nothing to back up", jr.back_up(root / "kb_missing", root) is None)

    # ---- env: ROS's PYTHONPATH never reaches the conda envs
    os.environ["PYTHONPATH"] = "/opt/ros/humble/lib/python3.10/site-packages"
    e = jr.env_for("rag-assistant")
    check("PYTHONPATH removed", "PYTHONPATH" not in e and e["PATH"].startswith(str(jr.MINIFORGE / "envs" / "rag-assistant")))

    # ---- one full job through handle(), with a refused job (nothing gets run)
    jobs, logs = root / "jobs", root / "logs"
    for d in (jobs / "inbox", jobs / "running", jobs / "done", logs):
        d.mkdir(parents=True, exist_ok=True)
    (jobs / "inbox" / "bad.json").write_text(json.dumps({"action": "shell", "args": ["ls"]}))
    jr.handle(jobs / "inbox" / "bad.json", jobs, logs)
    rec = json.loads((jobs / "done" / "bad.json").read_text())
    check("refused job recorded", rec["status"] == "refused" and not list((jobs / "inbox").iterdir()))
    check("history written", (jobs / "history.jsonl").read_text().count("\n") == 1)

print(f"{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
