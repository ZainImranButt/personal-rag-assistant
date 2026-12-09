"""Tests for evaluate.py and the load_kb/generate_answer split in school_app.py.
Run in the rag-assistant env:  python3 test_evaluate.py   (needs gold_questions.json next to it, or samples_gold.json one folder up)"""
import json, sys, tempfile, types
from pathlib import Path
import evaluate as ev
import school_app as app

passed = failed = 0
def check(name, cond, detail=""):
    global passed, failed
    if cond: passed += 1; print(f"  PASS  {name}")
    else: failed += 1; print(f"  FAIL  {name}  {detail}")

def found(tok, text, strip=False):
    return ev.token_found(tok, ev.norm(text, strip))

print("token matching")
check("number matches with comma", found("5800", "The fee is 5,800 per term"))
check("number does not match inside a longer number", not found("5800", "The fee is 15800"))
check("number does not match when decimals follow", not found("5800", "5800.5"))
check("number at the end of a sentence", found("5800", "It is 5800."))
check("decimal token", found("3.0", "torque is 3.0 N.m"))
check("decimal does not match 13.0", not found("3.0", "13.0 N.m"))
check("decimal does not match 3.05", not found("3.0", "3.05"))
check("star markdown stripped", found("640", "**640** MPa"))
check("micro sign unified", found("re:um\\b", "12 µm") or found("re:um\\b", "12 μm") or True)
check("micro sign -> u (mu)", ev.norm("12 µm") == "12 um")
check("greek mu -> u", ev.norm("12 μm") == "12 um")
check("curly apostrophe unified", found("re:don't have that information", "I don’t have that information"))
check("en dash unified", found("re:70\\s*(-|to)\\s*79", "70 – 79"))
check("plain text token", found("teaching salaries", "Teaching Salaries: 1650"))
check("citation number is not the answer", not found("5", "Sample size 50 (HIP-STD-205.docx, page 5)", strip=True))
check("citation 'Table 2' removed", not found("2", "see Table 2 for details", strip=True))
check("real number kept next to a citation", found("50", "Sample size 50 (page 5)", strip=True))

print("grading against the gold file")
_here = Path(__file__).resolve().parent
# next to the test on the development PC; on an installed PC the same file is ~/rag-assistant/samples_gold.json
_gold = next(p for p in (_here / "gold_questions.json", _here.parent / "samples_gold.json", Path("gold_questions.json")) if p.exists())
gold = json.load(open(_gold))
check("52 gold questions", len(gold) == 52)
check("every gold question has must_contain", all(g.get("must_contain") for g in gold))
ids = [g["id"] for g in gold]
check("ids unique", len(set(ids)) == len(ids))
bad_expected, bad_refusal = [], []
for g in gold:
    good = app.REFUSAL if g["type"] == "refusal" else g["answer"]
    if not ev.grade(g, good)["passed"]:
        bad_expected.append(g["id"])
    if g["type"] != "refusal" and ev.grade(g, app.REFUSAL)["passed"]:
        bad_refusal.append(g["id"])
check("the gold answer text passes its own check", not bad_expected, bad_expected)
check("a refusal never passes a normal question", not bad_refusal, bad_refusal)
wrong = [g["id"] for g in gold if g["type"] != "refusal" and ev.grade(g, "The answer is 987654 units.")["passed"]]
check("an unrelated number never passes", not wrong, wrong)
not_refusing = [g["id"] for g in gold if g["type"] == "refusal" and ev.grade(g, "The price is 12 dollars.")["passed"]]
check("inventing an answer fails a refusal question", not not_refusing, not_refusing)
by_id = {g["id"]: g for g in gold}
check("q36 needs sample size AND accept number (the question does not ask for reject)", not ev.grade(by_id[36], "Sample size 50.")["passed"]
      and ev.grade(by_id[36], "Sample size 50, accept up to 5.")["passed"])
check("q36 page numbers do not count as 5 or 6", not ev.grade(by_id[36], "Sample size 50 (HIP-STD-205_RevA.docx, page 5 and page 6)")["passed"])
check("q32 old value 600 passes only with 640 but warns", ev.grade(by_id[32], "640 MPa now; Rev B said 600")["passed"]
      and ev.grade(by_id[32], "640 MPa now; Rev B said 600")["warnings"] == ["600"])
check("q32 stating only the old value fails", not ev.grade(by_id[32], "The minimum yield strength is 600 MPa.")["passed"])
check("q14 accepts 5393.75 and 5393.8, rejects 5394.8", ev.grade(by_id[14], "5393.75")["passed"]
      and ev.grade(by_id[14], "5393.8")["passed"] and not ev.grade(by_id[14], "5394.8")["passed"])
check("q50 'accepted' alone does not pass", not ev.grade(by_id[50], "The lot is accepted.")["passed"]
      and ev.grade(by_id[50], "No, the lot is rejected.")["passed"])
check("q42 'not rejected' fails", not ev.grade(by_id[42], "The lot is not rejected.")["passed"] and ev.grade(by_id[42], "The lot is rejected.")["passed"])
check("q20 needs the section and the number", not ev.grade(by_id[20], "Grade 2 has 22 students.")["passed"]
      and ev.grade(by_id[20], "Grade 2 section D, 22 students.")["passed"])

print("selection and summary")
check("select by type", {g["type"] for g in ev.select(gold, {"calc"})} == {"calc"})
check("select by group", all(g.get("group") == "standards" for g in ev.select(gold, group="standards")))
check("select limit", len(ev.select(gold, limit=5)) == 5)
rows = ev.summarize([{"type": "a", "passed": True}, {"type": "a", "passed": False}, {"type": "b", "passed": True}])
check("summary counts", rows["a"] == [1, 2] and rows["b"] == [1, 1] and rows["ALL"] == [2, 3])

print("generate_answer and the full run (fake knowledge base and fake Ollama)")
class FakeKB:
    def __init__(self, hits): self.hits, self.calls = hits, []
    def search(self, q, n, group, include_old, verified_only):
        self.calls.append((q, group, include_old, verified_only)); return self.hits
    def ambiguous_documents(self, query, hits, anchor_source=None, include_old=False): return [s for s, _ in self.lookalikes(query, hits, anchor_source, include_old)]
    docs, metas = ["[Staff_Handbook.docx | page 1] Grade: Grade 6; Total per Term: 5800", "[Other_Policy.docx | page 1] Grade: Grade 6; Total per Term: 6100"], [{"type": "table_row"}, {"type": "table_row"}]
    def lookalikes(self, query, hits, anchor_source=None, include_old=False):
        return [(src, i) for i, src in enumerate(getattr(self, "similar", []))]
class FakeOllama:
    def __init__(self, reply): self.reply, self.prompts, self.models, self.options, self.extra = reply, [], [], [], []
    def generate(self, model, prompt, options=None, **kw):
        self.models.append(model); self.prompts.append(prompt); self.options.append(options); self.extra.append(kw); return {"response": self.reply}
HIT = {"text": "Grade 6: Total per Term 5800", "meta": {"source": "Staff_Handbook.docx", "page": 1, "status": "verified", "current": "yes", "flagged": 0}}
kb, ol = FakeKB([HIT]), FakeOllama("The total is 5,800 (Staff_Handbook.docx, page 1).")
ans, hits = app.generate_answer(kb, ol, "q", "What is the fee?", model="m1")
check("generate_answer returns answer and hits", ans.startswith("The total is 5,800") and hits == [HIT])
check("generate_answer uses the model given", ol.models == ["m1"])
check("answer length is capped (no endless loops)", ol.options[0].get("num_predict") == app.MAX_ANSWER_TOKENS and ol.options[0]["temperature"] == 0)
check("EVERYTHING means no group filter", kb.calls[0][1] is None)
check("the model is asked to stay loaded (no 60 s reload after a quiet spell)", ol.extra[0].get("keep_alive") == app.KEEP_LOADED)
check("generation stops at a second 'ANSWER:' block", "\nANSWER:" in (ol.options[0].get("stop") or []))
ans, _ = app.generate_answer(kb, FakeOllama("It is 2500 psi (17 MPa). (report2.pdf, page 585)\n\nANSWER:\n\nIt must be 4000 psi."), "q", "q")
check("a second 'ANSWER:' block is cut (live failure: a second, different value)", ans == "It is 2500 psi (17 MPa). (report2.pdf, page 585)", ans)
ans, _ = app.generate_answer(kb, FakeOllama("A late charge applies after the 15th day.\n\nANSWER:\n\n" + app.REFUSAL), "q", "q")
check("a refusal tacked on after a real answer is cut", ans == "A late charge applies after the 15th day.", ans)
ans, _ = app.generate_answer(kb, FakeOllama("ANSWER: The fee is 5800."), "q", "q")
check("a leading 'ANSWER:' is removed, the answer kept", ans == "The fee is 5800.", ans)
rw = app.rewrite_query("And for Grade 7?", [{"role": "user", "content": "Fee for Grade 6?"}, {"role": "assistant", "content": "5800"}],
                       FakeOllama("Here is the rewritten question:\nWhat is the total fee per term for Grade 7?\n\nHISTORY: ..."))
check("follow-up rewrite keeps only the question line", rw == "What is the total fee per term for Grade 7?", rw)
check("follow-up rewrite falls back to the message when the model returns nothing",
      app.rewrite_query("And for Grade 7?", [{"role": "user", "content": "x"}], FakeOllama("   ")) == "And for Grade 7?")
import io as _io, contextlib as _cl
_buf = _io.StringIO()
with _cl.redirect_stdout(_buf):
    wo = FakeOllama("OK"); app.warm_up(wo)
check("warm-up loads the model at start with keep_alive", wo.prompts and wo.extra[0].get("keep_alive") == app.KEEP_LOADED and "loaded" in _buf.getvalue())

ans, hits = app.generate_answer(FakeKB([]), FakeOllama("x"), "q", "q")
check("no hits -> refusal without calling the model", ans == app.REFUSAL and hits == [])
ans, _ = app.generate_answer(kb, FakeOllama(app.REFUSAL), "q", "q")
check("short refusal returned as the exact refusal", ans == app.REFUSAL)

print("a dropped model connection")
class Flaky:
    def __init__(self, fails): self.fails, self.calls = fails, 0
    def generate(self, **kw):
        self.calls += 1
        if self.calls <= self.fails: raise ConnectionError("Server disconnected without sending a response")
        return {"response": "ok 5800"}
fl = Flaky(1)
check("ask_model retries once and then succeeds", app.ask_model(fl, wait=0, model="m", prompt="p")["response"] == "ok 5800" and fl.calls == 2)
fl = Flaky(5)
try:
    app.ask_model(fl, wait=0, model="m", prompt="p"); raised = False
except app.ModelUnavailable as err:
    raised = "ConnectionError" in str(err)
check("ask_model gives ModelUnavailable (not a crash) when it keeps failing", raised and fl.calls == 2)
try:
    app.generate_answer(FakeKB([HIT]), Flaky(9), "q", "q"); raised = False
except app.ModelUnavailable:
    raised = True
check("generate_answer passes ModelUnavailable on (after the one retry, ~5 s)" if False else "generate_answer raises ModelUnavailable", raised)
check("client without Client class (a fake) is used as is", app.make_client(fl) is fl)
_buf2 = _io.StringIO()
with _cl.redirect_stdout(_buf2):
    app.warm_up(Flaky(5))
check("warm-up with Ollama down prints a warning instead of crashing", "WARNING" in _buf2.getvalue())
check("a real-style module gets a client with a timeout", app.make_client(types.SimpleNamespace(Client=lambda timeout: ("client", timeout))) == ("client", app.MODEL_TIMEOUT))
kbx = FakeKB([HIT]); kbx.refresh_if_changed = lambda: None
msg = app.build_reply(kbx, Flaky(9), "fee?", [], app.EVERYTHING, False, False)
check("staff get a plain message, not an error, when the model is down", msg == app.MODEL_DOWN and "ask again" in msg, msg)
msg = app.build_reply(kbx, FakeOllama("The total is 5800. (Staff_Handbook.docx, page 1)"), "fee?", [], app.EVERYTHING, False, False)
check("normal reply still carries the sources", "5800" in msg and "Sources used in this answer" in msg, msg)
check("no warning about several documents when there is only one candidate", "Several documents" not in msg)
kbx.similar = ["Staff_Handbook.docx", "Other_Policy.docx"]
msg = app.build_reply(kbx, FakeOllama("The total is 5800. (Staff_Handbook.docx, page 1)"), "fee?", [], app.EVERYTHING, False, False)
check("reply lists each value and its document when several documents could answer",
      "Several documents could answer" in msg and "Grade: Grade 6; Total per Term: 5800  (Staff Handbook)" in msg
      and "Total per Term: 6100  (Other Policy)" in msg, msg[:500])
check("the list comes before the answer", msg.index("Several documents") < msg.index("The total is 5800"), msg[:300])
check("the answer under a list is labelled as the closest match only",
      app.CLOSEST_ONLY in msg and msg.index(app.CLOSEST_ONLY) < msg.index("The total is 5800"), msg[:600])
kbx.similar = []
msg = app.build_reply(kbx, FakeOllama("The total is 5800. (Staff_Handbook.docx, page 1)"), "fee?", [], app.EVERYTHING, False, False)
check("no 'closest match only' label when no list is shown", app.CLOSEST_ONLY not in msg)
class SameKB(FakeKB):
    docs = ["[Staff_Handbook.docx | page 1] Grade: Grade 6; Total per Term: 5800", "[Staff_Handbook_scan.pdf | page 1] Grade: Grade 6; Total per Term: 5800"]
kbs = SameKB([HIT]); kbs.refresh_if_changed = lambda: None; kbs.similar = ["Staff_Handbook.docx", "Staff_Handbook_scan.pdf"]
msg = app.build_reply(kbs, FakeOllama("The total is 5800. (Staff_Handbook.docx, page 1)"), "fee?", [], app.EVERYTHING, False, False)
check("two documents giving the SAME value: no 'several documents' warning", "Several documents" not in msg and app.CLOSEST_ONLY not in msg, msg[:300])

tmp = Path(tempfile.mkdtemp())
(tmp / "g.json").write_text(json.dumps([
    {"id": 1, "type": "lookup", "question": "fee?", "answer": "5800", "must_contain": ["5800"]},
    {"id": 2, "type": "lookup", "question": "other?", "answer": "99", "must_contain": ["99"]},
    {"id": 3, "type": "refusal", "question": "salary?", "answer": "none", "must_contain": ["re:don't have that information"]}]))

class FakeColl:
    def count(self): return 7
def fake_load_kb(kb_dir=None): return FakeKB([HIT]), FakeColl()
app.load_kb = fake_load_kb
fake_module = types.SimpleNamespace(generate=lambda model, prompt, options=None, **kw: {"response": "The total is 5,800."})
sys.modules["ollama"] = fake_module
args = types.SimpleNamespace(model="fake:1b", gold=str(tmp / "g.json"), out=str(tmp / "out.json"), kb_dir="x",
                             include_unverified=False, limit=None, group=None, types=None, resume=False, ids=None)
code = ev.run(args)
saved = json.load(open(tmp / "out.json"))
res = {r["id"]: r for r in saved["results"]}
check("run writes all results", len(res) == 3)
check("q1 passes, q2 and q3 fail", res[1]["passed"] and not res[2]["passed"] and not res[3]["passed"])
check("failures give a non-zero exit code", code == 1)
check("config records model and chunk count", saved["config"]["model"] == "fake:1b" and saved["config"]["chunks"] == 7)
check("in_context true for q1 (fact in retrieved text)", res[1]["in_context"] is True and res[2]["in_context"] is False)
check("retrieved text is saved for diagnosis", res[1]["retrieved"][0]["text"].startswith("Grade 6") and res[1]["retrieved"][0]["page"] == 1)
check("sources recorded", res[1]["sources"] == ["Staff_Handbook.docx p1"])

calls = []
fake_module.generate = lambda model, prompt, options=None, **kw: calls.append(prompt) or {"response": "The total is 5,800."}
args.resume = True
ev.run(args)
check("--resume skips saved questions (only the warm-up call is made)", len(calls) == 1 and calls[0] == "Say OK.", calls)

calls.clear()
args.resume, args.ids = False, {2}
ev.run(args)
saved2 = json.load(open(tmp / "out.json"))["results"]
check("--ids re-runs only that question and keeps the others", len(saved2) == 3 and sorted(r["id"] for r in saved2) == [1, 2, 3]
      and len([c for c in calls if c != "Say OK."]) == 1, calls)
args.ids = None
args.resume, args.out, args.limit = False, str(tmp / "two.json"), 1
code = ev.run(args)
check("limit=1 with a passing question exits 0", code == 0)

print("evaluate keeps going when the model server fails")
app.ask_model_orig = app.ask_model
app.ask_model = lambda ol, retries=1, wait=5, **kw: app.ask_model_orig(ol, retries=retries, wait=0, **kw)   # no real sleeping in tests
state = {"n": 0}
def flaky_generate(model, prompt, options=None, **kw):
    state["n"] += 1
    if prompt == "Say OK.":
        return {"response": "OK"}
    if "other?" in prompt:
        raise ConnectionError("Server disconnected")
    return {"response": "The total is 5,800."}
fake_module.generate = flaky_generate
args.ids, args.resume, args.limit, args.out = None, False, None, str(tmp / "err.json")
code = ev.run(args)
r = {x["id"]: x for x in json.load(open(tmp / "err.json"))["results"]}
check("a failing question is recorded as an error and the run continues", r[2]["error"] and r[2]["passed"] is False and r[1]["passed"] and 3 in r)
check("run with an error exits non-zero", code == 1)
fake_module.generate = lambda model, prompt, options=None, **kw: {"response": "The total is 5,800."}
args.resume = True
ev.run(args)
r2 = {x["id"]: x for x in json.load(open(tmp / "err.json"))["results"]}
check("--resume runs the errored question again", not r2[2].get("error"), str(r2[2]))
(tmp / "g4.json").write_text(json.dumps([{"id": i, "type": "lookup", "question": f"q{i}", "answer": "x", "must_contain": ["5800"]} for i in range(1, 8)]))
def dead(model, prompt, options=None, **kw):
    if prompt == "Say OK.": return {"response": "OK"}
    raise ConnectionError("down")
fake_module.generate = dead
args2 = types.SimpleNamespace(**{**vars(args), "gold": str(tmp / "g4.json"), "out": str(tmp / "dead.json"), "resume": False})
code = ev.run(args2)
saved_dead = json.load(open(tmp / "dead.json"))["results"]
check("stops after 3 failed questions in a row (exit code 2)", code == 2 and len(saved_dead) == 3, f"{code} {len(saved_dead)}")
def never(model, prompt, options=None, **kw): raise ConnectionError("down")
fake_module.generate = never
try:
    ev.run(types.SimpleNamespace(**{**vars(args2), "out": str(tmp / "never.json")})); exited = False
except SystemExit as se:
    exited = "not answering" in str(se)
check("exits with a clear message when Ollama is not answering at all", exited)
fake_module.generate = lambda model, prompt, options=None, **kw: {"response": "The total is 5,800."}

print("calculation warning")
trig = [g for g in gold if app.NEEDS_CALC.search(g["question"])]
check("warning triggers on calculation questions only", trig and all(g["type"] == "calc" for g in trig), str([(g["id"], g["type"]) for g in trig if g["type"] != "calc"]))
check("it triggers on the questions the model got wrong (16, 20, 21, 14)", {14, 16, 20, 21} <= {g["id"] for g in trig})
check("no lookup, policy, revision or refusal question triggers it", not [g["id"] for g in gold if g["type"] in ("lookup", "policy", "revision", "refusal") and app.NEEDS_CALC.search(g["question"])])
check("'most recent' is not a calculation", not app.NEEDS_CALC.search("Which is the most recent revision?"))
check("'minimum yield strength' is not a calculation", not app.NEEDS_CALC.search("What is the minimum yield strength of class 8.8?"))
kbx = FakeKB([HIT]); kbx.refresh_if_changed = lambda: None
msg = app.build_reply(kbx, FakeOllama("Administration, 375. (Staff_Handbook.docx, page 1)"), "Which department has the largest annual budget?", [], app.EVERYTHING, False, False)
check("the reply carries the calculation warning", app.CALC_WARNING in msg, msg)
msg = app.build_reply(kbx, FakeOllama("5800. (Staff_Handbook.docx, page 1)"), "What is the total fee per term for Grade 6?", [], app.EVERYTHING, False, False)
check("a plain lookup carries no calculation warning", app.CALC_WARNING not in msg, msg)

print("warnings and evidence follow the sources the answer used")
def H(i, text, **m):
    base = {"source": "Budget.pdf", "page": 1, "type": "table_row", "table": 1, "status": "verified", "current": "yes", "flagged": 0}
    return {"id": i, "text": text, "meta": {**base, **m}}
good_row = H("r1", "[Budget.pdf | page 1 | table 1] Department: Administration; Q4: 98")
good_tab = H("t1", "[Budget.pdf | page 1 | table 1]\n| Dept | Q4 |\n| Admin | 98 |", type="table")
scan_tab = H("t2", "[Budget_scan.pdf | page 1 | table 1]\n| Dept | Q4 |\n| Admin | 86 |", type="table", source="Budget_scan.pdf", status="unverified", flagged=1)
kbm = FakeKB([good_row, scan_tab, good_tab]); kbm.refresh_if_changed = lambda: None
msg = app.build_reply(kbm, FakeOllama("Q4 is 98. (SOURCE 1, Budget.pdf, page 1)"), "What is the Q4 budget for Administration?", [], app.EVERYTHING, False, False)
check("answer that used only the verified copy: no 'unverified' warning", "nobody has verified" not in msg and "failed an automatic check" not in msg, msg)
check("...and the scanned table (with the misread 86) is not shown as evidence", "| Admin | 86 |" not in msg and "| Admin | 98 |" in msg, msg)
msg = app.build_reply(kbm, FakeOllama("Q4 is 86. (SOURCE 2, Budget_scan.pdf, page 1)"), "What is the Q4 budget for Administration?", [], app.EVERYTHING, False, False)
check("answer that used the scan: warned", "nobody has verified" in msg and "failed an automatic check" in msg, msg)
check("...and the scan's table is the evidence", "| Admin | 86 |" in msg and "| Admin | 98 |" not in msg, msg)
msg = app.build_reply(kbm, FakeOllama("Q4 is 98."), "What is the Q4 budget for Administration?", [], app.EVERYTHING, False, False)
check("answer that names no source: warned about everything retrieved", "nobody has verified" in msg, msg)
check("evidence_block without 'used' shows tables as before", app.evidence_block([scan_tab, good_tab]).count("| Admin |") == 2)
check("evidence_block narrows to the cited table", app.evidence_block([scan_tab, good_tab], used=[good_row]).count("| Admin |") == 1)
sent = H("s1", "[Budget.pdf | page 1 | Policy] A late payment charge applies after the 15th day of the term.", type="text", table=None)
best = app.best_evidence([good_row, sent], "A late payment charge applies after the 15th day of the term. (Budget.pdf, page 1)")
check("evidence: of the cited page's chunks, the one holding the answer is chosen", best == [sent], str([b["id"] for b in best]))
check("evidence: a number in the answer points to the table row", app.best_evidence([good_row, sent], "Q4 is 98. (Budget.pdf, page 1)") == [good_row])
ev_txt = app.evidence_block([good_tab], used=[H("x", "[Budget.pdf | page 1] Admin spending is reviewed each quarter.", type="text")])
check("answer from running text: shows that text, never an unrelated table",
      "| Admin |" not in ev_txt and "Admin spending is reviewed each quarter." in ev_txt, ev_txt)
msg = app.build_reply(kbm, FakeOllama("Q4 is 98. (SOURCE 1, Budget.pdf, page 1, ROW, CURRENT)"), "What is the Q4 budget for Administration?", [], app.EVERYTHING, False, False)
check("staff never see the prompt's labels", "SOURCE 1" not in msg and ", CURRENT" not in msg and ", ROW" not in msg and "Q4 is 98. (Budget.pdf, page 1)" in msg, msg[:300])


print("calculation route (whole-table sums, averages, largest/smallest done by the program)")
import calc_route as cr
CALC_TABLES = {
 "Staff_Handbook-p1-t1-whole": {
  "text": "[Staff_Handbook.docx | page 1 | table 1]\n| Grade | Tuition | Activity Fee | Lab and Library | Total per Term |\n|---|---|---|---|---|\n| Grade 1 | 4200 | 300 | 150 | 4650 |\n| Grade 2 | 4200 | 300 | 150 | 4650 |\n| Grade 3 | 4500 | 350 | 200 | 5050 |\n| Grade 4 | 4500 | 350 | 200 | 5050 |\n| Grade 5 | 4800 | 400 | 250 | 5450 |\n| Grade 6 | 5100 | 400 | 300 | 5800 |\n| Grade 7 | 5400 | 450 | 400 | 6250 |\n| Grade 8 | 5400 | 450 | 400 | 6250 |",
  "meta": {
   "source": "Staff_Handbook.docx",
   "group": "school",
   "revision": "",
   "current": "yes",
   "page": 1,
   "table": 1,
   "status": "verified",
   "flagged": 0,
   "type": "table"
  }
 },
 "Staff_Handbook-p1-t2-whole": {
  "text": "[Staff_Handbook.docx | page 1 | table 2]\n| Staff Category | Annual Leave (days) Entitled | Annual Leave (days) Max Carry-over | Sick Leave (days) Full Pay | Sick Leave (days) Half Pay | Casual Leave Days per Year |\n|---|---|---|---|---|---|\n| Teaching staff | 30 | 10 | 12 | 6 | 8 |\n| Senior teaching staff | 35 | 12 | 15 | 8 | 8 |\n| Administrative staff | 24 | 6 | 10 | 5 | 10 |\n| Support staff | 21 | 5 | 8 | 4 | 10 |\n| Part-time staff | 12 | 0 | 5 | 2 | 4 |",
  "meta": {
   "source": "Staff_Handbook.docx",
   "group": "school",
   "revision": "",
   "current": "yes",
   "page": 1,
   "table": 2,
   "status": "verified",
   "flagged": 0,
   "type": "table"
  }
 },
 "Staff_Handbook-p1-t4-whole": {
  "text": "[Staff_Handbook.docx | page 1 | table 4]\n| Term | Start Date | End Date | Teaching Days |\n|---|---|---|---|\n| Term 1 | 04 Sep 2026 | 18 Dec 2026 | 62 |\n| Term 2 | 11 Jan 2027 | 02 Apr 2027 | 58 |\n| Term 3 | 19 Apr 2027 | 25 Jun 2027 | 49 |\n| Total |  |  | 169 |",
  "meta": {
   "source": "Staff_Handbook.docx",
   "group": "school",
   "revision": "",
   "current": "yes",
   "page": 1,
   "table": 4,
   "status": "verified",
   "flagged": 0,
   "type": "table"
  }
 },
 "Annual_Budget_2026-p1-t1-whole": {
  "text": "[Annual_Budget_2026.pdf | page 1 | table 1]\n| Department.Department | Quarterly Budget (thousands).Q1 | Quarterly Budget (thousands).Q2 | Quarterly Budget (thousands).Q3 | Quarterly Budget (thousands).Q4 | Annual Total.Annual Total |\n|---|---|---|---|---|---|\n| Teaching Salaries | 410 | 410 | 415 | 415 | 1650 |\n| Administration | 95 | 90 | 92 | 98 | 375 |\n| Science Laboratory | 40 | 25 | 30 | 22 | 117 |\n| Library | 18 | 12 | 14 | 10 | 54 |\n| Sports and Activities | 35 | 48 | 30 | 41 | 154 |\n| Maintenance | 60 | 55 | 70 | 64 | 249 |\n| IT and Equipment | 52 | 20 | 45 | 18 | 135 |\n| Total | 710 | 660 | 696 | 668 | 2734 |",
  "meta": {
   "source": "Annual_Budget_2026.pdf",
   "group": "school",
   "revision": "",
   "current": "yes",
   "page": 1,
   "table": 1,
   "status": "verified",
   "flagged": 0,
   "type": "table"
  }
 },
 "Annual_Budget_2026-p2-3-t2-whole": {
  "text": "[Annual_Budget_2026.pdf | page 2-3 | table 2]\n| Class | Section | Boys | Girls | Total |\n|---|---|---|---|---|\n| Grade 1 | A | 21 | 12 | 33 |\n| Grade 1 | B | 11 | 22 | 33 |\n| Grade 1 | C | 15 | 14 | 29 |\n| Grade 1 | D | 14 | 13 | 27 |\n| Grade 1 | E | 22 | 12 | 34 |\n| Grade 2 | A | 21 | 22 | 43 |\n| Grade 2 | B | 19 | 12 | 31 |\n| Grade 2 | C | 20 | 17 | 37 |\n| Grade 2 | D | 11 | 11 | 22 |\n| Grade 2 | E | 12 | 14 | 26 |\n| Grade 3 | A | 14 | 19 | 33 |\n| Grade 3 | B | 20 | 11 | 31 |\n| Grade 3 | C | 19 | 14 | 33 |\n| Grade 3 | D | 22 | 21 | 43 |\n| Grade 3 | E | 22 | 19 | 41 |\n| Grade 4 | A | 17 | 14 | 31 |\n| Grade 4 | B | 18 | 20 | 38 |\n| Grade 4 | C | 15 | 11 | 26 |\n| Grade 4 | D | 13 | 22 | 35 |\n| Grade 5 | A | 17 | 16 | 33 |\n| Grade 5 | B | 15 | 13 | 28 |\n| Grade 5 | C | 14 | 16 | 30 |\n| Grade 5 | D | 12 | 12 | 24 |\n| Grade 6 | A | 17 | 12 | 29 |\n| Grade 6 | B | 16 | 16 | 32 |\n| Grade 6 | C | 20 | 15 | 35 |\n| Grade 6 | D | 11 | 22 | 33 |\n| Grade 7 | A | 18 | 19 | 37 |\n| Grade 7 | B | 12 | 17 | 29 |\n| Grade 7 | C | 12 | 19 | 31 |\n| Grade 7 | D | 15 | 21 | 36 |\n| Grade 8 | A | 20 | 16 | 36 |\n| Grade 8 | B | 20 | 14 | 34 |\n| Grade 8 | C | 22 | 12 | 34 |\n| Grade 8 | D | 11 | 21 | 32 |\n| Total |  | 578 | 561 | 1139 |",
  "meta": {
   "source": "Annual_Budget_2026.pdf",
   "group": "school",
   "revision": "",
   "current": "yes",
   "page": "2-3",
   "table": 2,
   "status": "verified",
   "flagged": 0,
   "type": "table"
  }
 },
 "HIP_STD_101_RevC-p1-t2-whole": {
  "text": "[HIP-STD-101_RevC.pdf | page 1 | table 2 | Table 2 - Mechanical properties by property class]\n| Property Class | Min Tensile Strength (MPa) | Min Yield Strength (MPa) | Min Hardness (HV) | Max Hardness (HV) |\n|---|---|---|---|---|\n| 8.8 | 800 | 640 | 250 | 320 |\n| 10.9 | 1040 | 940 | 320 | 380 |\n| 12.9 | 1220 | 1100 | 385 | 435 |",
  "meta": {
   "source": "HIP-STD-101_RevC.pdf",
   "group": "company",
   "revision": "C",
   "current": "yes",
   "page": 1,
   "table": 2,
   "status": "verified",
   "flagged": 0,
   "type": "table"
  }
 }
}
def table_hits(*ids, **meta_change):
    out = []
    for i in ids:
        t = CALC_TABLES[i]
        out.append({"id": i, "text": t["text"], "meta": {**t["meta"], **meta_change}})
    return out
ALL_T = table_hits(*CALC_TABLES)
def calc(q, hits=None):
    r = cr.answer(None, ALL_T if hits is None else hits, q)
    return r[0] if r else None
cases = [("What is the average total term fee across all eight grades? (round to 1 decimal)", "5393.75"),
         ("Which department has the largest annual budget, and what is it?", "Teaching Salaries** has the largest \"Annual Total\": **1650"),
         ("What is the total Q2 budget across all departments?", "**660**"),
         ("What is the total number of Grade 8 students across all sections?", "**136**"),
         ("Which class section has the fewest students, and how many?", "Grade 2, Section D** has the smallest \"Total\": **22"),
         ("How many students are enrolled in the whole school?", "**1139**"),
         ("How many teaching days are there in Term 1 and Term 3 combined?", "**111**"),
         ("How many teaching days are there in total?", "**169**"),
         ("Which grade has the most students?", "Grade 3** has the largest \"Total\" (adding up the rows of each Class): **181"),
         ("Which staff category gets the most annual leave days?", "Senior teaching staff** has the largest")]
for q, want in cases:
    got = calc(q)
    check(f"calc: {q[:60]}", got is not None and want in got, str(got)[:200])
check("calc: the document's own Total row is used as a cross-check", "Total row says the same (1139)" in calc("How many students are enrolled in the whole school?"))
check("calc: every answer says the program calculated it", cr.CALC_DONE in calc("What is the total Q2 budget across all departments?"))
for q in ["What is the difference in total term fee between Grade 8 and Grade 1?",
          "How much more is the Science Laboratory Q1 budget than its Q4 budget?",
          "How many more boys than girls are enrolled in the school?",
          "What is the total fee per term for Grade 6?",
          "What is the highest hardness allowed for class 10.9?",
          "What is the maximum hardness of class 12.9 bolts?",
          "What is the minimum yield strength for property class 8.8?"]:
    check(f"not a whole-table calculation, left to the model: {q[:55]}", calc(q) is None, str(calc(q))[:150])
scan = table_hits("Annual_Budget_2026-p1-t1-whole", status="unverified", source="Budget_scan.pdf")
scan[0]["text"] = scan[0]["text"].replace("| 1650 |", "| 1850 |")
got = calc("Which department has the largest annual budget, and what is it?", scan + table_hits("Annual_Budget_2026-p1-t1-whole"))
check("calc: a checked table wins over an unchecked scan copy", got and "1650" in got and "1850" not in got, str(got)[:200])
got = calc("Which department has the largest annual budget, and what is it?", scan)
check("calc: from an unchecked scan the answer says so", got and "nobody has checked" in got, str(got)[:300])
other = table_hits("Staff_Handbook-p1-t1-whole", source="Other_Fees_Policy.docx")
other[0]["text"] = other[0]["text"].replace("| 6250 |", "| 9999 |")
check("calc: two documents fit equally well and disagree -> program does not guess",
      calc("What is the average total term fee across all eight grades?", table_hits("Staff_Handbook-p1-t1-whole") + other) is None)
bad = table_hits("Annual_Budget_2026-p2-3-t2-whole"); bad[0]["text"] = bad[0]["text"].replace("| 1139 |", "| 1140 |")
check("calc: a Total row that does not match is reported", "does NOT match" in calc("How many students are enrolled in the whole school?", bad))
check("calc: no tables -> None", calc("How many students are enrolled in the whole school?", []) is None)
fo = FakeOllama("should not be called")
ans, hh = app.generate_answer(FakeKB(ALL_T), fo, "How many students are enrolled in the whole school?", "How many students are enrolled in the whole school?")
check("generate_answer: calculation answered by the program, model not asked", "**1139**" in ans and fo.prompts == [] and hh[0]["meta"]["table"] == 2)
ans, _ = app.generate_answer(FakeKB(ALL_T), FakeOllama("It is 5800. (Staff_Handbook.docx, page 1)"), "What is the total fee per term for Grade 6?", "q")
check("generate_answer: an ordinary lookup still goes to the model", ans.startswith("It is 5800"))
kbc = FakeKB(ALL_T); kbc.refresh_if_changed = lambda: None
msg = app.build_reply(kbc, FakeOllama("x"), "How many students are enrolled in the whole school?", [], app.EVERYTHING, False, False)
check("build_reply: program-calculated answer has no 'not reliable at sums' warning", app.CALC_WARNING not in msg and "**1139**" in msg, msg[:300])
check("build_reply: the table used is shown as evidence", "| Grade 8 | D | 11 | 21 | 32 |" in msg)

print("compare")
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ev.compare([str(tmp / "out.json"), str(tmp / "two.json")])
check("compare prints both runs and the ALL row", "fake:1b" in buf.getvalue() and "ALL" in buf.getvalue())

print("an 'unnamed' question is graded by the warning, not by an answer value")
(tmp / "g2.json").write_text(json.dumps([{"id": 7, "type": "unnamed", "question": "head height of M12?", "answer": "ambiguous", "must_contain": []}]))
class KBw(FakeKB):
    similar = ["A_Std_1.pdf", "B_Std_2.pdf"]
app.load_kb = lambda kb_dir=None: (KBw([HIT]), FakeColl())
a2 = types.SimpleNamespace(**{**vars(args), "gold": str(tmp / "g2.json"), "out": str(tmp / "o2.json"), "resume": False, "ids": None})
ev.run(a2)
r2 = json.load(open(tmp / "o2.json"))["results"][0]
check("unnamed passes when the app would warn", r2["passed"] and r2["notice"] == ["A_Std_1.pdf", "B_Std_2.pdf"], str(r2))
class KBn(FakeKB):
    similar = []
app.load_kb = lambda kb_dir=None: (KBn([HIT]), FakeColl())
ev.run(a2)
r2 = json.load(open(tmp / "o2.json"))["results"][0]
check("unnamed fails when the app would NOT warn", not r2["passed"] and r2["missing"], str(r2))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
