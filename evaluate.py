"""
evaluate.py - run the gold questions through the real assistant and grade the answers.

Run (rag-assistant env, from the project folder, after publish_docs.py):
    python3 evaluate.py                          # all questions, current + verified documents only
    python3 evaluate.py --include-unverified     # also let it use scanned (unverified) data
    python3 evaluate.py --model qwen2.5:14b      # try another Ollama model
    python3 evaluate.py --compare eval_results/a.json eval_results/b.json   # side-by-side, no model run
    python3 evaluate.py --retrieval-only --kb-dir kb_scale --gold gold_scale.json   # search only: no model, takes seconds

It uses exactly the same search and prompt as the app (school_app.generate_answer), so a pass here
means the app gives that answer to staff. Each gold question lists the facts the answer must contain
("must_contain"). A question passes only if EVERY listed fact is in the answer.

What a pass does NOT prove: the answer contains the right number, not that the explanation around it
is right. Read a handful of answers yourself as well. Results are saved after every question, so an
interrupted run can continue with --resume.
"""
import argparse
import json
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path

REFUSAL_PHRASE = "don't have that information"
# Citations such as "page 3" or "Table 2" must not count as the number that was asked for.
_REF = re.compile(r"\b(?:pages?|p\.|sources?|tables?|clauses?)\s*\d+(?:[.\-–]\d+)*", re.I)


def norm(text, strip_refs=False):
    """Lower-case, unify dashes/apostrophes/micro sign, drop markdown stars and thousands commas."""
    t = str(text).lower()
    for a, b in (("−", "-"), ("–", "-"), ("—", "-"), ("’", "'"), ("‘", "'"),
                 ("µ", "u"), ("μ", "u"), ("*", ""), (" ", " ")):
        t = t.replace(a, b)
    if strip_refs:
        t = _REF.sub(" ", t)
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    return re.sub(r"\s+", " ", t)


def token_found(token, text):
    """text must already be norm()-ed.
    're:...'  -> regular expression;  a number such as 5800 or 3.0 -> whole number only
    (5800 does not match 15800 or 5800.5);  anything else -> plain substring."""
    token = token.lower()
    if token.startswith("re:"):
        return re.search(token[3:], text) is not None
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return re.search(r"(?<![\w.])" + re.escape(token) + r"(?!\d|\.\d)", text) is not None
    return token in text


def grade(item, answer):
    """Returns {passed, missing, warnings}. Every must_contain token has to be in the answer."""
    text = norm(answer, strip_refs=True)
    missing = [t for t in item.get("must_contain", []) if not token_found(t, text)]
    missing += [f"NOT {t}" for t in item.get("must_not_contain", []) if token_found(t, text)]   # e.g. a made-up value
    warnings = [t for t in item.get("warn_if_contains", []) if token_found(t, text)]
    return {"passed": not missing, "missing": missing, "warnings": warnings}


def in_context(item, hits):
    """Were the needed facts even in the text the model was shown? Separates retrieval from model failures."""
    text = norm(" ".join(h["text"] for h in hits))
    return all(token_found(t, text) for t in item.get("must_contain", []))


def ev_norm(text):
    return norm(text)


def locate_tokens(item):
    """The words that must all sit in ONE chunk of the right document ('locate'), else the answer's own facts."""
    return item.get("locate") or item.get("must_contain", [])


def find_rank(item, hits):
    """1-based position of the first retrieved chunk that is from the right document AND holds the needed row/sentence
    (every 'locate' word in the same chunk). None if the search did not bring it. A whole table counts, because
    the model is shown the whole table."""
    for k, h in enumerate(hits, start=1):
        if h["meta"].get("source") != item.get("source"):
            continue
        text = norm(h["text"])
        if all(token_found(t, text) for t in locate_tokens(item)):
            return k
    return None


def select(gold, types=None, group=None, limit=None, sample=None, seed=1):
    """sample=N picks N questions at random (the same N for the same seed), spread over the question types
    in proportion, so a quick run is not just the first type in the file."""
    out = [g for g in gold if (not types or g["type"] in types) and (not group or g.get("group") == group)]
    if sample and sample < len(out):
        import random
        rnd = random.Random(seed)
        by_type = OrderedDict()
        for g in out:
            by_type.setdefault(g["type"], []).append(g)
        picked = []
        for items in by_type.values():
            k = max(1, round(sample * len(items) / len(out)))
            picked += rnd.sample(items, min(k, len(items)))
        out = sorted(picked, key=lambda g: g["id"])
    return out[:limit] if limit else out


def summarize(results):
    """{type: [passed, total]} in first-seen order, plus an 'ALL' row."""
    rows = OrderedDict()
    for r in results:
        p = rows.setdefault(r["type"], [0, 0])
        p[0] += r["passed"]
        p[1] += 1
    rows["ALL"] = [sum(r["passed"] for r in results), len(results)]
    return rows


def print_summary(results, title=""):
    rows = summarize(results)
    print(f"\n=== {title or 'Results'} ===")
    for name, (p, n) in rows.items():
        print(f"  {name:<12} {p:>3}/{n:<3} {100 * p / n if n else 0:5.1f}%")


def print_failures(results):
    bad = [r for r in results if not r["passed"]]
    if not bad:
        print("\nNo failures.")
    else:
        warned_bad = [r for r in bad if r.get("notice") and r["type"] != "unnamed"]
        print(f"\n--- {len(bad)} failed ---")
        if warned_bad:
            print(f"({len(warned_bad)} of them came with the 'several documents could answer this' warning, so staff were told the answer may be from the wrong document: #{', #'.join(str(r['id']) for r in warned_bad)})")
        for r in bad:
            where = ""
            if r["type"] not in ("calc", "refusal", "cross-topic"):
                where = "  [needed fact was NOT in the retrieved text -> search problem]" if not r["in_context"] \
                    else "  [fact was in the retrieved text -> model problem]"
            if r.get("notice") and r["type"] != "unnamed":
                where += "  [the app warned that several documents could answer: a person would have to say which]"
            if r.get("error"):
                print(f"\n#{r['id']} ({r['type']}) {r['question']}\n  ERROR (the model server did not answer): {r['error']}")
                continue
            print(f"\n#{r['id']} ({r['type']}) {r['question']}\n  expected: {r['expected']}\n"
                  f"  missing : {r['missing']}{where}\n  got     : {r['answer'][:300].replace(chr(10), ' ')}")
    warned = [r for r in results if r["passed"] and r["warnings"]]
    if warned:
        print("\n--- passed, but mention something that may be an old value (read these) ---")
        for r in warned:
            print(f"#{r['id']} {r['question']}  -> mentions {r['warnings']}")


def compare(paths):
    runs = []
    for p in paths:
        d = json.load(open(p))
        label = d["config"].get("model", p) + ("+scans" if d["config"].get("include_unverified") else "")
        runs.append((label, {r["id"]: r for r in d["results"]}, d["results"]))
    ids = sorted({i for _, byid, _ in runs for i in byid})
    print("\n=== Pass rate by type ===")
    print(f"  {'type':<12}" + "".join(f"{n[:18]:>20}" for n, _, _ in runs))
    types = list(OrderedDict.fromkeys(r["type"] for _, _, rs in runs for r in rs)) + ["ALL"]
    for t in types:
        line = f"  {t:<12}"
        for _, _, rs in runs:
            s = summarize(rs).get(t)
            line += f"{(f'{s[0]}/{s[1]}  {100 * s[0] / s[1]:.0f}%' if s else '-'):>20}"
        print(line)
    print("\n=== Questions where the runs disagree ===")
    shown = 0
    for i in ids:
        marks = [("PASS" if byid[i]["passed"] else "fail") if i in byid else "-" for _, byid, _ in runs]
        if len(set(marks)) > 1:
            q = next(byid[i]["question"] for _, byid, _ in runs if i in byid)
            print(f"  #{i:<3} " + "  ".join(f"{m:<5}" for m in marks) + f"  {q}")
            shown += 1
    if not shown:
        print("  (none)")


def retrieval_run(kb, gold, n_results, progress_every=0):
    """Search only. For every answerable question: was the right chunk of the right document retrieved,
    and at which position? Refusal questions cannot be measured this way (nothing should be found) and are skipped."""
    results = []
    todo = [g for g in gold if g["type"] != "refusal"]
    t0 = time.time()
    for k, item in enumerate(todo, start=1):
        if progress_every and (k == 1 or k % progress_every == 0 or k == len(todo)):
            el = time.time() - t0
            print(f"  {k}/{len(todo)} searches, {el:.0f}s so far, {1000 * el / k:.0f} ms each"
                  f"{f', about {el / k * (len(todo) - k) / 60:.0f} min left' if k > 1 else ''}", flush=True)
        hits = kb.search(item["question"], n_results, None, False, True)   # same call generate_answer makes
        found = kb.lookalikes(item["question"], hits, item.get("source"))       # a correct answer cites the right document
        notice = [src for src, _ in found]
        complete = None
        if item["type"] == "unnamed":            # no single right answer: the reply must warn that several documents fit
            rank, ok = None, bool(notice)
            if "values" in item:                 # ... and list EVERY value and every document that holds one
                import school_app
                shown = ev_norm(" ".join(school_app.describe_lookalike(kb.docs[i], kb.metas[i], item["question"]) for _, i in found))
                missing = [v for v in item["values"] if not token_found(v, shown)]
                complete = {"ok": not missing and len(found) >= item["n_docs"], "missing_values": missing,
                            "documents": len(found), "expected_documents": item["n_docs"]}
        else:
            rank = find_rank(item, hits)
            ok = rank is not None
        results.append({"id": item["id"], "type": item["type"], "question": item["question"], "source": item.get("source"),
                        "rank": rank, "passed": ok, "notice": notice, "complete": complete,
                        "got": [f"{h['meta'].get('source')} ({h['meta'].get('type')})" for h in hits[:3]]})
    return results


def print_retrieval(results, label=""):
    rows = OrderedDict()
    for r in results:
        p = rows.setdefault(r["type"], [0, 0, 0])
        p[0] += r["rank"] == 1
        p[1] += r["passed"]
        p[2] += 1
    rows["ALL"] = [sum(r["rank"] == 1 for r in results), sum(r["passed"] for r in results), len(results)]
    named = [r for r in results if r["type"] != "unnamed"]
    false_alarms = [r for r in named if r.get("notice")]
    print(f"\n=== Search results{(' - ' + label) if label else ''} (was the right row of the right document found?) ===")
    print(f"  {'type':<10} {'found':>12} {'as best hit':>13}")
    for name, (first, found, n) in rows.items():
        print(f"  {name:<10} {found:>4}/{n:<4} {100 * found / n if n else 0:5.1f}% {100 * first / n if n else 0:>11.1f}%")
    if any(r["type"] == "unnamed" for r in results):
        print("  ('unnamed' = the question names no document; it passes when the reply warns that several documents fit)")
        checked = [r for r in results if r.get("complete")]
        if checked:
            print(f"  Lists complete (every different value AND every document that holds one): "
                  f"{sum(r['complete']['ok'] for r in checked)}/{len(checked)}")
    print(f"\n  'Several documents could answer this' warning shown on {len(false_alarms)} of {len(named)} questions that DO name "
          f"their document or product ({100 * len(false_alarms) / max(1, len(named)):.1f}% false alarms)")
    for t in OrderedDict.fromkeys(r["type"] for r in named):
        n_t = [r for r in named if r["type"] == t]
        k = sum(1 for r in n_t if r.get("notice"))
        if k:
            print(f"      {t}: {k}/{len(n_t)}")
    bad = [r for r in results if not r["passed"]]
    for r in bad[:25]:
        print(f"\n#{r['id']} ({r['type']}) {r['question']}\n  needed: {r['source']}\n  top hits: {'; '.join(r['got'])}")
    if len(bad) > 25:
        print(f"\n... and {len(bad) - 25} more (all are in the saved file)")


def run_retrieval(args):
    import school_app
    gold = select(json.load(open(args.gold)), args.types, args.group, args.limit, getattr(args, "sample", None), getattr(args, "seed", 1))
    print("Loading knowledge base...")
    kb, collection = school_app.load_kb(args.kb_dir)
    docs = len({m.get("source") for m in kb.metas})
    print(f"{collection.count()} chunks from {docs} documents. Running {len([g for g in gold if g['type'] != 'refusal'])} searches...")
    t0 = time.time()
    results = retrieval_run(kb, gold, school_app.N_RESULTS, progress_every=max(1, args.progress))
    secs = time.time() - t0
    print_retrieval(results, f"{docs} documents")
    print(f"\n{len(results)} searches in {secs:.1f}s ({1000 * secs / max(1, len(results)):.0f} ms each)")
    out = Path(args.out or f"eval_results/retrieval_{docs}docs.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": {"documents": docs, "chunks": collection.count(), "gold": args.gold}, "results": results},
                              indent=1, ensure_ascii=False))
    print(f"Saved: {out}")
    return 0 if all(r["passed"] for r in results) else 1


def run(args):
    import ollama
    import school_app

    gold = select(json.load(open(args.gold)), args.types, args.group, args.limit, getattr(args, "sample", None), getattr(args, "seed", 1))
    if args.ids:
        gold = [g for g in gold if g["id"] in args.ids]
    if not gold:
        sys.exit("No questions selected.")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    out_path = Path(args.out or f"eval_results/{safe}{'_unverified' if args.include_unverified else ''}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config = {"model": args.model, "include_unverified": args.include_unverified, "n_results": school_app.N_RESULTS,
              "num_ctx": school_app.NUM_CTX, "gold": args.gold}
    results = []
    if (args.resume or args.ids) and out_path.exists():
        results = [r for r in json.load(open(out_path))["results"] if not r.get("error")]   # errored ones run again
        if args.ids:                       # re-run these questions, keep every other saved answer
            results = [r for r in results if r["id"] not in args.ids]
        print(f"Keeping {len(results)} answers already saved in {out_path}")
    done = {r["id"] for r in results}

    print("Loading knowledge base...")
    kb, collection = school_app.load_kb(args.kb_dir)
    config["chunks"] = collection.count()
    print(f"{config['chunks']} chunks. Warming up {args.model} (first call loads it into memory)...")
    client = school_app.make_client(ollama)
    try:
        school_app.ask_model(client, retries=2, model=args.model, prompt="Say OK.", options={"num_ctx": school_app.NUM_CTX})
    except school_app.ModelUnavailable as err:
        sys.exit(f"Ollama is not answering: {err}\nCheck that it is running (ollama ps) and try again.")

    todo = [g for g in gold if g["id"] not in done]
    in_a_row = 0
    for k, item in enumerate(todo, start=1):
        t0 = time.time()
        query, alt = item["question"], None
        try:
            if item.get("history"):           # a follow-up: rewritten like the app does it, with the earlier turns
                query = school_app.rewrite_query(item["question"], item["history"], client)
            answer, hits = school_app.generate_answer(kb, client, query,
                                                      school_app.prompt_question(item["question"], query),
                                                      school_app.EVERYTHING, False, not args.include_unverified,
                                                      model=args.model)
            if item.get("history") and query != item["question"]:
                # the other choice, for comparison: the model given the question as typed vs as rewritten
                other = item["question"] if school_app.prompt_question(item["question"], query) == query else query
                alt_answer, _ = school_app.generate_answer(kb, client, query, other, school_app.EVERYTHING, False,
                                                           not args.include_unverified, model=args.model)
                alt = {"prompt_question": other, "answer": alt_answer, "passed": grade(item, alt_answer)["passed"]}
            error, in_a_row = None, 0
        except school_app.ModelUnavailable as err:
            answer, hits, error = "", [], str(err)
            in_a_row += 1
        notice = []
        if hits and not error and answer != school_app.REFUSAL:       # what the app's warning would say (same rule as build_reply)
            used = school_app.cited_hits(hits, answer) or hits
            notice = kb.ambiguous_documents(item["question"], hits, used[0]["meta"].get("source"), False)
        extra, numbers_warned = [], []          # what the app adds under the answer: "Also found", number warnings
        if hits and not error and answer != school_app.REFUSAL and school_app.calc_route.CALC_DONE not in answer:
            extra = [s for s, _ in school_app.multi_value.also_found(item["question"], answer, hits)]
            numbers_warned = school_app.number_warnings(item["question"], answer, school_app.cited_hits(hits, answer) or hits)
        if error:
            g = {"passed": False, "missing": item.get("must_contain", []), "warnings": []}
        elif item["type"] == "unnamed":      # no single right value: the reply has to warn that several documents fit
            g = {"passed": bool(notice), "missing": [] if notice else ["a warning that several documents fit"], "warnings": []}
        else:
            g = grade(item, answer)
        results.append({"id": item["id"], "type": item["type"], "question": item["question"],
                        "expected": item["answer"], "answer": answer, "passed": g["passed"], "error": error, "notice": notice,
                        "missing": g["missing"], "warnings": g["warnings"], "in_context": in_context(item, hits),
                        "also_found": extra, "number_warnings": numbers_warned,
                        **({"rewritten": query, "other_prompt": alt} if item.get("history") else {}),
                        # passed once the program's "Also found" quotes are read with the answer
                        "passed_with_also": g["passed"] or (bool(extra) and grade(item, answer + " " + " ".join(extra))["passed"]),
                        "sources": sorted({f"{h['meta'].get('source')} p{h['meta'].get('page')}" for h in hits}),
                        "retrieved": [{"source": h["meta"].get("source"), "page": h["meta"].get("page"),
                                       "type": h["meta"].get("type"), "text": h["text"][:600]} for h in hits],
                        "seconds": round(time.time() - t0, 1)})
        print(f"[{k}/{len(todo)}] #{item['id']:<3} {'ERROR' if error else 'PASS' if g['passed'] else 'FAIL'}  "
              f"{results[-1]['seconds']:>5.1f}s  {item['question'][:70]}", flush=True)
        out_path.write_text(json.dumps({"config": config, "results": results}, indent=1, ensure_ascii=False))
        if in_a_row >= 3:
            print(f"\nStopped: Ollama failed 3 questions in a row ({error}).\nFix it (ollama ps, nvidia-smi, free -h), "
                  f"then continue with:  python3 evaluate.py --resume")
            return 2

    print_summary(results, f"{args.model}{' (with unverified scans)' if args.include_unverified else ''}")
    rescued = [r for r in results if not r["passed"] and r.get("passed_with_also")]
    flagged_ok = [r for r in results if r["passed"] and (r.get("also_found") or r.get("number_warnings"))]
    print(f"\nComplete once the 'Also found' quotes are read too: {sum(r['passed'] or r.get('passed_with_also', False) for r in results)}"
          f"/{len(results)} (rescued: {', '.join('#' + str(r['id']) for r in rescued) or 'none'})")
    print(f"Correct answers that still got an extra note or number warning: {len(flagged_ok)}"
          f"{' (' + ', '.join('#' + str(r['id']) for r in flagged_ok) + ')' if flagged_ok else ''}")
    secs = sorted(r["seconds"] for r in results)
    print(f"\nTime per answer: median {secs[len(secs) // 2]:.1f}s, slowest {secs[-1]:.1f}s")
    print_failures(results)
    print(f"\nSaved: {out_path}")
    return 0 if all(r["passed"] for r in results) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="Ollama model (default: the app's model)")
    ap.add_argument("--gold", default="gold_questions.json")
    ap.add_argument("--out", default=None, help="results file (default eval_results/<model>.json)")
    ap.add_argument("--kb-dir", default="./kb_chroma")
    ap.add_argument("--include-unverified", action="store_true", help="allow scanned, unchecked data (default: verified only)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected questions")
    ap.add_argument("--group", default=None, help="only questions whose gold group matches, e.g. standards")
    ap.add_argument("--types", default=None, help="comma list: lookup,calc,policy,refusal,revision,cross-doc,cross-topic")
    ap.add_argument("--sample", type=int, default=None, help="a random sample of N questions, spread over the types")
    ap.add_argument("--seed", type=int, default=1, help="with --sample: same seed = same questions")
    ap.add_argument("--ids", default=None, help="re-run only these question ids, e.g. 6,19,49 (other saved answers are kept)")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run, keeping saved answers")
    ap.add_argument("--progress", type=int, default=25, help="with --retrieval-only: print speed every N searches")
    ap.add_argument("--retrieval-only", action="store_true", help="search only, no model: is the right row retrieved? (fast)")
    ap.add_argument("--compare", nargs="+", metavar="RESULTS.json", help="compare saved runs; does not run any model")
    args = ap.parse_args()
    if args.compare:
        compare(args.compare)
        return 0
    import school_app
    args.model = args.model or school_app.OLLAMA_MODEL
    school_app.OLLAMA_MODEL = args.model       # follow-ups are rewritten by the model under test too
    args.types = set(args.types.split(",")) if args.types else None
    args.ids = {int(i) for i in args.ids.split(",")} if args.ids else None
    return run_retrieval(args) if args.retrieval_only else run(args)


if __name__ == "__main__":
    sys.exit(main())
