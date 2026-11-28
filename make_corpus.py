"""
make_corpus.py - generate a large pile of look-alike school and company documents, plus questions
with known answers, to find out where search starts to fail when there are hundreds of documents.

The documents are written straight into staging format (what convert_docs.py would produce for a clean
digital file), so nothing needs converting. They are deliberately confusing: many standards share the
same table layouts and many values repeat, old revisions sit next to current ones, and several policies
have the same title for different school sections and years.

    python3 make_corpus.py --out scale_staging --gold gold_scale.json --standards 100 --datasheets 40 --policies 60
    python3 publish_docs.py --staging scale_staging --kb-dir kb_scale        # a separate database
    python3 evaluate.py --kb-dir kb_scale --gold gold_scale.json --retrieval-only

The topics "uniform", "salary" and "price" never appear in any document, so questions about them must be refused.
Document numbers start at HIP-STD-401 and HIP-DS-701, so they never collide with real files (HIP-STD-101, HIP-STD-205, HIP-DS-310).
"""
import argparse
import json
import random
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd

import convert_docs as cd

FINISHES = ["Zinc Plated", "Hot Dip Galvanised", "Stainless A2", "Stainless A4", "Black Oxide", "Nickel Plated",
            "Phosphated", "Dacromet Coated"]
FAMILIES = ["Hex Bolt", "Hex Nut", "Flat Washer", "Socket Head Screw", "Anchor Bolt", "Stud Bolt", "Eye Bolt",
            "Carriage Bolt", "Set Screw", "Lock Washer", "Cable Gland", "Conduit Fitting"]
TIERS = ["Standard ", "Heavy Duty ", "Light Duty ", "Marine Grade "]   # every product name is unique: no name is a part of another
SIZES = ["M6", "M8", "M10", "M12", "M16", "M20", "M24", "M30"]
PITCH = {"M6": "1.00", "M8": "1.25", "M10": "1.50", "M12": "1.75", "M16": "2.00", "M20": "2.50", "M24": "3.00", "M30": "3.50"}
CLASSES = ["4.6", "5.8", "8.8", "10.9", "12.9"]
LOT_RANGES = [(2, 8), (9, 15), (16, 25), (26, 50), (51, 90), (91, 150), (151, 280), (281, 500), (501, 1200), (1201, 3200)]
SAMPLE_PLANS = [  # (sample size, accept) per lot range - four different plans, so the same lot size gives different answers
    [(2, 0), (3, 0), (5, 0), (8, 1), (13, 1), (20, 2), (32, 3), (50, 5), (80, 7), (125, 10)],
    [(3, 0), (5, 0), (8, 1), (13, 1), (20, 2), (32, 3), (50, 5), (80, 7), (125, 10), (200, 14)],
    [(2, 0), (3, 0), (5, 0), (8, 0), (13, 1), (20, 1), (32, 2), (50, 3), (80, 5), (125, 8)],
    [(4, 0), (6, 0), (10, 1), (15, 1), (24, 2), (36, 3), (56, 5), (90, 7), (140, 10), (220, 15)],
]
AUTHORS = ["R. Almeida", "T. Okafor", "S. Rahman", "L. Wagner", "M. Chen", "P. Novak"]
SECTIONS = ["Primary", "Middle", "Secondary", "Hostel", "Evening", "Kindergarten"]
YEARS = [2024, 2025, 2026]
TOPICS = ["Leave", "Fees", "Grading", "Attendance", "Transport", "Exams"]
REFUSAL_THINGS = ["unit price", "supplier name", "delivery time", "warranty period"]


def T(df, page, caption=""):
    return NS(prov=[NS(page_no=page)], export_to_dataframe=lambda doc=None: df, caption_text=lambda doc: caption)


def X(label, text, page=1):
    return NS(label=NS(value=label), text=text, prov=[NS(page_no=page)])


def safe(name):
    return re.sub(r"\W+", "_", Path(name).stem) + ".json"


class Corpus:
    def __init__(self, seed):
        self.rnd = random.Random(seed)
        self.packages = []      # (staging file name, package dict)
        self.gold = []
        self.std_sizes, self.std_classes, self.policy_topics = [], [], {}

    # ---------------------------------------------------------------- output helpers
    def add_doc(self, filename, doc, group, superseded):
        pkg = cd.build_package(doc, filename, "synthetic", group, superseded, False)
        self.packages.append((safe(filename), pkg))
        return pkg

    def q(self, kind, source, group, question, answer, must, warn=None, locate=None):
        """locate = the words that must ALL be in one chunk of `source` for the question to be answerable
        (the row's cells, or the sentence's key phrase). Used by evaluate.py --retrieval-only."""
        item = {"id": 1001 + len(self.gold), "type": kind, "document": source, "source": source, "group": group,
                "question": question, "answer": answer, "must_contain": must}
        if locate:
            item["locate"] = [str(x) for x in locate if str(x)]
        if warn:
            item["warn_if_contains"] = warn
        self.gold.append(item)

    # ---------------------------------------------------------------- company: product standards
    def standard_params(self, i):
        r = self.rnd
        sizes = sorted(r.sample(SIZES, r.randint(5, 7)), key=SIZES.index)
        base = 8 + r.randint(0, 6)
        dims = [[s, PITCH[s], str(base + 3 * SIZES.index(s) + r.randint(0, 2)), f"{3.0 + 1.4 * SIZES.index(s) + r.choice([0, 0.1, 0.2, 0.3]):.1f}",
                 f"{0.25 + 0.04 * SIZES.index(s) + r.choice([0, 0.01, 0.02]):.2f}"] for s in sizes]
        classes = sorted(r.sample(CLASSES, r.randint(3, 5)), key=CLASSES.index)
        jitter = 10 * r.randint(0, 6)
        props = []
        for c in classes:
            tens = {"4.6": 400, "5.8": 500, "8.8": 800, "10.9": 1040, "12.9": 1220}[c] + jitter
            yld = int(tens * {"4.6": 0.6, "5.8": 0.8, "8.8": 0.8, "10.9": 0.9, "12.9": 0.9}[c])
            hmin = {"4.6": 120, "5.8": 160, "8.8": 250, "10.9": 320, "12.9": 385}[c] + r.randint(0, 6)
            props.append([c, str(tens), str(yld), str(hmin), str(hmin + 60 + r.randint(0, 20))])
        plan = r.choice(SAMPLE_PLANS)
        sampling = [[f"{lo}-{hi}", str(n), str(ac), str(ac + 1)] for (lo, hi), (n, ac) in zip(LOT_RANGES, plan)]
        return {"dims": dims, "props": props, "sampling": sampling, "coating": r.choice([8, 10, 12, 15, 20, 25]),
                "approver": r.choice(AUTHORS), "year": 2019 + (i % 6)}

    def standard_doc(self, number, product, params, rev, history_revs, group="company", superseded=False):
        filename = f"{number}_Rev{rev}{'_SUPERSEDED' if superseded else ''}.pdf"
        hist = [[rv, f"{2019 + k * 2}-0{1 + k}-1{k}", "Initial release" if k == 0 else "Updated tables", params["approver"]]
                for k, rv in enumerate(history_revs)]
        dims = pd.DataFrame(params["dims"], columns=["Size", "Thread Pitch (mm)", "Head Width AF (mm)", "Head Height (mm)", "Length Tolerance (+/- mm)"])
        props = pd.DataFrame(params["props"], columns=["Property Class", "Min Tensile Strength (MPa)", "Min Yield Strength (MPa)", "Min Hardness (HV)", "Max Hardness (HV)"])
        samp = pd.DataFrame(params["sampling"], columns=["Lot Size", "Sample Size", "Accept (Ac)", "Reject (Re)"])
        revt = pd.DataFrame(hist, columns=["Revision", "Date", "Description of Change", "Approved By"])
        doc = NS(texts=[
            X("title", f"{number} {product} Specification"),
            X("text", f"Issued by Halden Industrial Products, Engineering Standards Office. Revision {rev}."),
            X("section_header", "1 Scope"),
            X("text", f"This standard specifies dimensions, mechanical properties and coating requirements for {product.lower()} supplied in sizes {', '.join(d[0] for d in params['dims'])}."),
            X("section_header", "2 Requirements"),
            X("text", f"Zinc or equivalent plating shall have a minimum coating thickness of {params['coating']} micrometres (um). Dimensions shall conform to Table 1 and mechanical properties to Table 2."),
            X("section_header", "3 Inspection"),
            X("text", "Lots shall be sampled in accordance with Table 3. A lot containing any critical defect shall be rejected."),
        ], tables=[T(dims, 1, f"Table 1 - Dimensions and tolerances of {product.lower()}"),
                   T(props, 1, "Table 2 - Mechanical properties by property class"),
                   T(samp, 2, "Table 3 - Sampling plan"),
                   T(revt, 2, "Revision history")])
        self.add_doc(filename, doc, group, superseded)
        return filename

    def make_standard(self, i):
        r = self.rnd
        tier = TIERS[(i // (len(FINISHES) * len(FAMILIES))) % len(TIERS)]
        product = f"{tier}{FINISHES[i % len(FINISHES)]} {FAMILIES[(i // len(FINISHES)) % len(FAMILIES)]}"
        number = f"HIP-STD-{401 + i}"
        params = self.standard_params(i)
        has_old = r.random() < 0.35
        rev = "C" if has_old else "A"
        old_file = old_params = None
        if has_old:
            old_params = json.loads(json.dumps(params))
            k = r.randrange(len(old_params["props"]))
            old_params["props"][k][2] = str(int(old_params["props"][k][2]) - 40)
            old_params["coating"] = max(5, params["coating"] - 2)
            old_file = self.standard_doc(number, product, old_params, "B", ["A", "B"], superseded=True)
        cur = self.standard_doc(number, product, params, rev, ["A", "B", "C"] if has_old else ["A"])
        self.std_sizes.append({d[0] for d in params["dims"]})
        self.std_classes.append({p[0] for p in params["props"]})
        self.questions_for_standard(number, product, params, old_params, cur)

    def questions_for_standard(self, number, product, p, old, cur):
        r, g = self.rnd, "company"
        d = r.choice(p["dims"])
        col, ci = r.choice([("head height", 3), ("thread pitch", 1), ("length tolerance", 4), ("head width AF", 2)])
        self.q("lookup", cur, g, f"What is the {col} of size {d[0]} in {number}?", d[ci], [d[ci]], locate=d)
        pr = r.choice(p["props"])
        pcol, pi = r.choice([("minimum tensile strength", 1), ("minimum yield strength", 2), ("maximum hardness", 4)])
        self.q("lookup", cur, g, f"According to {number}, what is the {pcol} of property class {pr[0]}?", pr[pi], [pr[pi]], locate=pr)
        k = r.randrange(len(LOT_RANGES))
        lo, hi = LOT_RANGES[k]
        lot = r.randint(lo, hi)
        row = p["sampling"][k]
        self.q("range", cur, g, f"Under {number} ({product}), what sample size and accept number apply to a lot of {lot} units?",
               f"sample {row[1]}, accept {row[2]}", [row[1], row[2]], locate=row)
        self.q("lookup", cur, g, f"What is the minimum coating thickness required by {number}?", f"{p['coating']} um", [str(p["coating"])], locate=["minimum coating thickness of", p["coating"]])
        if old:
            k2 = next(i for i in range(len(p["props"])) if p["props"][i][2] != old["props"][i][2])
            self.q("revision", cur, g, f"What is the current minimum yield strength of property class {p['props'][k2][0]} in {number}?",
                   p["props"][k2][2], [p["props"][k2][2]], warn=[old["props"][k2][2]], locate=p["props"][k2])
        # the same kinds of facts, asked the way staff really ask: by product name only, and as bare keywords
        d2, pr2 = r.choice(p["dims"]), r.choice(p["props"])
        k2_ = r.randrange(len(LOT_RANGES))
        lot2 = r.randint(*LOT_RANGES[k2_])
        row2 = p["sampling"][k2_]
        self.q("by_name", cur, g, f"What is the head height of size {d2[0]} for {product.lower()}?", d2[3], [d2[3]], locate=d2)
        self.q("by_name", cur, g, f"What is the minimum tensile strength of class {pr2[0]} {product.lower()}?", pr2[1], [pr2[1]], locate=pr2)
        self.q("by_name", cur, g, f"What sample size applies to a lot of {lot2} {product.lower()}?", row2[1], [row2[1]], locate=row2)
        self.q("keyword", cur, g, f"{number} {d2[0]} head height", d2[3], [d2[3]], locate=d2)
        self.q("keyword", cur, g, f"{number} class {pr2[0]} min yield", pr2[2], [pr2[2]], locate=pr2)
        self.q("refusal", cur, g, f"What is the {r.choice(REFUSAL_THINGS)} of the {product.lower()} in {number}?", "NOT IN DOCUMENTS", ["re:don't have that information"])

    # ---------------------------------------------------------------- company: datasheets
    def make_datasheet(self, i):
        r = self.rnd
        number = f"HIP-DS-{701 + i}"
        product = f"{FINISHES[(i * 3) % len(FINISHES)]} {FAMILIES[(i * 5) % len(FAMILIES)]}"
        tmax = r.choice([80, 100, 120, 150, 180])
        torque = r.choice([2.0, 2.5, 3.0, 4.5, 6.0, 8.0])
        rows = [["Operating temperature", "C", "-40", "", str(tmax)], ["Tightening torque", "N.m", f"{torque - 0.5:.1f}", f"{torque:.1f}", f"{torque + 0.5:.1f}"],
                ["Weight", "g", "", str(r.randint(20, 90)), ""], ["Pull-out force", "N", str(r.randint(150, 300)), str(r.randint(310, 400)), ""]]
        df = pd.DataFrame(rows, columns=["Parameter", "Unit", "Min", "Typ", "Max"])
        fn = f"{number}_{re.sub(r'[^A-Za-z]', '', product)}.pdf"
        doc = NS(texts=[X("title", f"{number} {product} Datasheet"), X("text", f"{product} for industrial enclosures. Meets the sampling requirements of the applicable HIP standard.")],
                 tables=[T(df, 1, "Technical data")])
        self.add_doc(fn, doc, "company", False)
        self.q("lookup", fn, "company", f"What is the maximum operating temperature in datasheet {number}?", f"{tmax} C", [str(tmax)], locate=["Operating temperature", tmax])
        self.q("lookup", fn, "company", f"What is the typical tightening torque in datasheet {number}?", f"{torque:.1f} N.m", [f"{torque:.1f}"], locate=["Tightening torque", f"{torque:.1f}"])
        self.q("refusal", fn, "company", f"What is the unit price in datasheet {number}?", "NOT IN DOCUMENTS", ["re:don't have that information"])

    # ---------------------------------------------------------------- school: policies
    def policy_content(self, topic, section, year):
        r = self.rnd
        if topic == "Leave":
            cats = ["Teaching staff", "Senior teaching staff", "Administrative staff", "Support staff", "Part-time staff"]
            rows = [[c, str(r.randint(12, 40)), str(r.randint(0, 12)), str(r.randint(4, 16)), str(r.randint(2, 8))] for c in cats]
            df = pd.DataFrame(rows, columns=["Staff Category", "Annual Leave (days)", "Max Carry-over (days)", "Full Pay Sick Leave (days)", "Half Pay Sick Leave (days)"])
            n = r.randint(2, 5)
            return df, f"Leave applications must be submitted {n} working days in advance. Half-pay sick leave begins only after full-pay sick leave is used up.", \
                ("lookup", rows[1], 1, f"How many days of annual leave do senior teaching staff get under the {section} Leave Policy {year}?", "senior teaching staff"), \
                ("text", f"How many working days in advance must leave applications be submitted under the {section} Leave Policy {year}?", str(n), "working days in advance")
        if topic == "Fees":
            grades = [f"Grade {k}" for k in range(1, 9)]
            rows = []
            for g in grades:
                t, a, l = r.choice(range(4000, 6000, 100)), r.choice(range(250, 500, 50)), r.choice(range(150, 400, 50))
                rows.append([g, str(t), str(a), str(l), str(t + a + l)])
            df = pd.DataFrame(rows, columns=["Grade", "Tuition", "Activity Fee", "Lab and Library", "Total per Term"])
            n = r.randint(7, 25)
            return df, f"Fees are due at the start of each term. A late payment charge applies after the {n}th day of the term.", \
                ("lookup", rows[5], 4, f"What is the total fee per term for Grade 6 under the {section} Fees Policy {year}?", "Grade 6"), \
                ("text", f"After which day of the term does the late payment charge apply under the {section} Fees Policy {year}?", str(n), "late payment charge")
        if topic == "Grading":
            cuts = sorted(r.sample(range(40, 96, 5), 4), reverse=True)
            names = ["A", "B", "C", "D"]
            rows, hi = [], 100
            for nm, c in zip(names, cuts):
                rows.append([nm, f"{c}-{hi}", f"{3.7 - 0.9 * names.index(nm):.1f}"])
                hi = c - 1
            rows.append(["F", f"0-{hi}", "0.0"])
            df = pd.DataFrame(rows, columns=["Grade", "Percentage Range", "Grade Points"])
            n = r.randint(33, 50)
            return df, f"Final grades are awarded from the percentage obtained across all assessments. The pass mark is {n} percent.", \
                ("lookup", rows[1], 1, f"What percentage range is grade B under the {section} Grading Policy {year}?", "grade B"), \
                ("text", f"What is the pass mark under the {section} Grading Policy {year}?", str(n), "pass mark")
        if topic == "Attendance":
            rows = [["3", "Verbal warning"], ["5", "Written notice to parents"], [str(r.randint(8, 12)), "Meeting with the head of section"], [str(r.randint(14, 20)), "Review of enrolment"]]
            df = pd.DataFrame(rows, columns=["Unexcused Absences (days)", "Action"])
            n = r.randint(75, 95)
            return df, f"Students must attend at least {n} percent of teaching days in each term.", \
                ("lookup", rows[2], 0, f"After how many unexcused absences is there a meeting with the head of section under the {section} Attendance Policy {year}?", "meeting"), \
                ("text", f"What minimum attendance is required under the {section} Attendance Policy {year}?", str(n), "teaching days in each term")
        if topic == "Transport":
            routes = ["North Route", "South Route", "East Route", "West Route", "City Route"]
            rows = [[rt, str(r.randint(20, 80)), str(r.randint(900, 2500))] for rt in routes]
            df = pd.DataFrame(rows, columns=["Route", "Distance (km)", "Monthly Fare"])
            n = r.randint(6, 9)
            return df, f"Buses leave the campus at {n} in the morning. Fares are paid monthly.", \
                ("lookup", rows[2], 2, f"What is the monthly fare for the East Route under the {section} Transport Policy {year}?", "East"), \
                ("text", f"At what hour do buses leave under the {section} Transport Policy {year}?", str(n), "Buses leave")
        comps = ["Quiz", "Assignment", "Midterm", "Final"]
        w = [r.choice([5, 10, 15]), r.choice([10, 15, 20]), 0, 0]
        w[2] = r.choice([20, 25, 30])
        w[3] = 100 - sum(w[:3])
        rows = [[c, str(x)] for c, x in zip(comps, w)]
        df = pd.DataFrame(rows, columns=["Component", "Weight (%)"])
        n = r.randint(2, 4)
        return df, f"A student may sit at most {n} resit examinations in one year.", \
            ("lookup", rows[3], 1, f"What is the weight of the Final in the {section} Exams Policy {year}?", "Final"), \
            ("text", f"How many resit examinations may a student sit in one year under the {section} Exams Policy {year}?", str(n), "resit examinations")

    def make_policy_pair(self, topic, section, years):
        """One document per year; every year but the newest is marked superseded."""
        for k, year in enumerate(sorted(years)):
            latest = k == len(years) - 1
            df, sentence, (kind, row, col, qtext, _), (_, qtext2, ans2, phrase) = self.policy_content(topic, section, year)
            fn = f"{section}_{topic}_Policy_{year}{'' if latest else '_SUPERSEDED'}.docx"
            doc = NS(texts=[X("title", f"{section} School {topic} Policy {year}"), X("section_header", "Policy"), X("text", sentence)],
                     tables=[T(df, 1, f"{topic} table {year}")])
            self.add_doc(fn, doc, "school", not latest)
            if latest:
                self.policy_topics[topic] = self.policy_topics.get(topic, 0) + 1
                self.q("lookup", fn, "school", qtext, row[col], [row[col]], locate=row)
                self.q("policy", fn, "school", qtext2, ans2, [ans2], locate=[phrase, ans2])
                self.q("refusal", fn, "school", f"What is the uniform requirement in the {section} {topic} Policy {year}?", "NOT IN DOCUMENTS", ["re:don't have that information"])


POLICY_GENERIC = {"Leave": "How many working days in advance must leave applications be submitted?",
                  "Fees": "After which day of the term does the late payment charge apply?",
                  "Grading": "What is the pass mark?", "Attendance": "What minimum attendance is required?",
                  "Transport": "At what hour do buses leave?", "Exams": "How many resit examinations may a student sit in one year?"}


DIM_COLUMNS = {"head height": "Head Height (mm)", "thread pitch": "Thread Pitch (mm)",
               "length tolerance": "Length Tolerance (+/- mm)", "head width AF": "Head Width AF (mm)"}
PROP_COLUMNS = {"minimum tensile strength": "Min Tensile Strength (MPa)", "minimum yield strength": "Min Yield Strength (MPa)",
                "maximum hardness": "Max Hardness (HV)"}
POLICY_PHRASE = {"Leave": "working days in advance", "Fees": "late payment charge", "Grading": "pass mark",
                 "Attendance": "teaching days in each term", "Transport": "Buses leave", "Exams": "resit examinations"}


def _pairs(chunk_text):
    body = chunk_text.split("] ", 1)[-1]
    return dict(p.split(": ", 1) for p in body.split("; ") if ": " in p)


def truth(c, kind, **kw):
    """(values, documents) that exist in the CURRENT documents for an unnamed question: every distinct value
    and the number of documents holding one. This is the 'all possible answers' list the reply must show."""
    values, docs = set(), set()
    for _, p in c.packages:
        if p["current"] != "yes":
            continue
        for ch in p["chunks"]:
            if kind == "dim" and ch["meta"]["type"] == "table_row":
                pr = _pairs(ch["text"])
                if pr.get("Size") == kw["size"] and kw["col"] in pr:
                    values.add(pr[kw["col"]]); docs.add(p["source"])
            elif kind == "prop" and ch["meta"]["type"] == "table_row":
                pr = _pairs(ch["text"])
                if pr.get("Property Class") == kw["cl"] and kw["col"] in pr:
                    values.add(pr[kw["col"]]); docs.add(p["source"])
            elif kind == "lot" and ch["meta"]["type"] == "table_row":
                pr = _pairs(ch["text"])
                lo_hi = re.fullmatch(r"(\d+)-(\d+)", pr.get("Lot Size", ""))
                if lo_hi and int(lo_hi.group(1)) <= kw["n"] <= int(lo_hi.group(2)):
                    values |= {pr["Sample Size"], pr["Accept (Ac)"]}; docs.add(p["source"])
            elif kind == "policy" and ch["meta"]["type"] == "text" and kw["phrase"] in ch["text"]:
                values.add(re.search(r"\d+", ch["text"].split("] ", 1)[-1]).group(0)); docs.add(p["source"])
    return sorted(values), len(docs)


def add_unnamed(c, min_docs=3):
    """Questions that name no document, where several documents hold different answers. The right behaviour is
    to say so (a notice listing the candidates); there is no single correct value to check."""
    asked = []
    for size in SIZES:
        if sum(size in s for s in c.std_sizes) >= min_docs:
            for col in DIM_COLUMNS:
                asked.append((f"What is the {col} of size {size}?", "dim", {"size": size, "col": DIM_COLUMNS[col]}))
    for cl in CLASSES:
        if sum(cl in s for s in c.std_classes) >= min_docs:
            for col in PROP_COLUMNS:
                asked.append((f"What is the {col} of property class {cl}?", "prop", {"cl": cl, "col": PROP_COLUMNS[col]}))
    for n in (7, 20, 60, 130, 400, 900, 2500):
        if len(c.std_sizes) >= min_docs:
            asked.append((f"What sample size and accept number apply to a lot of {n} units?", "lot", {"n": n}))
    for topic, q in POLICY_GENERIC.items():
        if c.policy_topics.get(topic, 0) >= min_docs:
            asked.append((q, "policy", {"phrase": POLICY_PHRASE[topic]}))
    for q, kind, kw in asked:
        values, n_docs = truth(c, kind, **kw)
        c.gold.append({"id": 1001 + len(c.gold), "type": "unnamed", "document": "several", "source": None, "group": "any",
                       "question": q, "answer": f"AMBIGUOUS - {n_docs} documents answer this with {len(values)} different values; the reply must list them",
                       "must_contain": [], "values": values, "n_docs": n_docs})


def build(out, standards, datasheets, policies, seed):
    c = Corpus(seed)
    for i in range(standards):
        c.make_standard(i)
    for i in range(datasheets):
        c.make_datasheet(i)
    combos = [(t, s) for s in SECTIONS for t in TOPICS]
    c.rnd.shuffle(combos)
    for t, s in combos[:policies]:
        c.make_policy_pair(t, s, YEARS[: c.rnd.choice([1, 2, 3])])
    add_unnamed(c)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, pkg in c.packages:
        (out / name).write_text(json.dumps(pkg, indent=1, ensure_ascii=False), encoding="utf-8")
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="scale_staging")
    ap.add_argument("--gold", default="gold_scale.json")
    ap.add_argument("--standards", type=int, default=100)
    ap.add_argument("--datasheets", type=int, default=40)
    ap.add_argument("--policies", type=int, default=30, help="number of (topic, section) policies; each has 1-3 yearly versions")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    c = build(args.out, args.standards, args.datasheets, args.policies, args.seed)
    Path(args.gold).write_text(json.dumps(c.gold, indent=1, ensure_ascii=False), encoding="utf-8")
    chunks = sum(len(p["chunks"]) for _, p in c.packages)
    cur = sum(1 for _, p in c.packages if p["current"] == "yes")
    print(f"{len(c.packages)} documents ({cur} current, {len(c.packages) - cur} superseded), {chunks} chunks -> {args.out}/")
    print(f"{len(c.gold)} questions -> {args.gold}")


if __name__ == "__main__":
    main()
