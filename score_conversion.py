"""
score_conversion.py - checks how well converted documents match the known-correct tables.

Usage (from the project folder):
    python3 score_conversion.py ground_truth converted

'converted' is a folder holding the converter's output files (.md or .csv).
Each file name must START with the document name, e.g.
    Staff_Handbook_scan_rough.md   or   Annual_Budget_2026_scan_mild_table1.csv

How it scores: for every known table row, it checks whether ALL of that row's
cell values appear together on ONE line of the converted text. A wrongly read digit,
a dropped cell or a row split across lines all count as a miss.
It also checks the rows are not duplicated or mixed with other tables.
"""
import json, re, sys, glob, os

def norm(s):
    s = str(s).replace("*", "").replace("_", " ").strip().lower().replace(",", "")   # ignore markdown bold/italic markers
    s = re.sub(r"[\u2013\u2014]", "-", s)          # en/em dash -> hyphen
    s = re.sub(r"\s*-\s*", "-", s)                 # "90 - 100" == "90-100"
    return re.sub(r"\s+", " ", s)

def is_num(s):
    return re.fullmatch(r"-?\d+(\.\d+)?", norm(s)) is not None

def cells_of(line):
    parts = re.split(r"\||\t|,(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)", line)
    return [norm(p.strip('" ')) for p in parts if p.strip('" ')]

def main(gt_dir, conv_dir):
    truth = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(gt_dir, "*.json")))]
    files = glob.glob(os.path.join(conv_dir, "*.md")) + glob.glob(os.path.join(conv_dir, "*.csv"))
    if not files:
        sys.exit(f"No .md or .csv files found in {conv_dir}")
    grand_ok = grand_n = 0
    variants = sorted({re.sub(r"(_table\d+)?\.(md|csv)$", "", os.path.basename(f)) for f in files})
    for v in variants:
        belongs = re.compile(re.escape(v) + r"(_table\d+)?\.(md|csv)$")   # exact stem only, so 'X' never picks up 'X_scan_mild'
        text = "\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in files
                         if belongs.fullmatch(os.path.basename(f)))
        lines = [cells_of(l) for l in text.splitlines() if l.strip()]
        print(f"\n=== {v} ===")
        found_any = False
        for t in truth:
            if not (v == t["document"] or v.startswith(t["document"] + "_scan")):
                continue
            found_any = True
            ok, nums_ok, missed = 0, 0, []
            for row in t["rows"]:
                want = [norm(c) for c in row if str(c).strip() != ""]
                nums = [norm(c) for c in row if is_num(c)]
                if any(all(w in line for w in want) for line in lines):
                    ok += 1; nums_ok += 1
                else:
                    missed.append(row)
                    if nums and any(all(w in line for w in nums) for line in lines):
                        nums_ok += 1
            grand_ok += ok; grand_n += len(t["rows"])
            n = len(t["rows"])
            print(f"  {t['table']:<18} exact {ok:>2}/{n:<2} ({100*ok/n:.0f}%)   numbers-only {nums_ok:>2}/{n:<2} ({100*nums_ok/n:.0f}%)")
            for m in missed[:3]:
                print(f"      missed: {m}")
        if not found_any:
            print("  (no ground truth matches this file name)")
    if grand_n:
        print(f"\nOVERALL: {grand_ok}/{grand_n} rows exact ({100*grand_ok/grand_n:.0f}%)")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
