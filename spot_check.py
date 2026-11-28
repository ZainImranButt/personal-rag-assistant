import sys, re, pathlib
import pandas as pd
from docling.document_converter import DocumentConverter

prefix = sys.argv[1]
matches = [f for f in pathlib.Path("documents").iterdir() if f.name.startswith(prefix)]
if not matches:
    sys.exit(f"No file in documents/ starts with '{prefix}'")
f = matches[0]
print("Converting:", f.name)

doc = DocumentConverter().convert(str(f)).document
out = pathlib.Path("converted"); out.mkdir(exist_ok=True)
safe = re.sub(r"\W+", "_", f.stem)
(out / f"{safe}.md").write_text(doc.export_to_markdown(), encoding="utf-8")
print(f"Found {len(doc.tables)} table(s)")

for i, t in enumerate(doc.tables, start=1):
    page = t.prov[0].page_no if t.prov else "?"
    try:
        df = t.export_to_dataframe(doc)
    except TypeError:
        df = t.export_to_dataframe()
    df.to_csv(out / f"{safe}_table{i}.csv", index=False)
    print(f"\n=== Table {i} (page {page}): {df.shape[0]} rows x {df.shape[1]} cols ===")
    print(df.to_string(max_colwidth=25))

    nums = df.apply(lambda c: pd.to_numeric(
        c.astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce"))
    first = df.iloc[:, 0].astype(str).str.lower()
    total_rows = list(df.index[first.str.contains("total")])
    if not total_rows:
        print("  (no 'Total' row, so no arithmetic check possible)")
    for r in total_rows:
        others = nums.drop(index=total_rows)
        for col in nums.columns[1:]:
            tv = nums.loc[r, col]
            s = others[col].sum(min_count=1)
            if pd.notna(tv) and pd.notna(s) and abs(s - tv) > 0.01:
                print(f"  CHECK FAILED column '{col}': rows add to {s:g} but Total says {tv:g}")
