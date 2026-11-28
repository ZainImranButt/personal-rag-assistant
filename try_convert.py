import sys, time, pathlib
from docling.document_converter import DocumentConverter

SRC = pathlib.Path("documents")
OUT = pathlib.Path("converted")
OUT.mkdir(exist_ok=True)

converter = DocumentConverter()   # downloads models on first run (a few minutes)

for f in sorted(SRC.iterdir()):
    if f.suffix.lower() not in {".pdf", ".docx"}:
        continue
    t0 = time.time()
    result = converter.convert(str(f))
    doc = result.document
    (OUT / f"{f.stem}.md").write_text(doc.export_to_markdown(), encoding="utf-8")
    for i, table in enumerate(doc.tables, start=1):
        try:
            df = table.export_to_dataframe(doc)
        except TypeError:
            df = table.export_to_dataframe()
        df.to_csv(OUT / f"{f.stem}_table{i}.csv", index=False)
    print(f"{f.name}: {len(doc.tables)} tables, {time.time()-t0:.0f}s")
