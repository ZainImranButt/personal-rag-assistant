import time, pathlib, traceback
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (PdfPipelineOptions, EasyOcrOptions,
                                                TesseractCliOcrOptions, RapidOcrOptions)
from docling.document_converter import DocumentConverter, PdfFormatOption

FILES = sorted(pathlib.Path("documents").glob("*_scan_rough.pdf"))

def make_options(name):
    o = PdfPipelineOptions()
    o.do_ocr = True
    if name == "rapidocr_x2":
        o.images_scale = 2.0
        o.ocr_options = RapidOcrOptions()
    elif name == "easyocr":
        o.ocr_options = EasyOcrOptions(lang=["en"], force_full_page_ocr=True)
    elif name == "tesseract":
        o.ocr_options = TesseractCliOcrOptions(lang=["eng"], force_full_page_ocr=True)
    return o

for name in ["rapidocr_x2", "easyocr", "tesseract"]:
    out = pathlib.Path(f"converted_{name}")
    out.mkdir(exist_ok=True)
    try:
        conv = DocumentConverter(format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=make_options(name))})
        for f in FILES:
            t0 = time.time()
            doc = conv.convert(str(f)).document
            (out / f"{f.stem}.md").write_text(doc.export_to_markdown(), encoding="utf-8")
            for i, table in enumerate(doc.tables, start=1):
                try:
                    df = table.export_to_dataframe(doc)
                except TypeError:
                    df = table.export_to_dataframe()
                df.to_csv(out / f"{f.stem}_table{i}.csv", index=False)
            print(f"[{name}] {f.name}: {len(doc.tables)} tables, {time.time()-t0:.0f}s")
    except Exception:
        print(f"[{name}] FAILED:")
        traceback.print_exc(limit=3)
