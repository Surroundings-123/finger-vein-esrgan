import sys
from pathlib import Path

pdfs = {
    "眼部遮挡": r"d:\科技成果转化创新大赛\专利\一种眼部遮挡检测方法及系统\201910343779X.pdf",
    "鼻咽癌": r"d:\科技成果转化创新大赛\专利\一种基于注意力和图卷积的多模态鼻咽癌图像分割方法\2022108171991.pdf",
    "阴道管": r"d:\科技成果转化创新大赛\专利\一种用于阴道管的协同分割方法和系统\2024119153905.pdf",
}
outdir = Path(r"C:\Users\hj\Documents\Trae-CN\default\patents")
outdir.mkdir(parents=True, exist_ok=True)

def extract_text(path):
    for mod, fn in [("pypdf", "pdf"), ("pdfplumber", "plumber"), ("fitz", "mupdf")]:
        try:
            if mod == "pypdf":
                from pypdf import PdfReader
                r = PdfReader(path)
                return "\n\n".join((p.extract_text() or "") for p in r.pages)
            elif mod == "pdfplumber":
                import pdfplumber
                with pdfplumber.open(path) as pdf:
                    return "\n\n".join((p.extract_text() or "") for p in pdf.pages)
            elif mod == "fitz":
                import fitz
                doc = fitz.open(path)
                return "\n\n".join(page.get_text() for page in doc)
        except Exception as e:
            last = f"{mod}: {e}"
    return f"ERROR: {last}"

for name, path in pdfs.items():
    txt = extract_text(path)
    out = outdir / f"{name}.txt"
    out.write_text(txt, encoding="utf-8")
    print(f"[OK] {name}: {len(txt)} chars -> {out.name}")
