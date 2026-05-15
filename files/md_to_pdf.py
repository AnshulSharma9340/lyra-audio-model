"""Convert the design + dataset markdown docs into PDFs."""
import markdown
from xhtml2pdf import pisa
from pathlib import Path

CSS = """
@page { size: A4; margin: 1.6cm 1.8cm; }
body { font-family: Helvetica, Arial, sans-serif; font-size: 10pt; color: #222; line-height: 1.45; }
h1 { font-size: 20pt; color: #1a1a1a; border-bottom: 2px solid #333; padding-bottom: 4px; margin-top: 0; }
h2 { font-size: 14pt; color: #1a1a1a; margin-top: 18px; border-bottom: 1px solid #bbb; padding-bottom: 2px; }
h3 { font-size: 11.5pt; color: #2a2a2a; margin-top: 14px; }
h4 { font-size: 10.5pt; color: #333; margin-top: 12px; }
p  { margin: 6px 0; }
ul, ol { margin: 6px 0 6px 18px; }
li { margin: 2px 0; }
code { font-family: "Courier New", monospace; background: #f2f2f2; padding: 1px 3px; border-radius: 2px; font-size: 9pt; }
pre { background: #f5f5f5; border: 1px solid #ddd; padding: 8px; font-size: 8.5pt; font-family: "Courier New", monospace; white-space: pre-wrap; }
pre code { background: transparent; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9pt; }
th, td { border: 1px solid #bbb; padding: 5px 7px; vertical-align: top; text-align: left; }
th { background: #ececec; font-weight: bold; }
hr { border: 0; border-top: 1px solid #ccc; margin: 16px 0; }
strong { color: #111; }
a { color: #1a4d8f; text-decoration: none; }
blockquote { border-left: 3px solid #bbb; margin: 8px 0; padding: 4px 10px; color: #555; }
"""

def convert(md_path: Path, pdf_path: Path) -> None:
    md_text = md_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
    )
    full_html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>{CSS}</style></head>
<body>{html_body}</body></html>"""
    with open(pdf_path, "wb") as out:
        result = pisa.CreatePDF(src=full_html, dest=out, encoding="utf-8")
    if result.err:
        raise RuntimeError(f"PDF generation failed for {md_path} (errors={result.err})")
    print(f"wrote {pdf_path}")

if __name__ == "__main__":
    root = Path(__file__).parent
    for name in ("AUDIO_MODEL_DESIGN", "TRAINING_DATASETS"):
        convert(root / f"{name}.md", root / f"{name}.pdf")
