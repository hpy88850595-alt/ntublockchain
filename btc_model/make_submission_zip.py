"""Pack the final model segment_A (A3) into <Matric>.zip as required by the assignment ("4. Deliverables").

    python btc_model/make_submission_zip.py --matric G2503444D --leaderboard path/to/leaderboard.png

ZIP root (the 6 required files):
    notebook.ipynb   full pipeline (executed, with outputs)
    notebook.html    HTML export of the notebook (jupyter nbconvert)
    submission.csv   predictions (Timestamp, Prediction; 2,881 rows)
    model.pkl        trained models and post-processing parameters
    README.pdf       documentation: README.md + definition of all 156 features (docs/features_en.md)
    leaderboard.png  Kaggle leaderboard screenshot (provided by the student, --leaderboard)
Also included, so the notebook can be re-run: btc_model/, gemini_idea/ (leakage tests and alternative pipeline),
results/ (locked configurations and result tables), docs/, notebooks/, requirements.txt, train.csv.zip, test.csv,
sample_submission.csv. Building README.pdf needs pandoc and Chromium (documentation only).
"""
import argparse
import hashlib
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME = os.environ.get("CHROME", "/opt/pw-browsers/chromium")
FACTOR_DOC = ROOT / "docs" / "features_en.md"   # python btc_model/factor_doc.py --en

REQUIRED = ["notebook.ipynb", "notebook.html", "submission.csv", "model.pkl", "README.pdf"]
SUPPORT = ["README.md", "requirements.txt", "train.csv.zip", "test.csv", "sample_submission.csv", ".gitignore",
           "btc_model", "gemini_idea", "docs", "results", "notebooks"]
EXCLUDE_DIRS = {"__pycache__", "step1", ".ipynb_checkpoints", "catboost_info"}

CSS = """
body { font-family: "WenQuanYi Zen Hei", "Noto Sans CJK SC", sans-serif; font-size: 10.5pt; line-height: 1.5;
       color: #222; max-width: 100%; margin: 0; }
h1 { font-size: 18pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 14pt; border-bottom: 1px solid #aaa; padding-bottom: 2px; margin-top: 1.4em; }
h3 { font-size: 12pt; margin-top: 1.2em; }
table { border-collapse: collapse; margin: 0.6em 0; font-size: 8.5pt; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3px 6px; vertical-align: top; }
th { background: #f0f0f0; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; background: #f4f4f4; padding: 0 2px; }
pre { background: #f4f4f4; padding: 6px 8px; font-size: 8pt; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; }
a { color: #1a5fb4; text-decoration: none; }
@page { size: A4; margin: 16mm 14mm; }
"""


def readme_markdown():
    """README.md + appendix with the definition of all 156 features (Features Usage)."""
    appendix = FACTOR_DOC.read_text(encoding="utf-8")
    return ROOT.joinpath("README.md").read_text(encoding="utf-8").rstrip() + "\n\n" + appendix


def build_pdf():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "style.css").write_text(CSS, encoding="utf-8")
        (tmp / "README.md").write_text(readme_markdown(), encoding="utf-8")
        html = tmp / "README.html"
        subprocess.run(["pandoc", str(tmp / "README.md"), "-f", "gfm", "-t", "html5", "-s",
                        "--metadata", "pagetitle=SC6117 Crypto Forecasting - segment_A (A3)",
                        "--css", str(tmp / "style.css"), "-o", str(html)], check=True)
        subprocess.run([CHROME, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={ROOT / 'README.pdf'}", html.as_uri()], check=True, capture_output=True)
    print("written", ROOT / "README.pdf")


def build_html():
    subprocess.run(["jupyter", "nbconvert", "--to", "html", str(ROOT / "notebook.ipynb"),
                    "--output", "notebook", "--output-dir", str(ROOT)], check=True)


def walk(item):
    p = ROOT / item
    if p.is_file():
        yield p
        return
    for dirpath, dirnames, filenames in os.walk(p):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        for f in sorted(filenames):
            if not f.endswith(".pyc"):
                yield Path(dirpath) / f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matric", default="Matric", help="NTU matric number; the zip is named <matric>.zip")
    ap.add_argument("--leaderboard", help="Kaggle leaderboard screenshot, stored in the zip as leaderboard.png")
    a = ap.parse_args()
    build_pdf()
    build_html()
    out = ROOT / f"{a.matric}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for item in REQUIRED + SUPPORT:
            for p in walk(item):
                z.write(p, p.relative_to(ROOT).as_posix())
                n += 1
        if a.leaderboard:
            z.write(a.leaderboard, "leaderboard.png")
            n += 1
        else:
            print("WARNING: no --leaderboard given; leaderboard.png (required file 6) is missing from the zip")
    md5 = hashlib.md5((ROOT / "submission.csv").read_bytes()).hexdigest()
    print(f"written {out}  ({n} files, {out.stat().st_size / 1e6:.1f} MB); submission.csv md5 {md5}")


if __name__ == "__main__":
    main()
