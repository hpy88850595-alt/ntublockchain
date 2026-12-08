"""生成 README.pdf，并把最终方案 segment_A（A3）打包成可提交的 zip。

    python btc_model/make_submission_zip.py

zip 内容：交付物（notebook.ipynb、submission.csv、model.pkl、README.pdf / README.md、requirements.txt）、
原始数据（train.csv.zip、test.csv、sample_submission.csv）、notebook 依赖的代码（btc_model/、gemini_idea/ 中的
防泄露审计与备选方案 Row P）以及 README 引用的 docs/、results/、notebooks/。
不包含：开发期的其他提交文件（submissions/、gemini_idea/step1/）、中间输出（outputs/、data/）、缓存。
README.pdf 需要 pandoc 与 Chromium（只用于生成文档，不影响模型）。
"""
import hashlib
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "SC6117_submission_A3"
OUT = ROOT / f"{NAME}.zip"
CHROME = os.environ.get("CHROME", "/opt/pw-browsers/chromium")

INCLUDE = ["notebook.ipynb", "submission.csv", "model.pkl", "README.pdf", "README.md", "requirements.txt",
           "train.csv.zip", "test.csv", "sample_submission.csv", ".gitignore",
           "btc_model", "gemini_idea", "docs", "results", "notebooks"]
EXCLUDE_DIRS = {"__pycache__", "step1", ".ipynb_checkpoints", "catboost_info"}

CSS = """
body { font-family: "WenQuanYi Zen Hei", "Noto Sans CJK SC", sans-serif; font-size: 10.5pt; line-height: 1.5;
       color: #222; max-width: 100%; margin: 0; }
h1 { font-size: 18pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 14pt; border-bottom: 1px solid #aaa; padding-bottom: 2px; margin-top: 1.4em; }
h3 { font-size: 12pt; margin-top: 1.2em; }
table { border-collapse: collapse; margin: 0.6em 0; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3px 6px; vertical-align: top; }
th { background: #f0f0f0; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; background: #f4f4f4; padding: 0 2px; }
pre { background: #f4f4f4; padding: 6px 8px; font-size: 8pt; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; }
a { color: #1a5fb4; text-decoration: none; }
@page { size: A4; margin: 16mm 14mm; }
"""


def build_pdf():
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "README.html"
        subprocess.run(["pandoc", str(ROOT / "README.md"), "-f", "gfm", "-t", "html5", "-s",
                        "--metadata", "title=SC6117 Crypto Forecasting — segment_A (A3)",
                        "--css", str(Path(tmp) / "style.css"), "-o", str(html)], check=True)
        (Path(tmp) / "style.css").write_text(CSS, encoding="utf-8")
        subprocess.run([CHROME, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={ROOT / 'README.pdf'}", html.as_uri()],
                       check=True, capture_output=True)
    print("written", ROOT / "README.pdf")


def files():
    for item in INCLUDE:
        p = ROOT / item
        if not p.exists():
            raise FileNotFoundError(p)
        if p.is_file():
            yield p
            continue
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
            for f in sorted(filenames):
                if not f.endswith(".pyc"):
                    yield Path(dirpath) / f


def main():
    build_pdf()
    n = 0
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files():
            z.write(p, f"{NAME}/{p.relative_to(ROOT).as_posix()}")
            n += 1
    md5 = hashlib.md5((ROOT / "submission.csv").read_bytes()).hexdigest()
    print(f"written {OUT}  ({n} files, {OUT.stat().st_size / 1e6:.1f} MB); submission.csv md5 {md5}")


if __name__ == "__main__":
    main()
