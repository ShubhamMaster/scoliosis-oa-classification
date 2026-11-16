"""Zip the experiment scripts + the serving code for the Colab notebook.

    python research/package_for_colab.py   ->  research/orthoscan_code.zip

Layout inside the zip (what OrthoScan_Colab.ipynb expects):
    code/*.py                 experiment scripts (research/code)
    code/orthoscan/app, ml    the exact serving + training code from backend/
"""
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent
OUT = HERE / "orthoscan_code.zip"
SKIP_SUFFIX = {".pyc", ".pt", ".npz"}

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((HERE / "code").glob("*.py")):
        z.write(p, Path("code") / p.name)
    for sub in ("app", "ml"):
        for p in sorted((BACKEND / sub).rglob("*")):
            if p.is_dir() or "__pycache__" in p.parts or p.suffix in SKIP_SUFFIX:
                continue
            z.write(p, Path("code") / "orthoscan" / sub / p.relative_to(BACKEND / sub))
print("wrote", OUT, f"{OUT.stat().st_size / 1e3:.0f} KB")
