"""Generate OrthoScan_Colab_KneeV2.ipynb (phase 3: stronger knee networks).

    python research/make_knee_v2_notebook.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# OrthoScan AI — knee v2 training (higher resolution, stronger backbones)

**Before running:** `Runtime ▸ Change runtime type ▸ T4 GPU`.

**One-time setup:** upload the new `orthoscan_code.zip` (from `backend/research/`) to Google Drive at
`MyDrive/OrthoScan/orthoscan_code.zip`, replacing the old one.

Then `Runtime ▸ Run all`. The notebook trains six knee networks at 384 px (about 4.5–5 hours on a T4)
and **saves `results_knee_v2.zip` to `MyDrive/OrthoScan/` after every finished run**. If Colab
disconnects, just **Run all** again: finished runs are restored from Drive and skipped.

When it finishes, download `MyDrive/OrthoScan/results_knee_v2.zip` to the PC.
"""),
    code("""
#@title 1. Mount Drive and unpack the code
from google.colab import drive
drive.mount('/content/drive')
import os, zipfile, pathlib, shutil
ZIP = '/content/drive/MyDrive/OrthoScan/orthoscan_code.zip'
assert os.path.exists(ZIP), 'Upload orthoscan_code.zip to MyDrive/OrthoScan/ first'
WORK = pathlib.Path('/content/orthoscan'); WORK.mkdir(exist_ok=True)
if (WORK/'code').exists(): shutil.rmtree(WORK/'code')
zipfile.ZipFile(ZIP).extractall(WORK)
assert (WORK/'code'/'run_knee_v2.py').exists(), 'This is the OLD orthoscan_code.zip - upload the new one'
print(sorted(p.name for p in (WORK/'code').iterdir()))
!nvidia-smi -L
"""),
    code("""
#@title 2. Dependencies
!pip -q install opencv-python-headless scikit-learn
import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
assert torch.cuda.is_available(), 'No GPU: Runtime > Change runtime type > T4 GPU'
"""),
    code("""
#@title 3. Knee dataset (7.2 GB; reused from Drive if an earlier run saved it there)
%cd /content/orthoscan
import pathlib
D = pathlib.Path('data/_downloads'); D.mkdir(parents=True, exist_ok=True)
UA = 'Mozilla/5.0 (research download)'
knee_drive = pathlib.Path('/content/drive/MyDrive/OrthoScan/KneeXrayData.zip')
knee_local = D/'knee_mendeley'/'KneeXrayData.zip'; knee_local.parent.mkdir(exist_ok=True)
if not pathlib.Path('data/knee/summary.json').exists() and not knee_local.exists():
    if knee_drive.exists() and knee_drive.stat().st_size > 7_000_000_000:
        !cp -v "{knee_drive}" "{knee_local}"
    else:
        url = 'https://data.mendeley.com/public-files/datasets/56rmx5bjcr/files/205a9a5d-5de5-4f06-8f63-e430ed23ca44/file_downloaded'
        !wget -c -q --show-progress -U "{UA}" -O "{knee_local}" "{url}"
        !cp -v "{knee_local}" "{knee_drive}"
%cd /content/orthoscan/code
if not pathlib.Path('/content/orthoscan/data/knee/summary.json').exists():
    !python prepare_knee.py
!cat /content/orthoscan/data/knee/summary.json
"""),
    code("""
#@title 4. Restore runs saved to Drive by an earlier session (they will be skipped)
import zipfile, pathlib
saved = pathlib.Path('/content/drive/MyDrive/OrthoScan/results_knee_v2.zip')
if saved.exists():
    zipfile.ZipFile(saved).extractall('/content/orthoscan')
    n = len(list(pathlib.Path('/content/orthoscan/results/e11_knee_v2').rglob('report.json')))
    print(f'restored {n} finished runs')
else:
    print('no saved runs on Drive - starting from scratch')
%cd /content/orthoscan/code
!python run_knee_v2.py --list
"""),
    code("""
#@title 5. Train (live progress + ETA; results_knee_v2.zip is saved to Drive after every run)
%cd /content/orthoscan/code
import subprocess, time, pathlib, json
from IPython.display import clear_output
import run_knee_v2 as plan

RES = pathlib.Path('/content/orthoscan/results') / plan.GROUP
LOG = pathlib.Path('/content/knee_v2_console.log')
proc = subprocess.Popen(['python', 'run_knee_v2.py'], stdout=open(LOG, 'w'), stderr=subprocess.STDOUT)
start = time.time()
while True:
    done = [t for t, _, _ in plan.PLAN if (RES / t / 'report.json').exists()]
    left = [(t, m) for t, m, _ in plan.PLAN if t not in done]
    lines = [l for l in LOG.read_text(errors='ignore').splitlines()
             if any(k in l for k in ('epoch', 'TEST', 'EXIT', 'saved', 'Error', 'Traceback'))] if LOG.exists() else []
    clear_output(wait=True)
    print(f'elapsed {int((time.time()-start)//60)} min | finished {len(done)}/{len(plan.PLAN)} | '
          f'remaining about {sum(m for _, m in left)} min')
    print('current run:', left[0][0] if left else '-')
    for t in done:
        r = json.load(open(RES / t / 'report.json'))
        print(f"  {t:32s} val acc {r['val']['accuracy']:.4f} | test acc {r['test']['accuracy']:.4f} | "
              f"test within-1 {r['test']['within_one_grade']:.4f}")
    print('---- last log lines ----'); print('\\n'.join(lines[-8:]))
    if proc.poll() is not None:
        break
    time.sleep(60)
print('finished with exit code', proc.returncode)
"""),
    code("""
#@title 6. Final save + summary
%cd /content/orthoscan/code
import shutil, pathlib
shutil.make_archive('/content/drive/MyDrive/OrthoScan/results_knee_v2', 'zip', '/content/orthoscan', 'results/e11_knee_v2')
size = pathlib.Path('/content/drive/MyDrive/OrthoScan/results_knee_v2.zip').stat().st_size / 1e6
print(f'Saved MyDrive/OrthoScan/results_knee_v2.zip ({size:.0f} MB) - download it to the PC')
!python select_knee_ensemble.py --dry-run
"""),
]

notebook = {
    "cells": CELLS,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                 "kernelspec": {"display_name": "Python 3", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = HERE / "OrthoScan_Colab_KneeV2.ipynb"
out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("wrote", out)
