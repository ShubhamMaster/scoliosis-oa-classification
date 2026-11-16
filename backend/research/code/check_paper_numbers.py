"""Cross-check the key numbers quoted in main.tex against the saved result files.

Each entry: (description, value computed from results, regex that must find it in the .tex).
Prints OK / MISSING for every item so a stale number in the paper is caught before submission.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from common import RESULTS_DIR, EXP_DIR

TEX = Path(__import__("os").environ.get("PAPER_TEX", EXP_DIR / "paper" / "main.tex"))
tex = TEX.read_text(encoding="utf-8")


def L(p):
    return json.loads((RESULTS_DIR / p).read_text(encoding="utf-8"))


checks = []


def add(desc, value, fmt, pattern=None):
    s = fmt.format(value)
    pat = pattern or re.escape(s)
    checks.append((desc, s, bool(re.search(pat, tex))))


# knee seeds
seeds = [L(f"e1_knee/densenet121_s{s}/report.json")["test"] for s in range(3)]
for key, name in (("accuracy", "knee acc mean"), ("balanced_accuracy", "knee bacc mean"), ("quadratic_kappa", "knee qwk mean")):
    vals = [s[key] for s in seeds]
    add(name, np.mean(vals), "{:.3f}", r"\." + f"{np.mean(vals):.3f}"[2:])
    add(name + " sd", np.std(vals), "{:.3f}", r"\." + f"{np.std(vals):.3f}"[2:])
kl4 = np.mean([s["per_class"][4]["recall"] for s in seeds]); add("KL4 recall mean", kl4, "{:.2f}")
kl1 = np.mean([s["per_class"][1]["recall"] for s in seeds]); add("KL1 recall mean (41%)", round(kl1 * 100), "{:.0f}\\%")
within = np.mean([s["within_one_grade"] for s in seeds]); add("within one grade (94%)", round(within * 100), "{:.0f}\\%")
r50 = L("e1_knee/resnet50_s0/report.json")["test"]; add("resnet50 acc", r50["accuracy"], "{:.3f}", r"\." + f"{r50['accuracy']:.3f}"[2:])
eff = L("e1_knee/efficientnet_b0_s0/report.json")["test"]; add("effnet acc", eff["accuracy"], "{:.3f}", r"\." + f"{eff['accuracy']:.3f}"[2:])

# ablations
for a in ("plain", "no_class_weights", "no_balanced_sampler", "no_label_smoothing"):
    t = L(f"e2_knee_ablation/densenet121_{a}/report.json")["test"]
    add(f"ablation {a} bacc", t["balanced_accuracy"], "{:.3f}", r"\." + f"{t['balanced_accuracy']:.3f}"[2:])
    add(f"ablation {a} ece", t["ece"], "{:.3f}", r"\." + f"{t['ece']:.3f}"[2:])

# ensembles + stats
e9 = L("e9_ensemble_stats/report.json")
ensc = e9["ensembles"]["ENS-C (9 models)"]["argmax"]
add("ENS-C acc 67.6%", ensc["accuracy"] * 100, "{:.1f}\\%")
add("ENS-C qwk", ensc["quadratic_kappa"], "{:.3f}", r"\." + f"{ensc['quadratic_kappa']:.3f}"[2:])
add("ENS-C bacc 71.0", ensc["balanced_accuracy"] * 100, "{:.1f}\\%")
ci = e9["ensembles"]["ENS-C (9 models)"]["ci_argmax"]["accuracy"]; add("ENS-C acc CI", ci, "{0[0]:.3f}--{0[1]:.3f}", f"{ci[0]:.3f}--{ci[1]:.3f}|\\[\\.{f'{ci[0]:.3f}'[2:]}, \\.{f'{ci[1]:.3f}'[2:]}\\]")
ensa = e9["ensembles"]["ENS-A (3 DenseNet seeds)"]["argmax"]; add("ENS-A ece 0.028", ensa["ece"], "{:.3f}", r"\." + f"{ensa['ece']:.3f}"[2:])
for k, label in (("full_vs_densenet121_plain", "0.061"), ("full_vs_densenet121_no_class_weights", "0.053")):
    p = e9["mcnemar"][k]["p_value"]; add(f"McNemar {k}", p, "{:.3f}")
ord0 = e9["models"]["e1_knee/densenet121_s0"]["ordinal"]["accuracy"]; add("ordinal decode acc 0.471", ord0, "{:.3f}")

# spine pooled
s = L("summary.json")
pooled = s["e3_pooled_densenet121"]["pooled"]
add("spine pooled acc 95.9%", pooled["accuracy"] * 100, "{:.1f}\\%")
add("spine pooled bacc 95.3%", pooled["balanced_accuracy"] * 100, "{:.1f}\\%")
add("spine AUC 0.986", pooled["auc_ovr_macro"], "{:.3f}")
scol = next(c for c in pooled["per_class"] if c["class"] == "scoliosis")["recall"]; add("scoliosis sens 0.968", scol, "{:.3f}")
sci = e9["spine_pooled_ci_densenet121"]["accuracy"]; add("spine acc CI", sci, "{0[0]:.3f}--{0[1]:.3f}")

# spinal-ai
sa = L("e4_spinal_ai/resnet50_bands_angle/report.json")["test"]
add("angle MAE 2.62", sa["angle"]["mae"], "{:.2f}")
add("within 5deg 89.4%", sa["angle"]["within_5deg"] * 100, "{:.1f}\\%")
add("pearson 0.955", sa["angle"]["pearson_r"], "{:.3f}")
add("head band acc 76.7%", sa["accuracy"] * 100, "{:.1f}\\%")
bfa = L("e4_spinal_ai/resnet50_bands_angle/band_from_angle.json")
add("angle-derived band acc 86.6%", bfa["from_angle"]["accuracy"] * 100, "{:.1f}\\%")
add("angle-derived qwk 0.877", bfa["from_angle"]["quadratic_kappa"], "{:.3f}")
geo = L("e4_geometric_spinal_ai_test/report.json")
add("geometric MAE 11.6", geo["regression"]["mae"], "{:.1f}")
add("geometric within5 29.5%", geo["regression"]["within_5deg"] * 100, "{:.1f}\\%")

# router, latency, robustness, gradcam
rt = L("e5_router/mobilenetv3/report.json")["test"]; add("router 99.5%", rt["accuracy"] * 100, "{:.1f}\\%")
lat = L("e8_latency/report.json")
add("knee total ms 671", lat["knee"]["median_ms"]["total"], "{:.0f}")
add("spine total ms 1196", lat["spine"]["median_ms"]["total"], "{:,.0f}")
add("knee gradcam 387", lat["knee"]["median_ms"]["gradcam"], "{:.0f}")
rob = L("e1_knee/densenet121_s0/robustness.json")["grid"]
add("knee noise20 bacc 0.397", rob["noise:20"]["balanced_accuracy"], "{:.3f}")
gc = L("e1_knee/densenet121_s0/gradcam.json"); add("gradcam hit 93.8%", gc["pointing_game_hit_rate"] * 100, "{:.1f}\\%")
gs = L("e3_spine_just/resnet50_fold0/gradcam.json"); add("spine gradcam hit 80.9%", gs["pointing_game_hit_rate"] * 100, "{:.1f}\\%")

bad = 0
for desc, s, ok in checks:
    print(f"{'OK     ' if ok else 'MISSING'} {desc:<40} {s}")
    bad += not ok
print(f"\n{len(checks) - bad}/{len(checks)} numbers found in main.tex")
sys.exit(1 if bad else 0)
