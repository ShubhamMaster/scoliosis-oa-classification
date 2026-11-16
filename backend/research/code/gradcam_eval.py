"""E7: Grad-CAM sanity check and figure export.

No pixel-level lesion annotations exist for either dataset, so this is a
*plausibility* check, not a localisation benchmark (stated as such in the paper):

  knee  : anatomical prior ROI = central horizontal band of the 224x224 crop
          (rows 30-70 %), where the tibiofemoral joint space and osteophyte
          margins lie in the Chen et al. crops.
  spine : ROI = the spinal column band traced by the geometric midline
          (x within +/- 12 % of image width around the traced midline).

Metrics: pointing-game hit rate (CAM argmax inside ROI) and mean fraction of
CAM energy inside the ROI, compared with the ROI's area fraction (chance).
Also writes example overlays (one correct, one wrong per class) to
07_figures_tables/gradcam/.

    python gradcam_eval.py --run e1_knee/densenet121_s0 --data ../data/knee/test --region knee --max-per-class 60
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from common import FIGURES_DIR, EXP_DIR, RESULTS_DIR, save_json, seed_everything
from app.ml.architectures import build_model  # noqa: E402
from app.ml.cobb import _extract_midline, _smooth_midline  # noqa: E402
from app.ml.gradcam import GradCAM, overlay_heatmap  # noqa: E402
from app.ml.preprocess import preprocess  # noqa: E402
from ml.dataset import IMAGE_EXTENSIONS  # noqa: E402

FIG_DIR = FIGURES_DIR / "gradcam"


def roi_mask(region: str, gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=bool)
    if region == "knee":
        mask[int(h * 0.30): int(h * 0.70), :] = True
        return mask
    pts = _extract_midline(gray)
    if pts is None:
        mask[:, int(w * 0.38): int(w * 0.62)] = True
        return mask
    smooth = _smooth_midline(pts)
    half = int(w * 0.12)
    for x, y in smooth:
        y0 = max(0, int(y) - h // 40)
        y1 = min(h, int(y) + h // 40 + 1)
        mask[y0:y1, max(0, int(x) - half): min(w, int(x) + half)] = True
    return mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--region", choices=["knee", "spine"], required=True)
    ap.add_argument("--max-per-class", type=int, default=60)
    args = ap.parse_args()
    seed_everything(0)
    torch.set_num_threads(12)

    run_dir = RESULTS_DIR / args.run
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    codes, size = ck["class_codes"], ck["image_size"]
    with_angle = bool(ck["args"].get("with_angle_head"))
    model = build_model("spine" if with_angle else "knee", ck["backbone"], len(codes), pretrained=False, gradcam_safe=True)
    model.load_state_dict(ck["state_dict"]); model.eval()

    out_fig = FIG_DIR / args.run.replace("/", "_")
    out_fig.mkdir(parents=True, exist_ok=True)
    hits, energy, area, per_class, saved = [], [], [], {c: {"hit": [], "energy": []} for c in codes}, set()
    for i, code in enumerate(codes):
        files = sorted(p for p in (args.data / code).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)[: args.max_per_class]
        for p in files:
            prep = preprocess(p.read_bytes(), size=size)
            x = torch.from_numpy(prep.tensor_input).unsqueeze(0)
            with GradCAM(model, model.gradcam_target_layer) as cam:
                out = cam.forward(x)
                pred = int(out["logits"].argmax(1))
                heat = cam.explain_captured(out, pred, output_size=size)
            mask = roi_mask(args.region, prep.display_gray)
            # ignore letterbox padding when measuring energy
            content = prep.display_gray > 0
            total = float(heat[content].sum()) or 1.0
            frac = float(heat[mask & content].sum()) / total
            hit = bool(mask[np.unravel_index(int(heat.argmax()), heat.shape)])
            hits.append(hit); energy.append(frac); area.append(float((mask & content).sum() / max(1, content.sum())))
            per_class[code]["hit"].append(hit); per_class[code]["energy"].append(frac)
            key = (code, pred == i)
            if key not in saved:
                saved.add(key)
                ov = overlay_heatmap(prep.display_gray, heat)
                tag = "correct" if pred == i else f"pred-{codes[pred]}"
                cv2.imwrite(str(out_fig / f"{code}_{tag}_{p.stem}.png"), ov)
    report = {"run": args.run, "region": args.region, "n": len(hits),
              "pointing_game_hit_rate": float(np.mean(hits)), "mean_energy_in_roi": float(np.mean(energy)),
              "mean_roi_area_fraction_chance": float(np.mean(area)),
              "per_class": {c: {"n": len(v["hit"]), "hit_rate": float(np.mean(v["hit"])) if v["hit"] else None,
                                "energy_in_roi": float(np.mean(v["energy"])) if v["energy"] else None}
                            for c, v in per_class.items()}}
    save_json(report, run_dir / "gradcam.json")
    print(f"hit={report['pointing_game_hit_rate']:.3f} energy={report['mean_energy_in_roi']:.3f} "
          f"chance(area)={report['mean_roi_area_fraction_chance']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
