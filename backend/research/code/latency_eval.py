"""E8: per-stage CPU latency of the serving pipeline with the trained weights.

Times the same stages the API reports (preprocess, route, classify, gradcam,
cobb, render) by calling the snapshot modules directly, so the numbers do not
include HTTP overhead. Warm-up runs are discarded.

    python latency_eval.py --knee-run e1_knee/densenet121_s0 --spine-run e4_spinal_ai/resnet50_bands_angle \
        --router-run e5_router/mobilenetv3 --n 100
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from common import DATA_DIR, RESULTS_DIR, save_json
from app.ml.architectures import RegionRouter, build_model  # noqa: E402
from app.ml.cobb import estimate_geometric  # noqa: E402
from app.ml.gradcam import GradCAM, overlay_heatmap  # noqa: E402
from app.ml.preprocess import preprocess, quality_report  # noqa: E402


def load(run: str, gradcam_safe: bool):
    ck = torch.load(RESULTS_DIR / run / "best.pt", map_location="cpu", weights_only=False)
    codes = ck["class_codes"]
    if ck["task"] == "router":
        m = RegionRouter(len(codes), pretrained=False)
    else:
        with_angle = bool(ck["args"].get("with_angle_head"))
        m = build_model("spine" if with_angle else "knee", ck["backbone"], len(codes), pretrained=False,
                        gradcam_safe=gradcam_safe)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


def time_pipeline(raw: bytes, router, branch, size: int, is_spine: bool) -> dict:
    t = {}
    t0 = time.perf_counter()
    prep = preprocess(raw, size=size); quality_report(prep.display_gray)
    t["preprocess"] = time.perf_counter() - t0
    x = torch.from_numpy(prep.tensor_input).unsqueeze(0)
    t0 = time.perf_counter()
    with torch.inference_mode():
        router(x)
    t["route"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    with GradCAM(branch, branch.gradcam_target_layer) as cam:
        out = cam.forward(x)
        idx = int(out["logits"].argmax(1))
        t["classify"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        heat = cam.explain_captured(out, idx, output_size=size)
    t["gradcam"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    if is_spine:
        estimate_geometric(prep.display_gray)
    t["cobb"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    overlay_heatmap(prep.display_gray, heat)
    t["render"] = time.perf_counter() - t0
    t["total"] = sum(t.values())
    return {k: v * 1000 for k, v in t.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--knee-run", required=True)
    ap.add_argument("--spine-run", required=True)
    ap.add_argument("--router-run", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--threads", type=int, default=12)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    router, _ = load(args.router_run, False)
    knee, kck = load(args.knee_run, True)
    spine, sck = load(args.spine_run, True)
    knee_files = sorted((DATA_DIR / "knee" / "test").rglob("*.png"))[: args.n + 5]
    spine_files = sorted((DATA_DIR / "spine_just" / "all").rglob("*.jpg"))[: args.n + 5]

    report = {"threads": args.threads, "cpu": __import__("platform").processor(), "n": args.n}
    for name, files, model, ck, is_spine in (("knee", knee_files, knee, kck, False),
                                              ("spine", spine_files, spine, sck, True)):
        rows = [time_pipeline(f.read_bytes(), router, model, ck["image_size"], is_spine) for f in files]
        rows = rows[5:]  # warm-up discarded
        stages = rows[0].keys()
        report[name] = {"backbone": ck["backbone"], "image_size": ck["image_size"],
                        "median_ms": {s: statistics.median(r[s] for r in rows) for s in stages},
                        "p95_ms": {s: float(np.percentile([r[s] for r in rows], 95)) for s in stages}}
        print(name, {s: round(v, 1) for s, v in report[name]["median_ms"].items()})
    save_json(report, RESULTS_DIR / "e8_latency" / "report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
