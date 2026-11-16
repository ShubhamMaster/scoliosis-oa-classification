"""Run the complete pipeline over the real-world web test set and tabulate what happens.

For every image in every category folder (see `fetch_web_testset.py`) this calls the same
`analyse()` the API uses and records the outcome: graded (and as what), or refused (and why, and
what the system said the picture was). It answers the questions that matter for a user:

* is anything that is NOT a front-view spine or knee X-ray ever graded? (false accepts)
* is a real spine / knee X-ray graded, or at least met with an actionable suggestion?
* when an image is refused, is it named correctly?

    python scripts/evaluate_web_testset.py --web <folder> [--json report.json]

Note: the describer was fitted on these same web images, so its *naming* accuracy here is
optimistic - the honest figure is the cross-validated one printed by `fit_describer.py`. The
gate, the router, the grading networks and the knee search never saw any of these images.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))
logging.disable(logging.INFO)

from app.ml.inference import analyse  # noqa: E402
from app.ml.preprocess import ImageDecodeError  # noqa: E402
from app.ml.registry import registry  # noqa: E402
from app.ml.scope_gate import UnsupportedImageError  # noqa: E402

IN_SCOPE = {"spine_frontal": "spine", "knee": "knee"}
EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--web", type=Path, required=True)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--list", action="store_true", help="print every image and its outcome")
    args = parser.parse_args()

    registry.load()
    rows, summary = [], {}
    for folder in sorted(p for p in args.web.iterdir() if p.is_dir() and not p.name.startswith("_")):
        outcomes: Counter = Counter()
        named_right = named_total = 0
        seconds = []
        for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS):
            started = time.perf_counter()
            row = {"category": folder.name, "file": path.name}
            try:
                report = analyse(path.read_bytes(), filename=path.name, explain=False)
                row.update(outcome="graded", region=report["region"]["code"],
                           grade=report["prediction"]["grade_code"],
                           auto_crop=bool(report["display"].get("auto_crop")))
                outcomes[f"graded as {row['region']}" + (" (auto-cropped)" if row["auto_crop"] else "")] += 1
            except UnsupportedImageError as error:
                detail = error.to_detail()
                detected = (detail.get("detected") or {})
                row.update(outcome="refused", reason=detail["reason"], title=detail["title"],
                           detected=detected.get("label"), confident=detected.get("confident"),
                           suggestions=len(detail.get("suggestions") or []))
                outcomes[f"refused: {detail['reason']}"] += 1
                if detected.get("confident"):
                    named_total += 1
                    named_right += detected.get("label") == folder.name
            except ImageDecodeError:
                row.update(outcome="undecodable")
                outcomes["undecodable"] += 1
            seconds.append(time.perf_counter() - started)
            rows.append(row)
            if args.list:
                print(row)
        total = sum(outcomes.values())
        graded = sum(v for k, v in outcomes.items() if k.startswith("graded"))
        entry = {"images": total, "outcomes": dict(outcomes), "graded": graded,
                 "named_confidently": named_total, "named_correctly": named_right,
                 "median_seconds": round(sorted(seconds)[len(seconds) // 2], 2) if seconds else None}
        if folder.name in IN_SCOPE:
            right_region = sum(1 for r in rows if r["category"] == folder.name and r.get("region") == IN_SCOPE[folder.name])
            actionable = sum(1 for r in rows if r["category"] == folder.name and r.get("suggestions"))
            entry.update(graded_as_expected=right_region, refused_with_suggestion=actionable)
        else:
            entry["false_accepts"] = graded
        summary[folder.name] = entry
        print(f"\n{folder.name}  ({total} images)")
        for name, count in outcomes.most_common():
            print(f"   {count:3d}  {name}")
        if named_total:
            print(f"   named confidently when refused: {named_total}, correct: {named_right}")

    out_scope = {k: v for k, v in summary.items() if k not in IN_SCOPE}
    false_accepts = sum(v["false_accepts"] for v in out_scope.values())
    total_out = sum(v["images"] for v in out_scope.values())
    print(f"\nOUT OF SCOPE: {total_out - false_accepts}/{total_out} refused, {false_accepts} wrongly graded")
    for name, expected in IN_SCOPE.items():
        if name in summary:
            v = summary[name]
            print(f"{name}: {v['graded_as_expected']}/{v['images']} graded as {expected}, "
                  f"{v['refused_with_suggestion']} refused with a one-click suggestion")
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
