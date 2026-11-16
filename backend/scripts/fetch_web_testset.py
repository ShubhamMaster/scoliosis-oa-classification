"""Download a real-world test set of freely licensed images from Wikimedia Commons.

The trained networks only ever saw three curated datasets. This script collects images "from the
wild" - spine and knee radiographs, radiographs of other body parts, other imaging modalities and
ordinary photographs - so the input gate and the image describer can be measured on pictures that
look like what a user will actually upload.

    python scripts/fetch_web_testset.py --out <folder> [--per-query 30]

Each category gets its own sub-folder plus a `_sources.json` with the Commons page of every file.
Search results are noisy: review the folders (or the contact sheets written by
`scripts/evaluate_web_testset.py --sheets`) and delete mislabelled files before trusting numbers.
Downloaded files are data only - nothing in them is ever executed.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "OrthoScanAI-testset/1.0 (offline evaluation of an X-ray screening tool)"

# category -> Commons search queries
QUERIES: dict[str, list[str]] = {
    "spine_frontal": ["scoliosis X-ray", "scoliosis radiograph anteroposterior", "spine X-ray scoliosis Cobb"],
    "knee": ["knee X-ray anteroposterior", "knee osteoarthritis X-ray", "gonarthrosis radiograph"],
    "hand": ["hand X-ray", "wrist X-ray radiograph"],
    "chest": ["chest X-ray", "chest radiograph PA"],
    "foot_ankle": ["foot X-ray", "ankle X-ray radiograph"],
    "skull": ["skull X-ray", "skull radiograph lateral"],
    "pelvis_hip": ["pelvis X-ray", "hip X-ray radiograph"],
    "shoulder_elbow": ["shoulder X-ray", "elbow X-ray radiograph"],
    "spine_lateral": ["lumbar spine lateral X-ray", "cervical spine X-ray lateral"],
    "dental": ["dental X-ray panoramic", "orthopantomogram"],
    "ct_mri": ["MRI knee", "MRI spine sagittal", "CT scan abdomen axial"],
    "photo": ["street photograph city", "portrait photograph person", "landscape mountain photograph",
              "cat photograph", "food plate photograph"],
    "document": ["scanned document page text", "screenshot software", "bar chart diagram"],
}

ALLOWED_MIME = {"image/jpeg", "image/png"}
# Commons asks automated clients to request one of its standard thumbnail widths and to go slowly.
THUMB_WIDTH = 500
PAUSE_SECONDS = 1.5


def fetch(url: str, attempts: int = 4) -> bytes:
    """GET with back-off; a 429 means slow down, not retry harder."""
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code != 429 or attempt == attempts - 1:
                raise
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("unreachable")


def api(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def search(query: str, limit: int) -> list[dict]:
    data = api({
        "action": "query", "generator": "search", "gsrsearch": f"{query} filetype:bitmap",
        "gsrnamespace": 6, "gsrlimit": limit, "prop": "imageinfo",
        "iiprop": "url|mime|size", "iiurlwidth": THUMB_WIDTH,
    })
    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for page in pages:
        info = (page.get("imageinfo") or [{}])[0]
        if info.get("mime") in ALLOWED_MIME and info.get("width", 0) >= 200 and info.get("height", 0) >= 200:
            out.append({"title": page["title"], "thumb": info.get("thumburl") or info["url"],
                        "page": info.get("descriptionurl")})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-query", type=int, default=20)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    seen: set[str] = set()
    for category, queries in QUERIES.items():
        if args.only and category not in args.only:
            continue
        folder = args.out / category
        folder.mkdir(parents=True, exist_ok=True)
        sources = {}
        for query in queries:
            try:
                results = search(query, args.per_query)
            except Exception as exc:  # noqa: BLE001
                print(f"  search failed for {query!r}: {exc}")
                continue
            for item in results:
                if item["title"] in seen:
                    continue
                seen.add(item["title"])
                stem = re.sub(r"[^A-Za-z0-9]+", "_", item["title"].split(":", 1)[-1].rsplit(".", 1)[0])[:60]
                suffix = ".png" if item["thumb"].lower().endswith(".png") else ".jpg"
                target = folder / f"{stem}{suffix}"
                if not target.exists():
                    try:
                        target.write_bytes(fetch(item["thumb"]))
                        time.sleep(PAUSE_SECONDS)   # be polite to the Commons servers
                    except Exception as exc:  # noqa: BLE001
                        print(f"  download failed {item['title']}: {exc}")
                        continue
                sources[target.name] = item["page"]
        (folder / "_sources.json").write_text(json.dumps(sources, indent=1), encoding="utf-8")
        print(f"{category:16s} {len(sources)} images", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
