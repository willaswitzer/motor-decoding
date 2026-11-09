"""Data provenance for Experiment C (Area2_Bump): local SHA-256 of every NWB file in
data/area2_bump vs the digests DANDI 000127 version VERSION publishes (public API, TLS
verified with certifi's bundle, as checks/data_provenance.py). Recorded before any analysis.

Usage:  python checks/data_provenance_area2.py     # writes checks/data_provenance_area2.json
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "checks"))
from data_provenance import get, sha256

DANDISET = "000127"
VERSION = "0.220113.0359"
API = f"https://api.dandiarchive.org/api/dandisets/{DANDISET}/versions/{VERSION}"
DATA_DIR = REPO / "data" / "area2_bump"
OUT_JSON = REPO / "checks" / "data_provenance_area2.json"


def main():
    published = {}
    page = get(f"{API}/assets/?page_size=100")
    for asset in page["results"]:
        meta = get(f"{API}/assets/{asset['asset_id']}/")
        published[asset["path"]] = (asset["size"], meta.get("digest", {}).get("dandi:sha2-256"))
    files = []
    for path in sorted(DATA_DIR.rglob("*.nwb")):
        rel = str(path.relative_to(DATA_DIR))
        remote = published.get(rel)
        local = sha256(path)
        files.append({"file": rel, "size": path.stat().st_size, "sha256": local,
                      "published_sha256": remote[1] if remote else None,
                      "match": bool(remote and local == remote[1] and path.stat().st_size == remote[0]),
                      "used": "train" in rel})
    result = {"dandiset": DANDISET, "version": VERSION, "api": API, "files": files,
              "note": "the desc-test file is the Neural Latents Benchmark held-out split (no behavior); only the train file is used"}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    for f in files:
        print(f"  {f['file']}: sha256 {f['sha256'][:16]}... match {f['match']} used {f['used']}")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
