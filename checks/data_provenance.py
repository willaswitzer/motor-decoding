"""Data provenance (backlog, Willa 2026-11-09): which DANDI version the NWB files come from,
proven by their checksums. Read-only; network access to the public DANDI API (no
credentials).

  - Version: DANDI 000688 version VERSION, the one the README's download command names
    (README.md: `dandi download ".../dandiset/000688/0.250122.1735/files?location=sub-M"`).
  - For every local file in data/sub-M: size and SHA-256, computed here.
  - For the same paths in that published version: the size and "dandi:sha2-256" digest the
    DANDI API reports for each asset.
  - match = local SHA-256 equals the published digest. "used" marks the files the analyses
    have read so far (day 0 only: data.list_sessions().path[0]).
If the API cannot be reached, the local hashes are still written and the match is null.

Usage:  python checks/data_provenance.py     # writes checks/data_provenance.json
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from data import list_sessions

DANDISET = "000688"
VERSION = "0.250122.1735"
API = f"https://api.dandiarchive.org/api/dandisets/{DANDISET}/versions/{VERSION}"
DATA_DIR = REPO / "data" / "sub-M"
OUT_JSON = REPO / "checks" / "data_provenance.json"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def get(url):
    # Certificate verification stays on; certifi supplies the CA bundle this Python lacks.
    import ssl
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=30, context=context) as response:
        return json.loads(response.read())


def published_assets():
    """{path: (size, sha256)} for every asset under sub-M/ in the version."""
    out, url = {}, f"{API}/assets/?path=sub-M/&page_size=100"
    while url:
        page = get(url)
        for asset in page["results"]:
            meta = get(f"{API}/assets/{asset['asset_id']}/")
            out[asset["path"]] = (asset["size"], meta.get("digest", {}).get("dandi:sha2-256"))
        url = page["next"]
    return out


def main():
    used = {Path(list_sessions().path[0]).name}
    try:
        published, api_error = published_assets(), None
    except Exception as error:                      # network unavailable: local hashes only
        published, api_error = {}, repr(error)
    files = []
    for path in sorted(DATA_DIR.glob("*.nwb")):
        remote = published.get(f"sub-M/{path.name}")
        local_sha = sha256(path)
        files.append({"file": path.name, "used_by_analyses": path.name in used, "size": path.stat().st_size,
                      "sha256": local_sha,
                      "published_size": remote[0] if remote else None,
                      "published_sha256": remote[1] if remote else None,
                      "match": (local_sha == remote[1] and path.stat().st_size == remote[0]) if remote else None})
    result = {"dandiset": DANDISET, "version": VERSION, "api": API, "api_error": api_error,
              "n_local_files": len(files), "n_published_sub_m_assets": len(published),
              "n_match": sum(1 for f in files if f["match"]), "used": sorted(used), "files": files}
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(f"DANDI {DANDISET} version {VERSION}: {result['n_match']}/{len(files)} local files match the published "
          f"SHA-256 ({len(published)} published sub-M assets){'; API error ' + api_error if api_error else ''}")
    for f in files:
        if f["used_by_analyses"] or not f["match"]:
            print(f"  {f['file']}: used {f['used_by_analyses']}, sha256 {f['sha256'][:16]}..., match {f['match']}")
    print(f"saved {OUT_JSON}")


if __name__ == "__main__":
    main()
