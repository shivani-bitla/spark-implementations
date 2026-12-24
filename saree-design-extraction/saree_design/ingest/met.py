"""The Metropolitan Museum of Art Open Access API (no key needed).

Searches the collection (e.g. for "sari"), fetches each object's record and keeps public
domain objects with an image. Records are appended to a JSON Lines file, so a run can be
stopped and resumed. Public-domain Met images are CC0.

API docs: https://metmuseum.github.io/
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

BASE = "https://collectionapi.metmuseum.org/public/collection/v1"
FIELDS = ["objectID", "title", "objectName", "culture", "country", "region", "objectDate", "objectBeginDate",
          "objectEndDate", "medium", "classification", "department", "primaryImage", "primaryImageSmall",
          "isPublicDomain", "objectURL", "tags"]
USER_AGENT = "saree-design-extraction/0.1 (research project)"


def _session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def search_ids(query: str, session: requests.Session | None = None) -> list[int]:
    session = session or _session()
    resp = session.get(f"{BASE}/search", params={"q": query, "hasImages": "true"}, timeout=30)
    resp.raise_for_status()
    return resp.json().get("objectIDs") or []


def _existing_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["objectID"] for line in f if line.strip()}


def fetch_objects(queries: list[str], out_path: str | Path, limit: int | None = None,
                  delay: float = 0.05, session: requests.Session | None = None, progress: bool = True) -> int:
    """Append public-domain objects with images to out_path (JSON Lines). Returns how many were added.
    `delay` keeps requests well under the API's published limit of 80 per second."""
    session = session or _session()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = _existing_ids(out)
    ids = []
    for q in queries:
        ids += [i for i in search_ids(q, session) if i not in seen and i not in ids]
    if limit is not None:
        ids = ids[:limit]
    added = 0
    with out.open("a", encoding="utf-8") as f:
        for n, object_id in enumerate(ids, 1):
            resp = session.get(f"{BASE}/objects/{object_id}", timeout=30)
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            obj = resp.json()
            if obj.get("isPublicDomain") and obj.get("primaryImage"):
                record = {k: obj.get(k) for k in FIELDS}
                record["tags"] = [t.get("term") for t in (obj.get("tags") or []) if isinstance(t, dict)]
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                added += 1
            if progress and n % 50 == 0:
                print(f"met: {n}/{len(ids)} checked, {added} kept")
            time.sleep(delay)
    return added


def download_images(records_path: str | Path, out_dir: str | Path, field: str = "primaryImageSmall",
                    session: requests.Session | None = None) -> int:
    """Download each record's image to out_dir/met_<objectID>.jpg (skips existing files)."""
    session = session or _session()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(records_path).open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            url = rec.get(field) or rec.get("primaryImage")
            target = out / f"met_{rec['objectID']}.jpg"
            if not url or target.exists():
                continue
            resp = session.get(url, timeout=60)
            if resp.ok:
                target.write_bytes(resp.content)
                count += 1
    return count
