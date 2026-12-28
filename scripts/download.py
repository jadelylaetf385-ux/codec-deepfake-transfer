"""Resumable HTTP download with checksum verification (standard library only)."""
from __future__ import annotations

import hashlib
import json
import time
import urllib.request
from pathlib import Path

from tqdm import tqdm

CHUNK = 1 << 20
UA = {"User-Agent": "codec-deepfake-local/1.0"}


def zenodo_files(record_id: str) -> list[dict]:
    """Return [{key, size, md5, url}] for a public Zenodo record."""
    req = urllib.request.Request(f"https://zenodo.org/api/records/{record_id}", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        meta = json.load(r)
    out = []
    for f in meta["files"]:
        algo, _, digest = f["checksum"].partition(":")
        out.append({"key": f["key"], "size": int(f["size"]),
                    "md5": digest if algo == "md5" else None,
                    "url": f["links"]["self"]})
    return out


def remote_size(url: str) -> int | None:
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, size: int | None = None, md5: str | None = None,
             retries: int = 20) -> Path:
    """Download url to dest, resuming a partial .part file; verify size and md5."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if md5 is None or md5sum(dest) == md5:
            print(f"[skip] {dest.name} already present")
            return dest
        print(f"[warn] {dest.name} failed md5; downloading again")
        dest.unlink()
    part = dest.with_suffix(dest.suffix + ".part")
    size = size or remote_size(url)
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if size and have >= size:
            break
        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab" if have else "wb") as f:
                if have and r.status != 206:  # server ignored Range: restart cleanly
                    f.seek(0)
                    f.truncate()
                    have = 0
                with tqdm(total=size, initial=have, unit="B", unit_scale=True,
                          desc=dest.name, ascii=True, mininterval=5) as bar:
                    for block in iter(lambda: r.read(CHUNK), b""):
                        f.write(block)
                        bar.update(len(block))
            if size is None:
                break
        except Exception as exc:
            wait = min(60, 5 * attempt)
            print(f"[retry {attempt}/{retries}] {type(exc).__name__}: {exc}; waiting {wait}s")
            time.sleep(wait)
    have = part.stat().st_size if part.exists() else 0
    if size and have != size:
        raise RuntimeError(f"{dest.name}: got {have} bytes, expected {size}")
    if md5:
        print(f"[md5] checking {dest.name} ...")
        got = md5sum(part)
        if got != md5:
            part.unlink()
            raise RuntimeError(f"{dest.name}: md5 {got} != {md5}; partial file removed")
    part.rename(dest)
    print(f"[ok] {dest.name}")
    return dest
