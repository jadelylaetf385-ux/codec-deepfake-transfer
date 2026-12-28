"""Pack fixed-length audio into int16 memory-mapped arrays for fast training I/O.

data/cache/<split>__<version>.npy : (N, 64600) int16, rows in the order of
data/splits/<split>.csv sorted by utt_id. version = clean | NB | WB | VOIP | MEDIA |
<codec name> (eval19). Built once, on first use.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audio_io  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "cache"


def split_table(split: str) -> pd.DataFrame:
    df = pd.read_csv(DATA / "splits" / f"{split}.csv")
    return df.sort_values("utt_id").reset_index(drop=True)


def version_paths(split: str, version: str, df: pd.DataFrame) -> list[Path]:
    if version == "clean":
        return [DATA / p for p in df["path"]]
    man = pd.read_csv(DATA / "coded" / f"{split}_coded.csv")
    key = "family" if version in ("NB", "WB", "VOIP", "MEDIA", "BW") else "codec"
    man = man[man[key] == version].set_index("utt_id")
    missing = set(df.utt_id) - set(man.index)
    if missing:
        raise SystemExit(f"{split}/{version}: {len(missing)} utterances have no coded copy")
    return [DATA / man.loc[u, "path"] for u in df.utt_id]


def get(split: str, version: str) -> np.ndarray:
    """Return the memmap for (split, version), building it if needed."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / f"{split}__{version}.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")
    df = split_table(split)
    paths = version_paths(split, version, df)
    tmp = out.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int16, shape=(len(paths), audio_io.MAX_LEN))

    def work(i):
        x = audio_io.load(paths[i])
        arr[i] = np.clip(x * 32767.0, -32768, 32767).astype(np.int16)

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(tqdm(ex.map(work, range(len(paths))), total=len(paths), desc=f"cache {split}/{version}", ascii=True, mininterval=5))
    arr.flush()
    del arr
    tmp.replace(out)
    return np.load(out, mmap_mode="r")
