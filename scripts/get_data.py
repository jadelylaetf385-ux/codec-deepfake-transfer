"""Download one dataset, sample the study subsets, extract only those files.

Usage (one dataset at a time keeps peak disk use low):
    python scripts/get_data.py asv19 --delete-archive
    python scripts/get_data.py asv21 --delete-archive
    python scripts/get_data.py itw   --delete-archive

Outputs
    data/audio/<dataset>/...        extracted audio of the sampled utterances only
    data/splits/<split>.csv         utt_id, path, label, speaker, attack, condition, source
    data/splits/<dataset>_manifest.json   sources, checksums, counts, seed

--archive PATH uses an archive that is already on disk instead of downloading.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download import download, md5sum, zenodo_files  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCH = DATA / "archives"
AUDIO = DATA / "audio"
SPLITS = DATA / "splits"
SEED = 42

ASV19_RECORD = "6906306"
ASV21_RECORD = "4837263"
ASV21_KEYS_URL = "https://www.asvspoof.org/asvspoof2021/LA-keys-full.tar.gz"
ASV21_KEYS_MD5 = "f052cc2ed276745afa3b5198665d3b26"
ITW_URL = "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/main/release_in_the_wild.zip"

COLS = ["utt_id", "path", "label", "speaker", "attack", "condition", "source"]


# ---------------------------------------------------------------- helpers

def sample_rows(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    n = min(n, len(df))
    idx = rng.choice(len(df), size=n, replace=False)
    return df.iloc[np.sort(idx)]


def balanced_spoof(df: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample n spoofed rows spread as evenly as possible over attacks."""
    groups = {a: g for a, g in df.groupby("attack")}
    quota = {a: 0 for a in groups}
    left = n
    while left > 0:
        open_ = [a for a in groups if quota[a] < len(groups[a])]
        if not open_:
            break
        share = max(1, left // len(open_))
        for a in sorted(open_):
            add = min(share, len(groups[a]) - quota[a], left)
            quota[a] += add
            left -= add
            if left == 0:
                break
    parts = [sample_rows(groups[a], quota[a], rng) for a in sorted(groups) if quota[a]]
    return pd.concat(parts)


def write_split(name: str, df: pd.DataFrame) -> None:
    SPLITS.mkdir(parents=True, exist_ok=True)
    df = df[COLS].sort_values("utt_id").reset_index(drop=True)
    df.to_csv(SPLITS / f"{name}.csv", index=False)
    counts = dict(Counter(df["label"]))
    print(f"[split] {name:8s} n={len(df):6d} {counts}")


def write_manifest(name: str, info: dict) -> None:
    info["seed"] = SEED
    (SPLITS / f"{name}_manifest.json").write_text(json.dumps(info, indent=2))


def finish(archives: list[Path], delete: bool) -> None:
    if delete:
        for a in archives:
            if a.exists():
                a.unlink()
                print(f"[deleted] {a.name}")


def extract_zip_members(zf: zipfile.ZipFile, members: dict[str, Path]) -> None:
    from tqdm import tqdm
    for src, dst in tqdm(members.items(), desc="extract", ascii=True, mininterval=5):
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(src) as fi, open(dst, "wb") as fo:
            fo.write(fi.read())


# ---------------------------------------------------------------- ASVspoof 2019 LA

def get_asv19(args) -> None:
    rng = np.random.default_rng([SEED, 19])
    if args.archive:
        arch = Path(args.archive)
        info = {"archive": arch.name, "md5": md5sum(arch)}
    else:
        files = [f for f in zenodo_files(ASV19_RECORD) if f["key"] == "LA.zip"]
        if not files:
            raise SystemExit("LA.zip not found in Zenodo record " + ASV19_RECORD)
        f = files[0]
        arch = download(f["url"], ARCH / f["key"], f["size"], f["md5"])
        info = {"zenodo_record": ASV19_RECORD, "archive": f["key"], "md5": f["md5"]}

    with zipfile.ZipFile(arch) as zf:
        names = zf.namelist()
        audio_index = {Path(n).stem: n for n in names if n.lower().endswith(".flac")}

        def protocol(tag: str) -> pd.DataFrame:
            cand = [n for n in names if re.search(rf"LA\.cm\.{tag}\.\w+\.txt$", n)]
            if len(cand) != 1:
                raise SystemExit(f"protocol for {tag} not found uniquely: {cand}")
            text = zf.read(cand[0]).decode()
            rows = [ln.split() for ln in text.splitlines() if ln.strip()]
            df = pd.DataFrame(rows, columns=["speaker", "utt_id", "_", "attack", "label"])
            df["attack"] = df["attack"].replace("-", "bonafide")
            return df

        tr, dv, ev = protocol("train"), protocol("dev"), protocol("eval")
        assert not (set(tr.speaker) & set(ev.speaker)), "train/eval speakers overlap"
        assert not (set(tr.speaker) & set(dv.speaker)), "train/dev speakers overlap"

        def pick(df, n_total, n_bona):
            bona = df[df.label == "bonafide"]
            bona = bona if n_bona is None else sample_rows(bona, n_bona, rng)
            spoof = balanced_spoof(df[df.label == "spoof"], n_total - len(bona), rng)
            return pd.concat([bona, spoof])

        splits = {
            "train": pick(tr, args.n_train, None),        # all bona fide, balanced spoofs
            "dev_sel": pick(dv, args.n_dev, args.n_dev // 4),
            "eval19": pick(ev, args.n_eval19, args.n_eval19 // 4),
        }
        members = {}
        for name, df in splits.items():
            df = df.copy()
            missing = [u for u in df.utt_id if u not in audio_index]
            if missing:
                raise SystemExit(f"{len(missing)} files of {name} missing in archive, e.g. {missing[:3]}")
            df["path"] = [f"audio/asv19/{u}.flac" for u in df.utt_id]
            df["condition"] = "clean"
            df["source"] = "asv19"
            for u in df.utt_id:
                members[audio_index[u]] = DATA / "audio" / "asv19" / f"{u}.flac"
            write_split(name, df)
            info[f"n_{name}"] = len(df)
        extract_zip_members(zf, members)
    write_manifest("asv19", info)
    finish([arch], args.delete_archive and not args.archive)


# ---------------------------------------------------------------- ASVspoof 2021 LA eval

def get_asv21(args) -> None:
    rng = np.random.default_rng([SEED, 21])
    info = {}
    if args.archive:
        eval_archives = [Path(args.archive)]
    else:
        files = [f for f in zenodo_files(ASV21_RECORD) if "LA_eval" in f["key"]]
        if not files:
            raise SystemExit("no LA_eval archive in Zenodo record " + ASV21_RECORD)
        eval_archives = [download(f["url"], ARCH / f["key"], f["size"], f["md5"]) for f in files]
        info["zenodo_record"] = ASV21_RECORD
        info["archives"] = {f["key"]: f["md5"] for f in files}
    keys = Path(args.keys) if args.keys else download(ASV21_KEYS_URL, ARCH / "LA-keys-full.tar.gz",
                                                      md5=ASV21_KEYS_MD5)
    info["keys_md5"] = md5sum(keys)

    with tarfile.open(keys, "r:gz") as tf:
        meta = [m for m in tf.getmembers() if m.name.endswith("CM/trial_metadata.txt")]
        if len(meta) != 1:
            raise SystemExit(f"CM/trial_metadata.txt not found uniquely in keys: {[m.name for m in meta]}")
        text = tf.extractfile(meta[0]).read().decode()
    rows = [ln.split() for ln in text.splitlines() if ln.strip()]
    df = pd.DataFrame(rows).iloc[:, :8]
    df.columns = ["speaker", "utt_id", "codec", "transmission", "attack", "label", "trim", "subset"]
    df = df[df.subset == "eval"]
    parts = []
    for codec, g in df.groupby("codec"):
        n_bona = args.n_eval21_per_codec // 4
        bona = sample_rows(g[g.label == "bonafide"], n_bona, rng)
        spoof = balanced_spoof(g[g.label == "spoof"], args.n_eval21_per_codec - len(bona), rng)
        parts.append(pd.concat([bona, spoof]))
    sel = pd.concat(parts).copy()
    sel["path"] = [f"audio/asv21/{u}.flac" for u in sel.utt_id]
    sel["condition"] = sel["codec"] + "|" + sel["transmission"]
    sel["source"] = "asv21"
    wanted = set(sel.utt_id)
    out_dir = AUDIO / "asv21"
    out_dir.mkdir(parents=True, exist_ok=True)
    found = 0
    for arch in eval_archives:
        print(f"[scan] {arch.name} (one pass through the archive; this takes a while)")
        with tarfile.open(arch, "r|gz") as tf:
            for m in tf:
                stem = Path(m.name).stem
                if m.isfile() and m.name.endswith(".flac") and stem in wanted:
                    dst = out_dir / f"{stem}.flac"
                    if not dst.exists():
                        dst.write_bytes(tf.extractfile(m).read())
                    found += 1
    if found != len(wanted):
        raise SystemExit(f"found {found} of {len(wanted)} selected files in the eval archive(s)")
    write_split("eval21", sel)
    info["n_eval21"] = len(sel)
    info["per_condition"] = dict(Counter(sel.condition))
    write_manifest("asv21", info)
    finish(eval_archives + [keys], args.delete_archive and not args.archive)


# ---------------------------------------------------------------- In-the-Wild

def get_itw(args) -> None:
    rng = np.random.default_rng([SEED, 7])
    if args.archive:
        arch = Path(args.archive)
        info = {"archive": arch.name}
    else:
        arch = download(ITW_URL, ARCH / "release_in_the_wild.zip")
        info = {"url": ITW_URL}
    info["md5"] = md5sum(arch)
    with zipfile.ZipFile(arch) as zf:
        names = zf.namelist()
        meta_name = [n for n in names if n.endswith("meta.csv")]
        if len(meta_name) != 1:
            raise SystemExit(f"meta.csv not found uniquely: {meta_name}")
        meta = pd.read_csv(io.BytesIO(zf.read(meta_name[0])))
        # detect columns by content rather than by header spelling
        file_col = next(c for c in meta.columns if meta[c].astype(str).str.endswith(".wav").all())
        label_col = next(c for c in meta.columns
                         if set(meta[c].astype(str).str.lower()) <= {"spoof", "bona-fide", "bonafide"})
        spk_col = next(c for c in meta.columns if c not in (file_col, label_col))
        meta = meta.rename(columns={file_col: "file", label_col: "label", spk_col: "speaker"})
        meta["label"] = meta["label"].str.lower().replace({"bona-fide": "bonafide"})
        base = str(Path(meta_name[0]).parent).replace("\\", "/")
        base = "" if base == "." else base + "/"
        half = args.n_itw // 2
        sel = pd.concat([sample_rows(meta[meta.label == "bonafide"], half, rng),
                         sample_rows(meta[meta.label == "spoof"], args.n_itw - half, rng)]).copy()
        sel["utt_id"] = "itw_" + sel["file"].str.replace(".wav", "", regex=False)
        sel["path"] = [f"audio/itw/{f}" for f in sel.file]
        sel["attack"] = "unknown"
        sel["condition"] = "in_the_wild"
        sel["source"] = "itw"
        name_set = set(names)
        members = {}
        for f in sel.file:
            src = base + f
            if src not in name_set:
                raise SystemExit(f"{src} listed in meta.csv but missing in archive")
            members[src] = AUDIO / "itw" / f
        extract_zip_members(zf, members)
    write_split("itw", sel)
    info["n_itw"] = len(sel)
    info["n_speakers"] = int(sel.speaker.nunique())
    write_manifest("itw", info)
    finish([arch], args.delete_archive and not args.archive)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["asv19", "asv21", "itw"])
    ap.add_argument("--archive", help="use a local archive instead of downloading")
    ap.add_argument("--keys", help="asv21 only: local LA-keys-full.tar.gz")
    ap.add_argument("--delete-archive", action="store_true", help="delete downloaded archives at the end")
    ap.add_argument("--n_train", type=int, default=10000)
    ap.add_argument("--n_dev", type=int, default=2000)
    ap.add_argument("--n_eval19", type=int, default=4000)
    ap.add_argument("--n_eval21_per_codec", type=int, default=1000)
    ap.add_argument("--n_itw", type=int, default=8000)
    args = ap.parse_args()
    {"asv19": get_asv19, "asv21": get_asv21, "itw": get_itw}[args.dataset](args)


if __name__ == "__main__":
    main()
