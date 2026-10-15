"""Fetch a balanced subset of ASVspoof 2019 LA straight out of the remote LA.zip.

The server drops connections after a few MB, so instead of downloading 7.6 GB we
read the ZIP's table of contents with range requests, then fetch each selected
file's exact byte range in parallel. Re-running skips files already on disk.

Run from the project root:  python -m kavach.data.fetch_asvspoof
"""
from __future__ import annotations

import csv
import random
import struct
import sys
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from kavach.data.remote_zip import HttpRangeFile

URL = "https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download"
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "asvspoof2019"
MANIFEST = ROOT / "data" / "processed" / "asvspoof_subset.csv"

PROTOCOLS = {
    "train": "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt",
}
AUDIO_DIR = {
    "train": "LA/ASVspoof2019_LA_train/flac/",
    "dev": "LA/ASVspoof2019_LA_dev/flac/",
    "eval": "LA/ASVspoof2019_LA_eval/flac/",
}
# (bonafide count or None for all, spoof files per attack type)
PLAN = {"train": (None, 500), "dev": (600, 100), "eval": (1000, 100)}


def read_member(remote: HttpRangeFile, info: zipfile.ZipInfo) -> bytes:
    """Fetch one archive member with a single range request and decompress it."""
    start = info.header_offset
    slack = 30 + len(info.filename.encode()) + 256
    r = remote._get(start, start + slack + info.compress_size - 1)
    blob = r.content
    name_len, extra_len = struct.unpack("<HH", blob[26:30])
    data_start = 30 + name_len + extra_len
    raw = blob[data_start: data_start + info.compress_size]
    if len(raw) < info.compress_size:
        raw += remote._get(start + len(blob), start + data_start + info.compress_size - 1).content
    if info.compress_type == zipfile.ZIP_STORED:
        return raw
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -15)
    raise ValueError(f"unsupported compression {info.compress_type} for {info.filename}")


def parse_protocol(text: str) -> list[dict]:
    rows = []
    for line in text.strip().splitlines():
        speaker, utt, _, attack, label = line.split()
        rows.append({"speaker": speaker, "utt": utt, "attack": attack if attack != "-" else "bonafide", "label": label})
    return rows


def choose(rows: list[dict], n_bona: int | None, per_attack: int, rng: random.Random) -> list[dict]:
    bona = [r for r in rows if r["label"] == "bonafide"]
    by_attack = defaultdict(list)
    for r in rows:
        if r["label"] == "spoof":
            by_attack[r["attack"]].append(r)
    picked = bona if n_bona is None else rng.sample(bona, min(n_bona, len(bona)))
    for attack in sorted(by_attack):
        picked += rng.sample(by_attack[attack], min(per_attack, len(by_attack[attack])))
    return picked


def main(workers: int = 6, seed: int = 42) -> None:
    rng = random.Random(seed)
    remote = HttpRangeFile(URL)
    print(f"Remote archive: {remote.size / 1e9:.2f} GB; reading table of contents...", flush=True)
    zf = zipfile.ZipFile(remote)
    infos = {i.filename: i for i in zf.infolist()}
    print(f"{len(infos)} files in archive (read {remote.bytes_fetched / 1e6:.1f} MB)", flush=True)

    manifest, todo = [], []
    for split, proto_path in PROTOCOLS.items():
        local_proto = RAW / proto_path
        if not local_proto.exists():
            local_proto.parent.mkdir(parents=True, exist_ok=True)
            local_proto.write_bytes(read_member(remote, infos[proto_path]))
        rows = parse_protocol(local_proto.read_text())
        picked = choose(rows, *PLAN[split], rng)
        for r in picked:
            member = f"{AUDIO_DIR[split]}{r['utt']}.flac"
            dest = RAW / member
            manifest.append({"path": str(dest.relative_to(ROOT)).replace("\\", "/"), "split": split, **r})
            if not dest.exists():
                todo.append((infos[member], dest))
        print(f"{split}: picked {len(picked)} of {len(rows)} "
              f"({sum(r['label'] == 'bonafide' for r in picked)} bonafide)", flush=True)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "split", "speaker", "utt", "attack", "label"])
        w.writeheader()
        w.writerows(manifest)

    total_mb = sum(i.compress_size for i, _ in todo) / 1e6
    print(f"Downloading {len(todo)} files ({total_mb:.0f} MB) with {workers} workers...", flush=True)
    todo.sort(key=lambda t: t[0].header_offset)
    done = 0

    def fetch(item):
        info, dest = item
        data = read_member(remote, info)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(dest)

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(fetch, t) for t in todo]
        for fut in as_completed(futures):
            fut.result()
            done += 1
            if done % 200 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} files", flush=True)
    print(f"Done. Manifest: {MANIFEST}", flush=True)


if __name__ == "__main__":
    main(workers=int(sys.argv[1]) if len(sys.argv) > 1 else 6)
