#!/usr/bin/env python
"""
Step 03 - Stream the raw Toys_and_Games review file and keep ONLY reviews that
belong to the official 5-core benchmark subset (user AND item both in 5-core).

The full file (7.32 GB uncompressed / 1.95 GB gzip) is never stored on disk:
it is streamed through curl -> this process -> Parquet shards of kept rows.
Resumable: if the connection drops we restart curl from the last byte offset.

Usage:  python scripts/03_stream_reviews.py [--source hf|ucsd]
"""
import argparse, csv, os, subprocess, sys, time, io
from pathlib import Path
import orjson
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
FIVECORE = ROOT / "data/amazon/raw/5core_rating_only_Toys_and_Games.csv"
OUT_DIR = ROOT / "data/amazon/interim/reviews_5core"
STATE = ROOT / "data/amazon/interim/reviews_5core.state.json"

SOURCES = {
    "hf":   ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw/review_categories/Toys_and_Games.jsonl", False),
    "ucsd": ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/Toys_and_Games.jsonl.gz", True),
}

SCHEMA = pa.schema([
    ("rating", pa.float32()), ("title", pa.string()), ("text", pa.string()),
    ("asin", pa.string()), ("parent_asin", pa.string()), ("user_id", pa.string()),
    ("timestamp", pa.int64()), ("helpful_vote", pa.int32()),
    ("verified_purchase", pa.bool_()), ("n_images", pa.int16()),
])
COLS = [f.name for f in SCHEMA]
SHARD_ROWS = 250_000


def load_5core_sets():
    users, items = set(), set()
    with open(FIVECORE, newline="") as f:
        r = csv.reader(f); next(r)
        for u, i, *_ in r:
            users.add(u); items.add(i)
    return users, items


def open_stream(url, gz, offset):
    cmd = ["curl", "-sL", "--retry", "3", "--fail", url]
    if offset:
        cmd[-1:-1] = ["-r", f"{offset}-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 20)
    if gz:  # gzip can't resume mid-stream; only offset 0 is supported for ucsd
        assert offset == 0, "gzip source cannot resume; re-run with --source hf"
        g = subprocess.Popen(["gzip", "-dc"], stdin=p.stdout, stdout=subprocess.PIPE, bufsize=1 << 20)
        return p, g.stdout
    return p, p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="hf", choices=SOURCES)
    a = ap.parse_args()
    url, gz = SOURCES[a.source]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    users, items = load_5core_sets()
    print(f"5-core sets: {len(users):,} users, {len(items):,} items ({time.time()-t0:.0f}s)", flush=True)

    offset, seen, kept, shard = 0, 0, 0, 0
    if STATE.exists() and not gz:
        s = orjson.loads(STATE.read_bytes()); offset, seen, kept, shard = s["offset"], s["seen"], s["kept"], s["shard"]
        print(f"resuming at byte {offset:,} (seen {seen:,}, kept {kept:,}, shard {shard})", flush=True)

    buf = {c: [] for c in COLS}
    def flush():
        nonlocal shard
        if not buf["rating"]: return
        tbl = pa.table({c: pa.array(buf[c], type=SCHEMA.field(c).type) for c in COLS})
        pq.write_table(tbl, OUT_DIR / f"part-{shard:04d}.parquet", compression="zstd")
        shard += 1
        for c in COLS: buf[c].clear()
        STATE.write_bytes(orjson.dumps({"offset": offset, "seen": seen, "kept": kept, "shard": shard}))

    attempt = 0
    while True:
        attempt += 1
        proc, stream = open_stream(url, gz, offset)
        partial = b""
        last_log = time.time()
        try:
            for raw in stream:
                if not raw.endswith(b"\n"):
                    partial = raw; break
                offset += len(raw); seen += 1
                d = orjson.loads(raw)
                if d["parent_asin"] in items and d["user_id"] in users:
                    buf["rating"].append(d.get("rating")); buf["title"].append(d.get("title") or "")
                    buf["text"].append(d.get("text") or ""); buf["asin"].append(d.get("asin"))
                    buf["parent_asin"].append(d["parent_asin"]); buf["user_id"].append(d["user_id"])
                    buf["timestamp"].append(int(d.get("timestamp") or 0)); buf["helpful_vote"].append(int(d.get("helpful_vote") or 0))
                    buf["verified_purchase"].append(bool(d.get("verified_purchase"))); buf["n_images"].append(len(d.get("images") or []))
                    kept += 1
                    if len(buf["rating"]) >= SHARD_ROWS: flush()
                if seen % 500_000 == 0:
                    el = time.time() - t0
                    print(f"[{el/60:5.1f} min] seen {seen:>11,}  kept {kept:>10,}  {offset/1e9:5.2f} GB  {offset/1e6/el:5.1f} MB/s", flush=True)
            rc = proc.wait()
            if rc == 0 and not partial:
                break
            print(f"stream ended early (rc={rc}, partial={len(partial)}B) - retry {attempt}", flush=True)
        except Exception as e:
            print(f"error: {e!r} - retry {attempt}", flush=True)
            proc.kill()
        if gz or attempt > 20: sys.exit("giving up")
        flush(); time.sleep(5)

    flush()
    (OUT_DIR / "_SUCCESS").write_text(orjson.dumps({"seen": seen, "kept": kept, "bytes": offset, "shards": shard, "source": a.source, "seconds": time.time()-t0}).decode())
    print(f"DONE: seen {seen:,} reviews, kept {kept:,} (5-core) in {(time.time()-t0)/60:.1f} min, {shard} shards", flush=True)


if __name__ == "__main__":
    main()
