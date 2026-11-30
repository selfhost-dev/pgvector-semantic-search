import argparse
import csv
import glob
import os
import re
import time
from urllib.parse import urlparse

import duckdb
import numpy as np
import psycopg
from dotenv import load_dotenv

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, required=True, help="load corpus positions 1..limit")
ap.add_argument("--batch", type=int, default=5000, help="rows per COPY batch")
args = ap.parse_args()

load_dotenv()
url = os.environ.get("DATABASE_URL")
if not url:
    raise SystemExit("DATABASE_URL is missing. Put it in .env (see .env.example).")
host = urlparse(url).hostname or ""


def scrub(msg: str) -> str:
    return msg.replace(host, "<HOST>") if host else msg


# Titles and ids for the wanted positions
rows = duckdb.execute(
    "SELECT pos, id, title FROM read_parquet('data/titles.parquet') "
    f"WHERE role = 'corpus' AND pos <= {args.limit}"
).fetchall()
meta = {pos: (id_, title.replace("\x00", "")) for pos, id_, title in rows}
print(f"Wanted: {len(meta)} corpus rows (pos 1 to {args.limit})")

# Embedding chunk files, in order
pos_files = glob.glob("data/pos_corpus_*_*.npy")
pos_files.sort(key=lambda p: int(re.search(r"pos_corpus_(\d+)_", p).group(1)))
if not pos_files:
    raise SystemExit("No embedding files found in data/. Run embed.py first.")

try:
    conn = psycopg.connect(
    url, connect_timeout=30,
    keepalives=1, keepalives_idle=20, keepalives_interval=10, keepalives_count=5,
    )
except psycopg.OperationalError as e:
    raise SystemExit("Connection failed: " + scrub(str(e)))

with conn:
    done = conn.execute("SELECT coalesce(max(pos), 0) FROM hn_titles").fetchone()[0]
    print(f"Already in the table up to pos {done}")

    loaded = 0
    t0 = time.perf_counter()
    for pf in pos_files:
        positions = np.load(pf)
        vectors = np.load(pf.replace("pos_corpus_", "emb_corpus_"))
        keep = np.where((positions > done) & (positions <= args.limit))[0]
        if len(keep) == 0:
            continue
        for s in range(0, len(keep), args.batch):
            idx = keep[s:s + args.batch]
            with conn.cursor() as cur:
                with cur.copy(
                    "COPY hn_titles (id, pos, title, embedding) FROM STDIN"
                ) as cp:
                    for i in idx:
                        pos = int(positions[i])
                        id_, title = meta[pos]
                        vec = "[" + ",".join(f"{x:.6g}" for x in vectors[i]) + "]"
                        cp.write_row((id_, pos, title, vec))
            conn.commit()
            loaded += len(idx)
            print(f"  loaded {loaded} rows", end="\r")
    secs = time.perf_counter() - t0
    print()

    rate = loaded / secs if secs > 0 else 0
    print(f"Loaded {loaded} rows in {secs:.1f} s ({rate:.0f} rows/s)")

    # Fresh statistics so the planner makes good choices
    conn.autocommit = True
    conn.execute("ANALYZE hn_titles")

    n = conn.execute("SELECT count(*) FROM hn_titles").fetchone()[0]
    size = conn.execute(
        "SELECT pg_size_pretty(pg_total_relation_size('hn_titles'))"
    ).fetchone()[0]
    print(f"Rows in table: {n} | table size: {size}")

os.makedirs("results", exist_ok=True)
log = "results/load_log.csv"
new = not os.path.exists(log)
with open(log, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["limit", "rows_loaded", "seconds", "rows_per_s", "batch", "table_size"])
    w.writerow([args.limit, loaded, f"{secs:.1f}", f"{rate:.0f}", args.batch, size])