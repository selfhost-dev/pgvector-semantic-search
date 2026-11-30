import argparse
import csv
import os
import platform
import time

import duckdb
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL = "all-MiniLM-L6-v2"
SRC = "data/titles.parquet"

ap = argparse.ArgumentParser()
ap.add_argument("--role", choices=["query", "corpus"], required=True)
ap.add_argument("--start", type=int, required=True, help="first position, 1-based")
ap.add_argument("--end", type=int, required=True, help="last position, inclusive")
ap.add_argument("--batch", type=int, default=256)
args = ap.parse_args()

out_vec = f"data/emb_{args.role}_{args.start}_{args.end}.npy"
out_pos = f"data/pos_{args.role}_{args.start}_{args.end}.npy"

if os.path.exists(out_vec):
    print(f"{out_vec} already exists, skipping")
    raise SystemExit(0)

rows = duckdb.execute(
    f"SELECT pos, title FROM read_parquet('{SRC}') "
    f"WHERE role = '{args.role}' AND pos BETWEEN {args.start} AND {args.end} "
    f"ORDER BY pos"
).fetchall()
positions = np.array([r[0] for r in rows], dtype=np.int64)
titles = [r[1] for r in rows]
print(f"Embedding {len(titles)} titles ({args.role} {args.start} to {args.end})")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = SentenceTransformer(MODEL, device=device)
print("Device:", device, "| dimensions:", model.get_sentence_embedding_dimension())

t0 = time.perf_counter()
vectors = model.encode(
    titles,
    batch_size=args.batch,
    normalize_embeddings=True,
    convert_to_numpy=True,
    show_progress_bar=True,
).astype(np.float32)
secs = time.perf_counter() - t0

np.save(out_vec, vectors)
np.save(out_pos, positions)

rate = len(titles) / secs
print(f"Embedded {len(titles)} titles in {secs:.1f} s ({rate:.0f} titles/s)")
print("Saved:", out_vec, vectors.shape, vectors.dtype)

os.makedirs("results", exist_ok=True)
log = "results/embed_log.csv"
new = not os.path.exists(log)
with open(log, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["role", "start", "end", "rows", "seconds", "titles_per_s",
                    "model", "device", "cpu", "batch"])
    w.writerow([args.role, args.start, args.end, len(titles), f"{secs:.1f}",
                f"{rate:.0f}", MODEL, device, platform.processor(), args.batch])