import argparse
import csv
import datetime
import os
import time
from urllib.parse import urlparse

import numpy as np
import psycopg
from dotenv import load_dotenv

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, required=True, help="row count in the table (label only)")
ap.add_argument("--ef", default="40,100,200", help="comma-separated ef_search values")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--warmup", type=int, default=50)
args = ap.parse_args()
ef_values = [int(x) for x in args.ef.split(",")]

load_dotenv()
url = os.environ.get("DATABASE_URL")
if not url:
    raise SystemExit("DATABASE_URL is missing. Put it in .env (see .env.example).")
host = urlparse(url).hostname or ""


def scrub(msg: str) -> str:
    return msg.replace(host, "<HOST>") if host else msg


queries = np.load("data/emb_query_1_1000.npy")
qvecs = ["[" + ",".join(f"{x:.6g}" for x in v) + "]" for v in queries]
nq = len(qvecs)

SEARCH = "SELECT id FROM hn_titles ORDER BY embedding <=> %s::vector LIMIT 10"

try:
    conn = psycopg.connect(
        url, connect_timeout=30, autocommit=True,
        keepalives=1, keepalives_idle=20, keepalives_interval=10, keepalives_count=5,
    )
except psycopg.OperationalError as e:
    raise SystemExit("Connection failed: " + scrub(str(e)))

os.makedirs("results", exist_ok=True)
today = datetime.date.today().isoformat()


def run_all():
    """Run every query once. Returns (list of top-10 id lists, list of seconds)."""
    ids, secs = [], []
    for v in qvecs:
        t0 = time.perf_counter()
        rows = conn.execute(SEARCH, (v,)).fetchall()
        secs.append(time.perf_counter() - t0)
        ids.append([r[0] for r in rows])
    return ids, secs


def pct(secs, p):
    return float(np.percentile(np.array(secs) * 1000.0, p))


def save_plan(label, ef=None):
    lit = qvecs[0]
    sql = (
        "EXPLAIN (ANALYZE, BUFFERS) SELECT id FROM hn_titles "
        f"ORDER BY embedding <=> '{lit}'::vector LIMIT 10"
    )
    lines = [r[0] for r in conn.execute(sql).fetchall()]
    text = "\n".join(lines)
    path = f"results/explain_{args.rows}_{label}.txt"
    with open(path, "w") as f:
        f.write(text + "\n")
    return text, path


try:
    n = conn.execute("SELECT count(*) FROM hn_titles").fetchone()[0]
    print(f"Table rows: {n} (labelled {args.rows}) | queries: {nq} | date: {today}")
    conn.execute("SET statement_timeout = 0")

    # ---- Exact scan: ground truth, no index ----
    conn.execute("SET enable_indexscan = off")
    plan, path = save_plan("exact")
    print("Exact plan saved to", path,
          "| uses Seq Scan:", "Seq Scan" in plan, "| uses hnsw:", "hnsw" in plan)
    print(f"Running {nq} exact queries (this is the slow part)...")
    truth, exact_secs = [], []
    for i, v in enumerate(qvecs):
        t0 = time.perf_counter()
        rows = conn.execute(SEARCH, (v,)).fetchall()
        exact_secs.append(time.perf_counter() - t0)
        truth.append(set(r[0] for r in rows))
        if (i + 1) % 100 == 0:
            print(f"  exact {i + 1}/{nq}", end="\r")
    print()
    ex50, ex95 = pct(exact_secs, 50), pct(exact_secs, 95)
    print(f"Exact scan: p50 {ex50:.1f} ms, p95 {ex95:.1f} ms")
    conn.execute("SET enable_indexscan = on")

    # ---- HNSW at each ef_search ----
    log = "results/bench_log.csv"
    new = not os.path.exists(log)
    summary = []
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "rows", "mode", "ef_search", "run", "queries",
                        "p50_ms", "p95_ms", "recall_at_10"])
        w.writerow([today, args.rows, "exact", "", 1, nq, f"{ex50:.1f}", f"{ex95:.1f}", "1.0000"])

        for ef in ef_values:
            conn.execute(f"SET hnsw.ef_search = {ef}")
            for v in qvecs[: args.warmup]:
                conn.execute(SEARCH, (v,)).fetchall()
            plan, path = save_plan(f"index_ef{ef}")
            print(f"ef_search={ef}: plan saved to {path} | uses hnsw: {'hnsw' in plan}")
            for run in range(1, args.runs + 1):
                ids, secs = run_all()
                recalls = [len(truth[i] & set(ids[i])) / 10.0 for i in range(nq)]
                rec = float(np.mean(recalls))
                p50, p95 = pct(secs, 50), pct(secs, 95)
                w.writerow([today, args.rows, "hnsw", ef, run, nq,
                            f"{p50:.1f}", f"{p95:.1f}", f"{rec:.4f}"])
                f.flush()
                summary.append((ef, run, p50, p95, rec))
                print(f"  ef={ef} run {run}: p50 {p50:.1f} ms, p95 {p95:.1f} ms, recall@10 {rec:.4f}")

    print()
    print(f"{'ef_search':>9} {'p50 ms':>8} {'p95 ms':>8} {'recall@10':>10}   (mean of {args.runs} runs)")
    for ef in ef_values:
        rows_ef = [s for s in summary if s[0] == ef]
        print(f"{ef:>9} {np.mean([s[2] for s in rows_ef]):>8.1f} "
              f"{np.mean([s[3] for s in rows_ef]):>8.1f} {np.mean([s[4] for s in rows_ef]):>10.4f}")
    print(f"Exact scan: p50 {ex50:.1f} ms, p95 {ex95:.1f} ms")
except psycopg.Error as e:
    raise SystemExit("Database error: " + scrub(str(e)))