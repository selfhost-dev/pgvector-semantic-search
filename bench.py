import argparse
import csv
import datetime
import os
import re
import time
from urllib.parse import urlparse

import numpy as np
import psycopg
from dotenv import load_dotenv

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, required=True, help="row count in the table (label)")
ap.add_argument("--ef", default="40,100,200", help="comma-separated ef_search values")
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--exact-n", type=int, default=200,
                help="number of queries used for the exact-scan ground truth")
ap.add_argument("--retries", type=int, default=3)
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
n_truth = min(args.exact_n, nq)

SEARCH = "SELECT id FROM hn_titles ORDER BY embedding <=> %s::vector LIMIT 10"
today = datetime.date.today().isoformat()
os.makedirs("results", exist_ok=True)


class DB:
    """One connection that reconnects and re-applies its session settings."""

    def __init__(self):
        self.conn = None
        self.indexscan = "on"
        self.ef = None
        self.reconnects = 0
        self.connect()

    def connect(self):
        try:
            self.conn = psycopg.connect(
                url, connect_timeout=30, autocommit=True,
                keepalives=1, keepalives_idle=20, keepalives_interval=10, keepalives_count=5,
            )
        except psycopg.OperationalError as e:
            raise SystemExit(
                "Connection failed. If your public address changed, update the "
                "allow-list in the console and rerun. " + scrub(str(e))
            )
        self.apply()

    def apply(self):
        self.conn.execute("SET statement_timeout = 0")
        self.conn.execute("SET effective_cache_size = '3GB'")
        self.conn.execute(f"SET enable_indexscan = {self.indexscan}")
        if self.ef is not None:
            self.conn.execute(f"SET hnsw.ef_search = {self.ef}")

    def query(self, sql, params=None):
        """Returns (rows, seconds). Only the successful attempt is timed."""
        for attempt in range(args.retries + 1):
            try:
                t0 = time.perf_counter()
                rows = self.conn.execute(sql, params).fetchall()
                return rows, time.perf_counter() - t0
            except (psycopg.OperationalError, psycopg.InterfaceError) as e:
                if attempt == args.retries:
                    raise SystemExit("Giving up after retries: " + scrub(str(e)))
                self.reconnects += 1
                print(f"\n  connection problem, reconnecting (try {attempt + 1}): "
                      + scrub(str(e)).splitlines()[0])
                try:
                    self.conn.close()
                except Exception:
                    pass
                time.sleep(5 * (attempt + 1))
                self.connect()


def pct(values_ms, p):
    return float(np.percentile(np.array(values_ms), p))


db = DB()


def save_plan(label):
    sql = (
        "EXPLAIN (ANALYZE, BUFFERS) SELECT id FROM hn_titles "
        f"ORDER BY embedding <=> '{qvecs[0]}'::vector LIMIT 10"
    )
    rows, _ = db.query(sql)
    text = "\n".join(r[0] for r in rows)
    text = re.sub(r"'\[[^\]]*\]'::vector", "'[query vector]'::vector", text)
    path = f"results/explain_{args.rows}_{label}.txt"
    with open(path, "w") as f:
        f.write(text + "\n")
    return text, path


# ---- Checks before measuring ----
n = db.query("SELECT count(*) FROM hn_titles")[0][0][0]
idx = db.query(
    "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
    "WHERE c.relname = 'hn_titles_hnsw'"
)[0]
if not idx or not idx[0][0]:
    raise SystemExit("Index hn_titles_hnsw is missing or not valid. Build it first.")
settings = dict(db.query(
    "SELECT name, setting FROM pg_settings WHERE name IN "
    "('shared_buffers', 'effective_cache_size', 'maintenance_work_mem')"
)[0])
print(f"Table rows: {n} (labelled {args.rows}) | queries: {nq} | exact-scan queries: {n_truth} | date: {today}")
print(f"Server shared_buffers: {settings['shared_buffers']} x 8kB | index valid: True")
if n != args.rows:
    print(f"WARNING: table has {n} rows but --rows is {args.rows}")

# ---- Exact scan (ground truth), saved to disk and resumable ----
tpath = f"data/truth_{args.rows}.npy"
mpath = f"data/truth_{args.rows}_ms.npy"
ppath = f"data/truth_{args.rows}_partial.npz"

if os.path.exists(tpath) and os.path.exists(mpath):
    truth = np.load(tpath)
    exact_ms = np.load(mpath)
    n_truth = min(n_truth, len(truth))
    truth, exact_ms = truth[:n_truth], exact_ms[:n_truth]
    print(f"Loaded saved ground truth for {n_truth} queries (exact scan skipped)")
else:
    db.indexscan = "off"
    db.apply()
    text, path = save_plan("exact")
    print("Exact plan saved to", path, "| uses Seq Scan:", "Seq Scan" in text,
          "| uses hnsw:", "hnsw" in text)
    ids_list, ms_list = [], []
    if os.path.exists(ppath):
        z = np.load(ppath)
        ids_list, ms_list = list(z["ids"]), list(z["ms"])
        print(f"Resuming exact scan from query {len(ids_list)}")
    print(f"Running {n_truth} exact queries...")
    for i in range(len(ids_list), n_truth):
        rows, secs = db.query(SEARCH, (qvecs[i],))
        ids_list.append(np.array([r[0] for r in rows], dtype=np.int64))
        ms_list.append(secs * 1000.0)
        if i < 5:
            print(f"  exact query {i + 1}: {secs * 1000:.0f} ms")
        if (i + 1) % 20 == 0 or i + 1 == n_truth:
            np.savez(ppath, ids=np.array(ids_list), ms=np.array(ms_list))
            print(f"  exact {i + 1}/{n_truth}", end="\r")
    print()
    truth, exact_ms = np.array(ids_list), np.array(ms_list)
    np.save(tpath, truth)
    np.save(mpath, exact_ms)
    db.indexscan = "on"
    db.apply()

ex50, ex95 = pct(exact_ms, 50), pct(exact_ms, 95)
print(f"Exact scan ({n_truth} queries): p50 {ex50:.1f} ms, p95 {ex95:.1f} ms")


def run_all():
    ids, secs = [], []
    for v in qvecs:
        rows, s = db.query(SEARCH, (v,))
        ids.append([r[0] for r in rows])
        secs.append(s * 1000.0)
    return ids, secs


# ---- HNSW at each ef_search ----
log = "results/bench_log.csv"
new = not os.path.exists(log)
summary = []
with open(log, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["date", "rows", "mode", "ef_search", "run", "queries",
                    "p50_ms", "p95_ms", "recall_at_10"])
    w.writerow([today, args.rows, "exact", "", 1, n_truth, f"{ex50:.1f}", f"{ex95:.1f}", "1.0000"])
    f.flush()

    for ef in ef_values:
        db.ef = ef
        db.apply()
        for v in qvecs[: args.warmup]:
            db.query(SEARCH, (v,))
        text, path = save_plan(f"index_ef{ef}")
        print(f"ef_search={ef}: plan saved to {path} | uses hnsw: {'hnsw' in text}")
        if "hnsw" not in text:
            raise SystemExit("The index plan does not use hnsw. Stopping.")
        for run in range(1, args.runs + 1):
            ids, secs = run_all()
            rec = float(np.mean([
                len(set(truth[i].tolist()) & set(ids[i])) / 10.0 for i in range(n_truth)
            ]))
            p50, p95 = pct(secs, 50), pct(secs, 95)
            w.writerow([today, args.rows, "hnsw", ef, run, nq,
                        f"{p50:.1f}", f"{p95:.1f}", f"{rec:.4f}"])
            f.flush()
            summary.append((ef, run, p50, p95, rec))
            print(f"  ef={ef} run {run}: p50 {p50:.1f} ms, p95 {p95:.1f} ms, recall@10 {rec:.4f}")

with open("results/bench_notes.txt", "a") as f:
    f.write(f"{today} rows={args.rows}: latency on {nq} queries; recall@10 and exact-scan "
            f"latency on the first {n_truth} queries; reconnects={db.reconnects}; "
            f"shared_buffers={settings['shared_buffers']} x 8kB\n")

print()
print(f"{'ef_search':>9} {'p50 ms':>8} {'p95 ms':>8} {'recall@10':>10}   (mean of {args.runs} runs)")
for ef in ef_values:
    rows_ef = [s for s in summary if s[0] == ef]
    print(f"{ef:>9} {np.mean([s[2] for s in rows_ef]):>8.1f} "
          f"{np.mean([s[3] for s in rows_ef]):>8.1f} {np.mean([s[4] for s in rows_ef]):>10.4f}")
print(f"Exact scan: p50 {ex50:.1f} ms, p95 {ex95:.1f} ms ({n_truth} queries)")
print(f"Reconnects during the run: {db.reconnects}")    