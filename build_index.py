import argparse
import csv
import os
import time
from urllib.parse import urlparse

import psycopg
from dotenv import load_dotenv

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, default=16)
ap.add_argument("--efc", type=int, default=64, help="ef_construction")
ap.add_argument("--name", default="hn_titles_hnsw")
ap.add_argument("--drop", action="store_true", help="drop the index first (rebuild)")
ap.add_argument("--mwm", default="256MB")
ap.add_argument("--workers", type=int, default=0)
args = ap.parse_args()

load_dotenv()
url = os.environ.get("DATABASE_URL")
if not url:
    raise SystemExit("DATABASE_URL is missing. Put it in .env (see .env.example).")
host = urlparse(url).hostname or ""


def scrub(msg: str) -> str:
    return msg.replace(host, "<HOST>") if host else msg


try:
    conn = psycopg.connect(
        url, connect_timeout=30, autocommit=True,
        keepalives=1, keepalives_idle=20, keepalives_interval=10, keepalives_count=5,
    )
except psycopg.OperationalError as e:
    raise SystemExit("Connection failed: " + scrub(str(e)))

try:
    rows = conn.execute("SELECT count(*) FROM hn_titles").fetchone()[0]
    mwm = conn.execute("SHOW maintenance_work_mem").fetchone()[0]
    workers = conn.execute("SHOW max_parallel_maintenance_workers").fetchone()[0]
    print(f"Rows: {rows} | maintenance_work_mem: {mwm} | parallel workers: {workers}")
    print(f"Index {args.name}: m={args.m}, ef_construction={args.efc}")

    conn.execute("SET statement_timeout = 0")
    conn.execute(f"SET max_parallel_maintenance_workers = {args.workers}")
    conn.execute(f"SET maintenance_work_mem = '{args.mwm}'")
    mwm = conn.execute("SHOW maintenance_work_mem").fetchone()[0]
    conn.add_notice_handler(lambda d: print("NOTICE:", d.message_primary))
    if args.drop:
        conn.execute(f"DROP INDEX IF EXISTS {args.name}")
        print("Dropped old index (if it existed)")

    sql = (
        f"CREATE INDEX {args.name} ON hn_titles "
        f"USING hnsw (embedding vector_cosine_ops) "
        f"WITH (m = {args.m}, ef_construction = {args.efc})"
    )
    print("Building... (watch Metrics > Memory in the console)")
    t0 = time.perf_counter()
    conn.execute(sql)
    secs = time.perf_counter() - t0

    idx_bytes, idx_pretty = conn.execute(
        f"SELECT pg_relation_size('{args.name}'), pg_size_pretty(pg_relation_size('{args.name}'))"
    ).fetchone()
    db_pretty = conn.execute(
        "SELECT pg_size_pretty(pg_database_size(current_database()))"
    ).fetchone()[0]
    conn.execute("ANALYZE hn_titles")

    print(f"Build time: {secs:.1f} s")
    print(f"Index size: {idx_pretty} ({idx_bytes} bytes)")
    print(f"Database size: {db_pretty}")

    os.makedirs("results", exist_ok=True)
    log = "results/index_log.csv"
    new = not os.path.exists(log)
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["rows", "m", "ef_construction", "build_seconds",
                        "index_bytes", "db_size", "maintenance_work_mem", "workers"])
        w.writerow([rows, args.m, args.efc, f"{secs:.1f}", idx_bytes, db_pretty, mwm, workers])
except psycopg.Error as e:
    raise SystemExit("Database error: " + scrub(str(e)))