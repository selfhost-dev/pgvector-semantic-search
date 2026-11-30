import os
import duckdb

YEARS = (2021, 2022, 2023, 2024)
N_QUERIES = 1_000
N_CORPUS = 1_000_000
OUT = "data/titles.parquet"

os.makedirs("data", exist_ok=True)

paths = ", ".join(
    f"'hf://datasets/open-index/hacker-news/data/{y}/*.parquet'" for y in YEARS
)

# One row per distinct title (earliest post wins), then a fixed, repeatable
# order based on a hash of the title, so everyone gets the same split.
con = duckdb.connect()
con.execute(f"""
    COPY (
        WITH stories AS (
            SELECT CAST(id AS BIGINT) AS id, title, time
            FROM read_parquet([{paths}])
            WHERE type = 1 AND title != ''
        ),
        dedup AS (
            SELECT id, title, time,
                   row_number() OVER (PARTITION BY title ORDER BY time, id) AS dup
            FROM stories
        ),
        ordered AS (
            SELECT id, title, time,
                   row_number() OVER (ORDER BY hash(title), id) AS rn
            FROM dedup
            WHERE dup = 1
        )
        SELECT id, title,
               CASE WHEN rn <= {N_QUERIES} THEN 'query' ELSE 'corpus' END AS role,
               CASE WHEN rn <= {N_QUERIES} THEN rn ELSE rn - {N_QUERIES} END AS pos
        FROM ordered
        WHERE rn <= {N_QUERIES + N_CORPUS}
    ) TO '{OUT}' (FORMAT PARQUET)
""")

rows = con.execute(
    f"SELECT role, count(*), min(pos), max(pos) FROM read_parquet('{OUT}') GROUP BY role"
).fetchall()
for role, n, lo, hi in sorted(rows):
    print(f"{role}: {n} rows (pos {lo} to {hi})")

corpus_n = dict((r[0], r[1]) for r in rows).get("corpus", 0)
if corpus_n < N_CORPUS:
    print(f"WARNING: corpus has only {corpus_n} rows, below {N_CORPUS}")
print(f"The 100k run uses corpus rows with pos <= 100000. Saved to {OUT}")