# pgvector semantic search on Selfhost.dev Managed PostgreSQL

Built by Biswarup Mukherjee. A small semantic search API over 1,000,000 Hacker News titles,
using pgvector 0.8.6 and an HNSW index on a Selfhost.dev Managed PostgreSQL 18
database, measured at 100k and at 1M rows. All measurements are my own,
taken on 2026-11-30 and 2026-12-01.

Write-up: <link to the Google Doc>

## What was used

| Item | Value |
|---|---|
| Database | Selfhost.dev Managed PostgreSQL 18, pgvector 0.8.6 |
| Instance | t4g.medium, 2 vCPU, 4 GiB RAM, 8 GB gp3 storage, ap-south-1 |
| Embedding model | all-MiniLM-L6-v2 (384 dimensions), run on a laptop CPU, batch size 256 |
| Distance | cosine (`vector_cosine_ops`, operator `<=>`) on normalized vectors |
| Index | HNSW, m = 16, ef_construction = 64 |
| Corpus | <dataset name and link>, licence: <licence> |
| Client | Windows laptop, connected over the internet (no TLS: `ssl = off`, checked 2026-12-01) |

## How the pieces connect

```mermaid
flowchart LR
    HN["Hacker News titles<br/>(public dataset)"] -->|1| EMB["embed.py<br/>all-MiniLM-L6-v2, CPU"]
    EMB -->|2| CACHE[("emb_corpus_*.npy<br/>pos_corpus_*.npy<br/>local cache")]
    CACHE -->|3| LOAD["load.py"]
    LOAD -->|4| PG[("Selfhost.dev Managed PostgreSQL 18<br/>pgvector 0.8.6, table hn_titles")]
    IDX["build_index.py"] -->|5| PG
    API["api.py<br/>GET /search?q="] -->|6| PG
    BENCH["bench.py"] -->|7| PG
    BENCH -->|8| RES[("results/*.csv, explain_*.txt")]
```

1. `embed.py` reads the titles and turns each one into a 384-dimension vector on the laptop CPU.
2. The vectors and each title's position are saved to `.npy` files, so a failed load never means re-embedding.
3. `load.py` reads the cached vectors and titles.
4. `load.py` bulk-loads them into `hn_titles` with `COPY`, over the network on port 5432.
5. `build_index.py` creates the HNSW index on the `embedding` column.
6. `api.py` embeds the query text and runs one SQL statement with `ORDER BY embedding <=> ... LIMIT 10`.
7. `bench.py` runs held-out queries against the HNSW index and against an exact scan (`enable_indexscan = off`).
8. `bench.py` writes latency and recall to `results/`, with the saved query plans.

The database accepts connections only from addresses on its allow-list
(Configuration > Network > Specific IP ranges).

## Setup

1. In the Selfhost.dev console, create a Managed PostgreSQL database and note its size and region.
2. Open Configuration > Network, choose Specific IP ranges, and add your own public address as a /32.
   If you connect through a gateway, run `SELECT inet_client_addr();` from a working connection
   to see the address the database sees.
3. Connect with `psql` and run `schema.sql`. pgvector 0.8.6 was already installed on my database,
   and `CREATE EXTENSION vector;` reported that it already existed.
4. Copy `.env.example` to `.env` and fill in `DATABASE_URL`. Never commit `.env`.
5. Create a virtual environment and install the dependencies:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The 1M table plus its HNSW index came to 3,832 MB, so give the database more than
the 1 GB of storage that a small instance may start with.

## Run order

```
python embed.py <options>
python load.py --limit 100000
python build_index.py --m 16 --efc 64 --name hn_titles_hnsw --mwm 256MB --workers 0
python bench.py --rows 100000 --ef 40,100,200 --exact-n 1000

python load.py --limit 1000000
python build_index.py --m 16 --efc 64 --name hn_titles_hnsw --mwm 2GB --workers 2
python bench.py --rows 1000000 --ef 40,100,200,400 --exact-n 200

uvicorn api:app
```

`load.py` resumes: it skips rows that are already in the table, so the 100k set is the
first 100k rows of the 1M set. Load first, then build the index, and do not insert into
an existing HNSW index at this scale.

## Files

| File | Purpose |
|---|---|
| `schema.sql` | `CREATE EXTENSION vector` and the `hn_titles` table |
| `embed.py` | Embeds titles in batches and caches them to disk, logging time per chunk |
| `load.py` | Bulk-loads cached embeddings with `COPY`, with `--limit` and resume |
| `index.sql`, `build_index.py` | HNSW index creation and build log |
| `api.py` | FastAPI app with one `GET /search?q=` endpoint |
| `bench.py` | Latency and recall benchmark against the HNSW index and an exact scan |
| `sessions.py` | Lists other sessions on the database, or terminates one by pid. Use with care. |
| `results/` | Raw CSV logs and `EXPLAIN (ANALYZE, BUFFERS)` plans |
| `.env.example` | Placeholder connection string |

## Results

Date: 2026-12-01 for 1M, 2026-11-30 for 100k. Instance: t4g.medium, 4 GiB RAM.
Latency is the whole round trip from my laptop. 3 runs per setting, 1,000 queries per run
(1M exact scan: 200 queries). Recall@10 is measured against the exact scan on the same queries.

| Rows | ef_search | p50 (ms) | p95 (ms) | Recall@10 |
|---|---|---|---|---|
| 1M | exact scan | 717.2 | 752.3 | 1.000 |
| 1M | 40 | 80.5 | 200.6 | 0.9200 |
| 1M | 100 | 77.4 | 197.8 | 0.9550 |
| 1M | 200 | 98.1 | 274.3 | 0.9795 |
| 1M | 400 | 108.4 | 396.6 | 0.9850 |

The ef=40 and ef=100 p50 values are within run-to-run noise. The ef=40 and 200 rows come from one
warm pass, and the ef=100 and 400 rows from a later one. Raw rows are in `results/bench_log.csv`.
100k results are in the same file (p50 about 105 ms for HNSW against 102.6 ms for the
exact scan, recall about 1.0).

Server-side time for one query (`EXPLAIN (ANALYZE, BUFFERS)`):

| Plan | Execution time |
|---|---|
| HNSW, ef_search = 100 | 5.4 ms |
| HNSW, ef_search = 400 | 24.0 ms |
| Exact scan (parallel seq scan, 2 workers) | 854 ms |

Most of the laptop-side latency of an HNSW query is network round trip, not the index.
The exact-scan plan used the stored embedding of one row as its query vector.

### Index build, sizes and RAM

| Rows | m | ef_construction | Build time | Index size | Database size | maintenance_work_mem | Parallel workers |
|---|---|---|---|---|---|---|---|
| 100k | 16 | 64 | 100.2 s | 195 MiB | 391 MB | 256 MB | 0 |
| 1M | 16 | 64 | 1,418.9 s | 1,944 MiB | 3,832 MB | 2 GB | 2 |

At 1M rows the table (1,850 MB) and index (1,944 MB) together are about 93% of the
instance's 4 GiB of RAM.

### Embedding and loading

- Embedding 1M titles took about 99.8 minutes on a laptop CPU (about 167 titles/s).
- The 1M load inserted 900,000 rows in 3,388 s (about 266 rows/s) on top of the 100k already there.
  This rate is limited by the client script, not by Postgres.

### Cost

From Wallet Activity: 24 hourly usage lines between 2026-11-30 and 2026-12-01 added up to about $0.67
(rounded per line), taken from a $5.00 welcome credit.

## Cold-cache note

A first pass at 1M rows ran with a cold cache and was much slower (p50 of 411 to 490 ms at ef=100,
about 1,300 ms at ef=400). Those rows are kept in `results/bench_notes.txt`, not in
`bench_log.csv`. The numbers above come from warm runs.

## Security

No token, key, password or connection string belongs in this repository. `.env` is ignored by git.
The benchmark connection was not encrypted (`ssl = off`).
