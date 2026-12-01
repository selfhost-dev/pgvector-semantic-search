"""Small semantic search API: GET /search?q=... returns the 10 nearest titles."""
import os

import psycopg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from sentence_transformers import SentenceTransformer

load_dotenv()
DATABASE_URL = os.environ["DATABASE_URL"]

# Same model that embedded the corpus (384 dimensions).
model = SentenceTransformer("all-MiniLM-L6-v2")

app = FastAPI(title="pgvector semantic search")

SEARCH_SQL = """
SELECT id, title, embedding <=> %s::vector AS distance
FROM hn_titles
ORDER BY embedding <=> %s::vector
LIMIT 10
"""


@app.get("/search")
def search(
    q: str = Query(..., min_length=1, max_length=500),
    ef_search: int = Query(100, ge=10, le=1000),
):
    # Normalized vectors, so cosine distance (<=>) matches the index's operator class.
    vec = model.encode(q, normalize_embeddings=True)
    literal = "[" + ",".join(f"{x:.6g}" for x in vec) + "]"
    try:
        with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
            conn.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(ef_search),))
            rows = conn.execute(SEARCH_SQL, (literal, literal)).fetchall()
    except psycopg.Error as exc:
        raise HTTPException(status_code=503, detail=f"database error: {type(exc).__name__}")
    return [
        {
            "id": r[0],
            "title": r[1],
            "distance": round(float(r[2]), 4),
            "hn_link": f"https://news.ycombinator.com/item?id={r[0]}",
        }
        for r in rows
    ]