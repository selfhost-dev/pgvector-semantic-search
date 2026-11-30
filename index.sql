-- HNSW index on the normalized MiniLM vectors, cosine distance.
-- m and ef_construction are build-time settings: my starting point is
-- pgvector's defaults (m = 16, ef_construction = 64).
-- ef_search is a query-time setting (SET hnsw.ef_search = ...), not part of the index.
CREATE INDEX IF NOT EXISTS hn_titles_hnsw
    ON hn_titles
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);