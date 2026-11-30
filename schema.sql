CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS hn_titles (
    id        bigint PRIMARY KEY,
    pos       integer NOT NULL,
    title     text NOT NULL,
    embedding vector(384) NOT NULL
);

-- No index yet: load the rows first, then build the HNSW index (see index.sql).