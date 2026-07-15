CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS btree_gin;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- The complete normative schema is ../../04-data-and-storage/canonical-schema.sql.
-- Alembic owns application tables after bootstrap. Do not add mutable schema here.
