# Database Connectivity Troubleshooting & Stabilization (Stage B.2.1)

## Root Cause of `rag-live-ac5c5080d7` Failure

During Stage B.2 live recovery (`rag-live-ac5c5080d7`), `init_db_pool()` failed before any external AI provider dispatch with:

```text
PoolTimeout: pool initialization incomplete after 10.0 sec
```

### Diagnostic Findings

1. **Endpoint:** Supabase Session Pooler (`aws-1-ap-southeast-1.pooler.supabase.com:5432`).
2. **Network & TLS:** IPv4 DNS resolution and TCP port `5432` connectivity succeeded; direct `psycopg.AsyncConnection.connect` under Windows `SelectorEventLoop` succeeded with SSL active and `pgvector` `0.8.2`.
3. **Why `verify_ingestion.py` passed while `AsyncConnectionPool` timed out:**
   - `scripts/verify_ingestion.py` uses synchronous `psycopg.connect(...)` without `AsyncConnectionPool` background worker startup.
   - `app/database/connection.py` previously reused `settings.db_connect_timeout` (`10.0`s) for both per-connection `connect_timeout` and `pool.open(wait=True, timeout=...)`, and called `await pool.close()` without a timeout on failure.

## Stabilization Changes

- **`app/config.py` & `.env.example`:** Added `db_pool_init_timeout: float = Field(default=25.0, ge=5.0, le=60.0)` (`DB_POOL_INIT_TIMEOUT=25`).
- **`app/database/connection.py`:**
  - `init_db_pool()` now calls `await pool.open(wait=True, timeout=float(settings.db_pool_init_timeout))`.
  - On initialization failure, `await pool.close(timeout=2.0)` ensures bounded cleanup and logs only the sanitized exception type without exposing credentials.
- **Windows Event Loop:** `run.py` (when `--reload` is disabled) and `scripts/verify_rag_generation_live.py` configure `SelectorEventLoop` (`WindowsSelectorEventLoopPolicy` / `SelectorEventLoop`), which is required by Psycopg 3 async on Windows.
- **Authorization Ordering:** `scripts/verify_rag_generation_live.py` initializes the DB pool *before* calling `PersistedConsumedAuthorizationRegistry.claim_once()` so a transient DB timeout never consumes a single-use authorization.
- **Strict Read-Only Transactions (Stage B.3):** `read_only_transaction(conn)` in `app/database/connection.py` wraps retrieval in `conn.transaction()`, executes `SET TRANSACTION READ ONLY;` and `SHOW transaction_read_only;`, and fails closed if `transaction_read_only != 'on'`. Note: `postgres` retains `BYPASSRLS`; production deployment remains blocked until a least-privilege `NOBYPASSRLS` role is configured.

## Verification Evidence

- **3 Sequential Pool Stability Checks:** All 3 runs passed (`init_ms`: `376.68`, `307.67`, `415.58`; `query_ms`: `186.67`, `168.98`, `193.10`; `SELECT 1` = `(1,)`).
- **FastAPI Lifespan (`run.py`):** 2 clean startups/shutdowns; `/`, `/health`, `/health/db`, `/docs`, `/openapi.json` all returned HTTP `200` (`/health/db` returned `pgvector_version: "0.8.2"`).
- **Database Integrity:** `verify_database_schema.py` and `verify_ingestion.py` passed (`630` knowledge records, `130` `vector(768)` embeddings, `0` errors).
