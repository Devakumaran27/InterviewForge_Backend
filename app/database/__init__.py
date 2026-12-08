"""Database connection management package."""

from app.database.connection import (
    close_db_pool,
    get_db_connection,
    init_db_pool,
)
from app.database.repositories import (
    CatalogRepository,
    IngestionRunRepository,
    RAGStorageRepository,
)
from app.database.schema_validator import DatabaseSchemaValidator
from app.database.vector_store import (
    VectorStore,
    compute_embedding_config_hash,
    register_pgvector_adapter,
)

__all__ = [
    "CatalogRepository",
    "DatabaseSchemaValidator",
    "IngestionRunRepository",
    "RAGStorageRepository",
    "VectorStore",
    "close_db_pool",
    "compute_embedding_config_hash",
    "get_db_connection",
    "init_db_pool",
    "register_pgvector_adapter",
]
