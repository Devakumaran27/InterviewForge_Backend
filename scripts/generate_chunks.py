import json
import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.chunking import DocumentChunker
from app.ai.rag.token_counter import TokenCounter

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    """Load validated documents, generate chunks, validate, and write outputs."""
    docs_dir = Path("data/documents")
    chunks_dir = Path("data/chunks")
    reports_dir = Path("data/reports")

    q_docs_path = docs_dir / "question_documents.json"
    r_docs_path = docs_dir / "resource_documents.json"

    for path in (q_docs_path, r_docs_path):
        if not path.exists():
            logger.error("Required document file not found: %s", path)
            return 1

    question_docs = json.loads(q_docs_path.read_text(encoding="utf-8"))
    resource_docs = json.loads(r_docs_path.read_text(encoding="utf-8"))

    token_counter = TokenCounter(target_chunk_tokens=512, soft_max_chunk_tokens=1024)
    chunker = DocumentChunker(
        target_chunk_tokens=512,
        soft_max_chunk_tokens=1024,
        atomic_chunk_overlap=0,
        fallback_overlap_tokens=64,
        token_counter=token_counter,
    )

    q_chunks, q_meta = chunker.chunk_documents(question_docs)
    r_chunks, r_meta = chunker.chunk_documents(resource_docs)

    all_docs = question_docs + resource_docs
    all_chunks = q_chunks + r_chunks
    validation = chunker.validate_chunks(all_chunks, all_docs)

    content_stats = token_counter.batch_stats([c["content"] for c in all_chunks])
    embedding_stats = token_counter.batch_stats([c["embedding_text"] for c in all_chunks])

    oversized_ids = q_meta["oversized_unsplit_documents"] + r_meta["oversized_unsplit_documents"]
    if oversized_ids:
        validation["warnings"].append(
            f"{len(oversized_ids)} oversized document(s) could not be split below soft_max_chunk_tokens: {oversized_ids}"
        )
        validation["warning_count"] = len(validation["warnings"])

    report = {
        "is_valid": validation["is_valid"],
        "validation_status": "passed" if validation["is_valid"] else "failed",
        "total_input_documents": len(all_docs),
        "question_documents_count": len(question_docs),
        "resource_documents_count": len(resource_docs),
        "total_generated_chunks": len(all_chunks),
        "question_chunks_count": len(q_chunks),
        "resource_chunks_count": len(r_chunks),
        "atomic_chunk_count": sum(1 for c in all_chunks if c["chunking_strategy"] == "atomic_record"),
        "split_document_count": q_meta["split_documents"] + r_meta["split_documents"],
        "oversized_document_count": len(oversized_ids),
        "oversized_document_ids": oversized_ids,
        "provisional_config": {
            "target_chunk_tokens": chunker.target_chunk_tokens,
            "soft_max_chunk_tokens": chunker.soft_max_chunk_tokens,
            "atomic_chunk_overlap": chunker.atomic_chunk_overlap,
            "fallback_overlap_tokens": chunker.fallback_overlap_tokens,
            "note": "Provisional heuristic limits; not exact embedding model limits.",
        },
        "token_stats_content": {
            "min_tokens": content_stats["min_tokens"],
            "max_tokens": content_stats["max_tokens"],
            "avg_tokens": content_stats["avg_tokens"],
            "total_tokens": content_stats["total_tokens"],
            "token_count_method": content_stats["token_count_method"],
            "is_exact_api_count": content_stats["is_exact_api_count"],
        },
        "token_stats_embedding_text": {
            "min_tokens": embedding_stats["min_tokens"],
            "max_tokens": embedding_stats["max_tokens"],
            "avg_tokens": embedding_stats["avg_tokens"],
            "total_tokens": embedding_stats["total_tokens"],
        },
        "duplicate_chunk_count": validation["duplicate_chunk_count"],
        "visibility_distribution": validation["visibility_distribution"],
        "error_count": validation["error_count"],
        "warning_count": validation["warning_count"],
        "errors": validation["errors"],
        "warnings": validation["warnings"],
    }

    chunks_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (chunks_dir / "question_chunks.json").write_text(
        json.dumps(q_chunks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (chunks_dir / "resource_chunks.json").write_text(
        json.dumps(r_chunks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (reports_dir / "chunking_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    logger.info(
        "Chunking complete: %d docs -> %d chunks (atomic=%d, split_docs=%d, oversized=%d) | valid=%s",
        report["total_input_documents"],
        report["total_generated_chunks"],
        report["atomic_chunk_count"],
        report["split_document_count"],
        report["oversized_document_count"],
        report["is_valid"],
    )
    return 0 if report["is_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
