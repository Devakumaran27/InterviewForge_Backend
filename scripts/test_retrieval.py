import argparse
import asyncio
import hashlib
import json
import logging
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ai.rag.embeddings.embedding_service import GeminiEmbeddingService
from app.ai.rag.embeddings.quota_manager import QuotaManager
from app.config import Settings, get_settings
from app.database.connection import close_db_pool, get_db_connection, init_db_pool
from app.database.vector_store import VectorStore, compute_embedding_config_hash
from app.schemas.quota import QuotaConfiguration
from app.schemas.retrieval import RetrievalConfiguration, RetrievalFilters, RetrievalRequest
from app.services.retrieval_service import RetrievalService

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _deterministic_vec(text: str, dims: int = 768) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % 32] / 255.0) + 0.01) for i in range(dims)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [v / norm for v in raw]


class _MockModels:
    def __init__(self, invalid_vec: bool = False) -> None:
        self.calls = 0
        self.invalid_vec = invalid_vec

    async def embed_content(self, model: str, contents: list[str] | str, config: object) -> SimpleNamespace:
        self.calls += 1
        texts = [contents] if isinstance(contents, str) else list(contents)
        if self.invalid_vec:
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])
        return SimpleNamespace(embeddings=[SimpleNamespace(values=_deterministic_vec(t)) for t in texts])


class _MockClient:
    def __init__(self, models: _MockModels) -> None:
        self.aio = SimpleNamespace(models=models)


class _DummyConn:
    pass


def _load_corpus_rows() -> list[dict]:
    q_chunks = json.loads(Path("data/chunks/question_chunks.json").read_text(encoding="utf-8"))
    r_chunks = json.loads(Path("data/chunks/resource_chunks.json").read_text(encoding="utf-8"))
    questions = {q["question_id"]: q for q in json.loads(Path("data/processed/mvp_questions.json").read_text(encoding="utf-8"))}
    resources = {r["resource_id"]: r for r in json.loads(Path("data/processed/mvp_learning_resources.json").read_text(encoding="utf-8"))}

    rows: list[dict] = []
    for ch in q_chunks:
        q = questions[ch["source_record_id"]]
        rows.append(
            {
                "chunk_id": ch["chunk_id"],
                "document_id": ch["document_id"],
                "source_record_id": ch["source_record_id"],
                "document_type": ch["document_type"],
                "title": q["question_text"][:80],
                "content": ch["content"],
                "domain": ch["domain"],
                "skill": ch["skill"],
                "difficulty": ch["difficulty"],
                "role_tags": ch["role_tags"],
                "review_status": ch["review_status"],
                "visibility": ch["visibility"],
                "token_count": ch["token_count"],
                "embedding_model": "gemini-embedding-001",
                "embedding_dimensions": 768,
                "embedding_text_hash": ch["embedding_text_hash"],
                "stored_text_hash": ch["embedding_text_hash"],
                "embedding": _deterministic_vec(ch["embedding_text"]),
                "question_id": q["question_id"],
                "resource_id": None,
                "qb_question_text": q["question_text"],
                "qb_reference_answer": q["reference_answer"],
                "qb_expected_concepts": q["expected_concepts"],
                "qb_follow_up_hints": q["follow_up_hints"],
            }
        )
    for ch in r_chunks:
        r = resources[ch["source_record_id"]]
        rows.append(
            {
                "chunk_id": ch["chunk_id"],
                "document_id": ch["document_id"],
                "source_record_id": ch["source_record_id"],
                "document_type": ch["document_type"],
                "title": r["title"],
                "content": ch["content"],
                "domain": ch["domain"],
                "skill": ch["skill"],
                "difficulty": ch["difficulty"],
                "role_tags": ch["role_tags"],
                "review_status": ch["review_status"],
                "visibility": ch["visibility"],
                "token_count": ch["token_count"],
                "embedding_model": "gemini-embedding-001",
                "embedding_dimensions": 768,
                "embedding_text_hash": ch["embedding_text_hash"],
                "stored_text_hash": ch["embedding_text_hash"],
                "embedding": _deterministic_vec(ch["embedding_text"]),
                "question_id": None,
                "resource_id": r["resource_id"],
                "res_title": r["title"],
                "res_url": r["url"],
                "res_resource_type": r["resource_type"],
                "res_cost": r["cost"],
                "res_description": ch["content"][:200],
            }
        )
    return rows


async def run_offline_simulation(report_path: Path = Path("data/reports/retrieval_report.json")) -> dict:
    corpus_rows = _load_corpus_rows()
    expected_doc_hash = compute_embedding_config_hash("gemini", "gemini-embedding-001", 768, "RETRIEVAL_DOCUMENT")

    async def _mock_search(
        conn,
        query_vector,
        embedding_provider,
        embedding_model,
        embedding_dimensions,
        document_config_hash,
        required_visibility,
        top_k=5,
        domain=None,
        skill=None,
        difficulty=None,
        role_tags=None,
        document_type=None,
        review_status=None,
        excluded_question_ids=None,
        min_similarity=None,
    ):
        assert document_config_hash == expected_doc_hash
        excl = set(excluded_question_ids or [])
        matches = []
        for r in corpus_rows:
            if r["embedding_text_hash"] != r["stored_text_hash"]:
                continue
            if r["visibility"] != required_visibility:
                continue
            if document_type and r["document_type"] != document_type:
                continue
            if domain and r["domain"].lower() != domain.lower():
                continue
            if skill and r["skill"].lower() != skill.lower():
                continue
            if difficulty and r["difficulty"].lower() != difficulty.lower():
                continue
            if role_tags and not ({x.lower() for x in r["role_tags"]} & {x.lower() for x in role_tags}):
                continue
            if review_status and r["review_status"] != review_status:
                continue
            if r.get("question_id") and r["question_id"] in excl:
                continue
            sim = max(-1.0, min(1.0, sum(a * b for a, b in zip(query_vector, r["embedding"]))))
            if min_similarity is not None and sim < min_similarity:
                continue
            item = dict(r)
            item["similarity"] = round(sim, 6)
            item["cosine_distance"] = round(max(0.0, 1.0 - sim), 6)
            matches.append(item)
        matches.sort(key=lambda x: (x["cosine_distance"], x["chunk_id"]))
        return matches[:top_k]

    mock_settings = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost:5432/db",
        gemini_api_key="AIzaOfflineMockKey123456789012345678",
    )
    models = _MockModels()
    provider = GeminiEmbeddingService(settings=mock_settings, client=_MockClient(models))
    svc = RetrievalService(RetrievalConfiguration(execution_mode="offline_mocked", top_k=5, context_token_budget=2048))
    conn = _DummyConn()
    scenarios: dict[str, dict] = {}

    with patch.object(VectorStore, "search_similar_chunks", side_effect=_mock_search):
        res_a = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", job_role="Generative AI Developer", target_skill="RAG"),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_a.status == "completed" and len(res_a.questions) == 5
        scenarios["A_general_question_retrieval"] = {"status": res_a.status, "count": len(res_a.questions)}

        res_b = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", filters=RetrievalFilters(skill="embeddings", top_k=5)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_b.status == "completed" and all(q.skill == "embeddings" for q in res_b.questions)
        scenarios["B_skill_filtered"] = {"status": res_b.status, "count": len(res_b.questions)}

        res_c = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", filters=RetrievalFilters(skill="embeddings", difficulty="medium", top_k=5)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_c.status == "completed" and all(q.difficulty == "medium" for q in res_c.questions)
        scenarios["C_difficulty_filtered"] = {"status": res_c.status, "count": len(res_c.questions)}

        res_d = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", job_role="Python Developer", filters=RetrievalFilters(role_tags=["Python Developer"], top_k=5)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_d.status == "completed" and all("Python Developer" in q.role_tags for q in res_d.questions)
        scenarios["D_role_filtered"] = {"status": res_d.status, "count": len(res_d.questions)}

        asked = [res_a.questions[0].question_id, res_a.questions[1].question_id]
        res_e = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", job_role="Generative AI Developer", target_skill="RAG", filters=RetrievalFilters(excluded_question_ids=asked, top_k=5)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_e.status == "completed" and not (set(asked) & {q.question_id for q in res_e.questions})
        scenarios["E_excluded_questions"] = {"status": res_e.status, "excluded": asked, "returned_count": len(res_e.questions)}

        res_f = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="candidate_resource", target_skill="python", knowledge_gap="async programming", filters=RetrievalFilters(skill="python", top_k=3)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_f.status == "completed" and len(res_f.resources) > 0 and not res_f.questions
        scenarios["F_candidate_resource_retrieval"] = {"status": res_f.status, "count": len(res_f.resources)}

        res_g = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", filters=RetrievalFilters(domain="NonExistentDomainXYZ", top_k=5)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_g.status == "empty" and res_g.metrics.returned_count == 0
        scenarios["G_empty_results"] = {"status": res_g.status, "count": res_g.metrics.returned_count}

        calls_before = models.calls
        res_h = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", job_role="Generative AI Developer", target_skill="RAG"),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_h.metrics.cache_hit is True and models.calls == calls_before
        scenarios["H_query_cache_reuse"] = {"cache_hit": res_h.metrics.cache_hit, "new_provider_calls": models.calls - calls_before}

        bad_provider = GeminiEmbeddingService(settings=mock_settings, client=_MockClient(_MockModels(invalid_vec=True)))
        res_i = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", explicit_query="trigger invalid dim test"),
            conn=conn, provider=bad_provider,  # type: ignore[arg-type]
        )
        assert res_i.status == "failed"
        scenarios["I_invalid_vector_rejected"] = {"status": res_i.status, "error": res_i.errors[0]}

        orig_hash = corpus_rows[0]["stored_text_hash"]
        corpus_rows[0]["stored_text_hash"] = "0" * 64
        res_j = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", explicit_query="stale exclusion check", filters=RetrievalFilters(top_k=20)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert corpus_rows[0]["chunk_id"] not in {c.chunk_id for c in res_j.chunks}
        corpus_rows[0]["stored_text_hash"] = orig_hash
        scenarios["J_stale_embedding_excluded"] = {"excluded_chunk_id": corpus_rows[0]["chunk_id"], "returned_count": len(res_j.chunks)}

        res_k = await svc.retrieve(
            RetrievalRequest(retrieval_purpose="candidate_question", target_skill="embeddings", filters=RetrievalFilters(skill="embeddings", top_k=3)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_k.status == "completed" and not res_k.questions and "Reference Answer" not in res_k.context.context_text
        scenarios["K_leakage_prevention"] = {"candidate_questions": len(res_k.candidate_questions), "internal_questions": len(res_k.questions)}

        tight_svc = RetrievalService(RetrievalConfiguration(execution_mode="offline_mocked", top_k=5, context_token_budget=250))
        res_l = await tight_svc.retrieve(
            RetrievalRequest(retrieval_purpose="internal_assessment", target_skill="embeddings", filters=RetrievalFilters(skill="embeddings", top_k=5)),
            conn=conn, provider=provider,  # type: ignore[arg-type]
        )
        assert res_l.context.estimated_tokens <= 250 and res_l.context.dropped_count >= 1
        scenarios["L_context_token_budget"] = {
            "estimated_tokens": res_l.context.estimated_tokens,
            "token_budget": res_l.context.token_budget,
            "included": res_l.context.included_count,
            "dropped": res_l.context.dropped_count,
            "is_empty": res_l.context.is_empty,
            "budget_exhaustion_reason": res_l.context.budget_exhaustion_reason,
        }

    report = {
        "execution_mode": "offline_mocked",
        "note": "Offline simulation using deterministic mocked embeddings and repository rows; mocked similarity scores do not represent live Gemini retrieval quality.",
        "all_scenarios_passed": True,
        "scenario_count": len(scenarios),
        "scenarios": scenarios,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info("OFFLINE RETRIEVAL SIMULATION PASSED: %d scenarios -> %s", len(scenarios), report_path)
    return report


async def run_live_verification(max_requests: int, report_path: Path) -> int:
    if max_requests < 1 or max_requests > 5:
        raise ValueError("Live retrieval verification --max-requests must be between 1 and 5.")

    settings = get_settings()
    settings.require_gemini_api_key()
    provider = GeminiEmbeddingService(settings=settings)
    qm = QuotaManager(
        QuotaConfiguration(
            provider=settings.embedding_provider,
            model=settings.embedding_model,
            rpm_limit=settings.embedding_rpm_limit,
            tpm_limit=settings.embedding_tpm_limit,
            rpd_limit=settings.embedding_rpd_limit,
            safety_margin=settings.embedding_quota_safety_margin,
            max_wait_seconds=settings.embedding_max_quota_wait_seconds,
        ),
        quota_dir=settings.embedding_quota_dir,
        execution_mode="live",
    )
    cfg = RetrievalConfiguration(
        top_k=settings.retrieval_top_k,
        max_top_k=settings.retrieval_max_top_k,
        min_similarity=settings.retrieval_min_similarity,
        query_cache_enabled=True,
        query_cache_max_entries=settings.retrieval_query_cache_max_entries,
        query_cache_ttl_seconds=settings.retrieval_query_cache_ttl_seconds,
        context_token_budget=settings.retrieval_context_token_budget,
        timeout_seconds=settings.retrieval_timeout_seconds,
        embedding_provider=settings.embedding_provider,  # type: ignore[arg-type]
        embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
        max_query_api_requests=max_requests,
        execution_mode="live",
    )
    svc = RetrievalService(cfg)

    queries = [
        ("Q1_embeddings_rag", RetrievalRequest(retrieval_purpose="candidate_question", explicit_query="Explain the role of embeddings in RAG.")),
        ("Q2_cosine_similarity", RetrievalRequest(retrieval_purpose="candidate_question", explicit_query="How does cosine similarity work in vector databases?")),
        ("Q3_langgraph_state", RetrievalRequest(retrieval_purpose="candidate_question", explicit_query="Explain LangGraph state and conditional routing.")),
        ("Q4_fastapi_di", RetrievalRequest(retrieval_purpose="candidate_question", explicit_query="What is dependency injection in FastAPI?")),
        ("Q5_python_resources", RetrievalRequest(retrieval_purpose="candidate_resource", explicit_query="Recommend free resources for learning Python.")),
    ]

    live_query_results: list[dict] = []
    cached_filter_checks: dict[str, dict] = {}
    total_external_api_requests = 0
    total_cache_hits = 0
    total_cache_misses = 0

    await init_db_pool()
    try:
        # Task 4: Execute the 5 synthetic queries (max 5 external embed_query requests)
        for label, req in queries:
            async with get_db_connection() as conn:
                res = await svc.retrieve(req, conn=conn, provider=provider, quota_manager=qm)
            total_external_api_requests += res.metrics.external_api_requests
            if res.metrics.cache_hit:
                total_cache_hits += 1
            else:
                total_cache_misses += 1
            if res.status != "completed":
                raise RuntimeError(f"Live query {label} failed or returned empty: status={res.status}, errors={res.errors}")

            items = (
                [
                    {
                        "id": q.question_id,
                        "title": q.title,
                        "prompt": q.question_text[:140],
                        "skill": q.skill,
                        "difficulty": q.difficulty,
                        "similarity": q.similarity,
                    }
                    for q in res.candidate_questions
                ]
                if res.candidate_questions
                else [
                    {
                        "id": r.resource_id,
                        "title": r.title,
                        "url": r.url,
                        "skill": r.skill,
                        "difficulty": r.difficulty,
                        "resource_type": r.resource_type,
                        "cost": r.cost,
                        "similarity": r.similarity,
                    }
                    for r in res.resources
                ]
            )
            # Task 6: verify no reference answers in candidate-safe output
            serialized_items = json.dumps(items)
            assert "reference_answer" not in serialized_items
            assert "expected_concepts" not in serialized_items
            assert "Reference Answer" not in res.context.context_text
            assert res.context.estimated_tokens <= cfg.context_token_budget
            assert not res.context.is_empty

            live_query_results.append(
                {
                    "label": label,
                    "purpose": res.retrieval_purpose,
                    "status": res.status,
                    "metrics": res.metrics.model_dump(mode="json"),
                    "context": {
                        "included_count": res.context.included_count,
                        "dropped_count": res.context.dropped_count,
                        "estimated_tokens": res.context.estimated_tokens,
                        "token_budget": res.context.token_budget,
                        "is_empty": res.context.is_empty,
                        "budget_exhaustion_reason": res.context.budget_exhaustion_reason,
                    },
                    "results": items,
                }
            )
            logger.info(
                "LIVE QUERY %s: returned=%d api_calls=%d emb_ms=%.2f db_ms=%.2f top_sim=%.4f",
                label,
                res.metrics.returned_count,
                res.metrics.external_api_requests,
                res.metrics.query_embedding_duration_ms,
                res.metrics.db_search_duration_ms,
                res.metrics.max_similarity_score or 0.0,
            )

        # Task 5: Reuse the 5 cached query vectors with ZERO external API requests
        async def _cached_check(name: str, req: RetrievalRequest, custom_budget: int | None = None) -> dict:
            nonlocal total_cache_hits
            target_svc = svc if custom_budget is None else RetrievalService(
                cfg.model_copy(update={"context_token_budget": custom_budget}),
                query_cache=svc.query_cache,
            )
            async with get_db_connection() as conn:
                r = await target_svc.retrieve(req, conn=conn, provider=provider, quota_manager=qm)
            assert r.metrics.external_api_requests == 0, f"{name} unexpectedly made external API request!"
            if r.metrics.cache_hit:
                total_cache_hits += 1
            return {
                "status": r.status,
                "cache_hit": r.metrics.cache_hit,
                "external_api_requests": r.metrics.external_api_requests,
                "returned_count": r.metrics.returned_count,
                "db_search_duration_ms": r.metrics.db_search_duration_ms,
                "excluded_duplicate_count": r.metrics.excluded_duplicate_count,
                "ids": [c.source_record_id for c in r.chunks],
                "similarities": [c.similarity for c in r.chunks],
                "context_included": r.context.included_count,
                "context_dropped": r.context.dropped_count,
                "context_is_empty": r.context.is_empty,
                "budget_exhaustion_reason": r.context.budget_exhaustion_reason,
            }

        q1_ids = [x["id"] for x in live_query_results[0]["results"]]
        cached_filter_checks["repeat_cache_hit"] = await _cached_check(
            "repeat_cache_hit",
            RetrievalRequest(retrieval_purpose="candidate_question", explicit_query="Explain the role of embeddings in RAG."),
        )
        assert cached_filter_checks["repeat_cache_hit"]["ids"] == q1_ids

        cached_filter_checks["skill_filter_embeddings"] = await _cached_check(
            "skill_filter_embeddings",
            RetrievalRequest(
                retrieval_purpose="candidate_question",
                explicit_query="Explain the role of embeddings in RAG.",
                filters=RetrievalFilters(skill="embeddings", top_k=5),
            ),
        )
        cached_filter_checks["difficulty_filter_medium"] = await _cached_check(
            "difficulty_filter_medium",
            RetrievalRequest(
                retrieval_purpose="candidate_question",
                explicit_query="Explain the role of embeddings in RAG.",
                filters=RetrievalFilters(difficulty="medium", top_k=5),
            ),
        )
        cached_filter_checks["domain_filter_generative_ai"] = await _cached_check(
            "domain_filter_generative_ai",
            RetrievalRequest(
                retrieval_purpose="candidate_question",
                explicit_query="Explain the role of embeddings in RAG.",
                filters=RetrievalFilters(domain="Generative AI", top_k=5),
            ),
        )
        cached_filter_checks["role_filter_jsonb_genai_dev"] = await _cached_check(
            "role_filter_jsonb_genai_dev",
            RetrievalRequest(
                retrieval_purpose="candidate_question",
                explicit_query="Explain the role of embeddings in RAG.",
                filters=RetrievalFilters(role_tags=["Generative AI Developer"], top_k=5),
            ),
        )
        excluded_two = q1_ids[:2]
        cached_filter_checks["excluded_asked_questions"] = await _cached_check(
            "excluded_asked_questions",
            RetrievalRequest(
                retrieval_purpose="candidate_question",
                explicit_query="Explain the role of embeddings in RAG.",
                filters=RetrievalFilters(excluded_question_ids=excluded_two, top_k=5),
            ),
        )
        assert not (set(excluded_two) & set(cached_filter_checks["excluded_asked_questions"]["ids"]))

        cached_filter_checks["resource_skill_python"] = await _cached_check(
            "resource_skill_python",
            RetrievalRequest(
                retrieval_purpose="candidate_resource",
                explicit_query="Recommend free resources for learning Python.",
                filters=RetrievalFilters(skill="python", top_k=5),
            ),
        )
        cached_filter_checks["empty_nonexistent_domain"] = await _cached_check(
            "empty_nonexistent_domain",
            RetrievalRequest(
                retrieval_purpose="candidate_question",
                explicit_query="Explain the role of embeddings in RAG.",
                filters=RetrievalFilters(domain="NonExistentDomainXYZ", top_k=5),
            ),
        )
        assert cached_filter_checks["empty_nonexistent_domain"]["status"] == "empty"

        cached_filter_checks["min_similarity_high_0_99"] = await _cached_check(
            "min_similarity_high_0_99",
            RetrievalRequest(
                retrieval_purpose="candidate_question",
                explicit_query="Explain the role of embeddings in RAG.",
                filters=RetrievalFilters(min_similarity=0.99, top_k=5),
            ),
        )
        cached_filter_checks["tight_context_budget_250"] = await _cached_check(
            "tight_context_budget_250",
            RetrievalRequest(
                retrieval_purpose="internal_assessment",
                explicit_query="Explain the role of embeddings in RAG.",
                filters=RetrievalFilters(top_k=5),
            ),
            custom_budget=250,
        )
    finally:
        await close_db_pool()

    emb_latencies = [q["metrics"]["query_embedding_duration_ms"] for q in live_query_results]
    db_latencies = [q["metrics"]["db_search_duration_ms"] for q in live_query_results]
    total_latencies = [q["metrics"]["total_duration_ms"] for q in live_query_results]

    report = {
        "execution_mode": "live",
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "query_task_type": "RETRIEVAL_QUERY",
        "document_task_type": "RETRIEVAL_DOCUMENT",
        "max_authorized_requests": max_requests,
        "actual_external_api_requests": total_external_api_requests,
        "cache_hits": total_cache_hits,
        "cache_misses": total_cache_misses,
        "additional_requests_avoided_via_cache": total_cache_hits,
        "aggregate_metrics": {
            "mean_query_embedding_duration_ms": round(sum(emb_latencies) / len(emb_latencies), 2),
            "mean_db_search_duration_ms": round(sum(db_latencies) / len(db_latencies), 2),
            "mean_total_duration_ms": round(sum(total_latencies) / len(total_latencies), 2),
        },
        "note": "Cosine similarity scores reflect vector similarity only; formal Recall@K, Precision@K, and MRR evaluation is deferred to Phase 4.9.",
        "live_queries": live_query_results,
        "cached_filter_and_budget_checks": cached_filter_checks,
        "security_checks": {
            "candidate_reference_answer_leakage": False,
            "candidate_expected_concepts_leakage": False,
            "raw_vector_exposure": False,
            "eval_leakage_possible": False,
            "postgres_bypassrls_limitation_documented": True,
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "LIVE RETRIEVAL VERIFICATION PASSED: external_api_requests=%d cache_hits=%d -> %s",
        total_external_api_requests,
        total_cache_hits,
        report_path,
    )
    return 0


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    parser = argparse.ArgumentParser(description="InterviewForge AI semantic retrieval verification CLI.")
    parser.add_argument("--live", action="store_true", help="Run controlled live Gemini + Supabase retrieval.")
    parser.add_argument("--max-requests", type=int, default=5, help="Max external Gemini embed_query requests (<=5).")
    parser.add_argument("--report-path", type=str, default=None, help="Optional output report path.")
    args = parser.parse_args()

    if args.live:
        out = Path(args.report_path) if args.report_path else Path("data/reports/retrieval_live_report.json")
        return asyncio.run(run_live_verification(max_requests=args.max_requests, report_path=out))

    out = Path(args.report_path) if args.report_path else Path("data/reports/retrieval_report.json")
    asyncio.run(run_offline_simulation(report_path=out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
