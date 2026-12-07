import re
from typing import Any


CORE_INTERVIEW_DOMAINS = {
    "python",
    "generative_ai",
    "rag_vector_db",
    "langchain_langgraph_mcp",
    "java_oop",
    "dsa",
    "sql_postgresql",
    "rest_apis_fastapi",
    "spring_boot",
    "git_docker_deployment",
    "system_design",
}


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def run_quality_audit(questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit normalized questions for scope, completeness, context, code quality, and near-duplicates."""
    out_of_scope: list[dict[str, str]] = []
    incomplete_answers: list[dict[str, str]] = []
    missing_context: list[dict[str, str]] = []
    dialect_or_link_caveats: list[dict[str, str]] = []
    unusable_code: list[dict[str, str]] = []
    missing_attribution: list[dict[str, str]] = []
    near_duplicates: list[dict[str, Any]] = []

    token_cache: list[tuple[str, str, set[str]]] = []

    for q in questions:
        qid = q["question_id"]
        q_text = q["question_text"]
        ans = q["reference_answer"]
        domain = q["domain"]
        src = q.get("source", {})

        if domain not in CORE_INTERVIEW_DOMAINS:
            out_of_scope.append({"question_id": qid, "domain": domain, "skill": q["skill"]})

        if len(ans.strip()) < 40:
            incomplete_answers.append({"question_id": qid, "answer_len": str(len(ans.strip())), "preview": ans[:80]})

        q_lower = q_text.lower()
        if any(phrase in q_lower for phrase in ("this function", "following code", "above code", "below code")) and "```" not in q_text and "```" not in ans:
            missing_context.append({"question_id": qid, "question_text": q_text[:100]})

        if "dateadd(" in ans.lower() or "getdate()" in ans.lower():
            dialect_or_link_caveats.append({"question_id": qid, "note": "Uses T-SQL DATEADD/GETDATE syntax rather than PostgreSQL INTERVAL/NOW()"})
        elif "![" in ans and "github.com/" in ans:
            dialect_or_link_caveats.append({"question_id": qid, "note": "Contains external Markdown image link"})

        if ans.count("```") % 2 != 0 or q_text.count("```") % 2 != 0 or "<img " in ans.lower():
            unusable_code.append({"question_id": qid, "note": "Unbalanced code fence or raw HTML img tag"})

        if not src.get("license") or not src.get("attribution"):
            missing_attribution.append({"question_id": qid})

        token_cache.append((qid, q_text, _token_set(q_text)))

    # Pairwise Jaccard check for near-duplicates (>= 0.82 similarity, >= 5 tokens)
    for i in range(len(token_cache)):
        id_a, txt_a, set_a = token_cache[i]
        if len(set_a) < 5:
            continue
        for j in range(i + 1, len(token_cache)):
            id_b, txt_b, set_b = token_cache[j]
            if len(set_b) < 5:
                continue
            union = len(set_a | set_b)
            if union == 0:
                continue
            jaccard = len(set_a & set_b) / union
            if jaccard >= 0.82:
                near_duplicates.append(
                    {
                        "question_id_a": id_a,
                        "question_id_b": id_b,
                        "jaccard": round(jaccard, 3),
                        "text_a": txt_a[:90],
                        "text_b": txt_b[:90],
                    }
                )

    return {
        "structural_validation_note": "Structural schema validity does not imply technical correctness; community-sourced and authored records require human review.",
        "total_audited": len(questions),
        "summary": {
            "out_of_scope_web_frontend": len(out_of_scope),
            "incomplete_short_answers": len(incomplete_answers),
            "missing_code_context": len(missing_context),
            "dialect_or_external_image_caveats": len(dialect_or_link_caveats),
            "unusable_code_or_html": len(unusable_code),
            "missing_attribution": len(missing_attribution),
            "near_duplicates": len(near_duplicates),
        },
        "samples": {
            "out_of_scope": out_of_scope[:10],
            "incomplete_answers": incomplete_answers[:10],
            "missing_context": missing_context[:10],
            "dialect_or_link_caveats": dialect_or_link_caveats[:10],
            "unusable_code": unusable_code[:10],
            "near_duplicates": near_duplicates[:10],
        },
    }
