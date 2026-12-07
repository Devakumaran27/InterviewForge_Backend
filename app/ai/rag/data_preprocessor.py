import hashlib
import json
import logging
import re
import unicodedata
from typing import Any

from app.schemas.question import DifficultyLevel
from app.schemas.taxonomy import normalize_identifier

logger = logging.getLogger(__name__)

CODEPREP_DOMAIN_MAP: dict[str, tuple[str, list[str]]] = {
    "python": ("python", ["Python Developer", "Generative AI Developer", "Software Engineer"]),
    "ai-engineering": ("generative_ai", ["Generative AI Developer", "Software Engineer"]),
    "databases-sql": ("sql_postgresql", ["Python Developer", "Full Stack Developer", "Software Engineer"]),
    "http-apis": ("rest_apis_fastapi", ["Python Developer", "Full Stack Developer", "Software Engineer"]),
    "system-design": ("system_design", ["Software Engineer", "Full Stack Developer"]),
    "javascript": ("web_frontend", ["Full Stack Developer", "Software Engineer"]),
    "typescript": ("web_frontend", ["Full Stack Developer", "Software Engineer"]),
    "react": ("web_frontend", ["Full Stack Developer"]),
    "css": ("web_frontend", ["Full Stack Developer"]),
    "web-platform": ("web_frontend", ["Full Stack Developer"]),
    "nodejs": ("web_frontend", ["Full Stack Developer", "Software Engineer"]),
}

THIRTY_SEC_TAG_DOMAIN_MAP: dict[str, str] = {
    "node": "web_frontend",
    "javascript": "web_frontend",
    "react": "web_frontend",
    "html": "web_frontend",
    "css": "web_frontend",
    "accessibility": "web_frontend",
    "security": "system_design",
}


class DataPreprocessor:
    """Deterministic normalizer and deduplicator for interview datasets."""

    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """Normalize Unicode, strip zero-width/variation chars, and normalize whitespace."""
        nfkc = unicodedata.normalize("NFKC", text)
        nfkc = re.sub(r"[\u200b-\u200f\ufe0f]", "", nfkc)
        lines = [re.sub(r"[ \t]+", " ", line.strip()) for line in nfkc.strip().splitlines()]
        collapsed = "\n".join(lines)
        return re.sub(r"\n{3,}", "\n\n", collapsed).strip()

    @staticmethod
    def extract_concepts_from_answer(answer_text: str, max_concepts: int = 4) -> list[str]:
        """Deterministically derive grounded concepts directly from the reference answer."""
        concepts: list[str] = []
        seen: set[str] = set()

        def add_concept(raw: str) -> None:
            cleaned = re.sub(r"[`*:#]+", "", raw).strip(" .,-;")
            if 3 <= len(cleaned) <= 70:
                key = cleaned.lower()
                if key not in seen:
                    seen.add(key)
                    concepts.append(cleaned)

        # 1. Extract bold/italic subheadings or bullet lead-ins
        for match in re.findall(r"\*\*([^*\n:]{3,60}):?\*\*", answer_text):
            add_concept(match)
            if len(concepts) >= max_concepts:
                return concepts

        for match in re.findall(r"^\s*[-*]\s+\*([^*\n:]{3,55})\*", answer_text, flags=re.M):
            add_concept(match)
            if len(concepts) >= max_concepts:
                return concepts

        # 2. Fallback: extract concise clauses from the first sentences of the reference answer
        if len(concepts) < 2:
            clean_body = re.sub(r"```[\s\S]*?```", " ", answer_text)
            for sent in re.split(r"[.!?\n]+", clean_body):
                clause = sent.strip()
                if len(clause) >= 12 and not clause.lower().startswith("http"):
                    words = clause.split()
                    snippet = " ".join(words[:7]) if len(words) > 7 else clause
                    add_concept(snippet)
                if len(concepts) >= min(3, max_concepts):
                    break

        return concepts[:max_concepts]

    @classmethod
    def compute_content_hash(cls, question_text: str) -> str:
        """Compute SHA-256 hash of case-folded, Unicode- and whitespace-normalized text."""
        nfkc = unicodedata.normalize("NFKC", question_text)
        canonical = re.sub(r"\s+", " ", nfkc.strip().lower())
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def generate_stable_id(prefix: str, content_hash: str) -> str:
        """Generate deterministic identifier from source prefix and content hash."""
        return f"q_{prefix}_{content_hash[:12]}"

    @staticmethod
    def map_codeprep_difficulty(level: Any) -> DifficultyLevel | None:
        """Map CodePrep 1-5 difficulty into easy, medium, hard."""
        try:
            num = int(level)
        except (TypeError, ValueError):
            return None
        if num in (1, 2):
            return "easy"
        if num == 3:
            return "medium"
        if num in (4, 5):
            return "hard"
        return None

    @staticmethod
    def map_30s_expertise(expertise: Any) -> DifficultyLevel | None:
        """Map 30 Seconds of Interviews expertise (0, 1, 2) into easy, medium, hard."""
        try:
            num = int(expertise)
        except (TypeError, ValueError):
            return None
        return {0: "easy", 1: "medium", 2: "hard"}.get(num)

    @staticmethod
    def map_ds_marker(marker: str | None) -> DifficultyLevel:
        """Map Data Science Interviews emoji markers into easy, medium, hard."""
        return {"👶": "easy", "⭐": "medium", "🚀": "hard"}.get(marker or "", "medium")

    @classmethod
    def flatten_codeprep_answer(cls, record: dict[str, Any]) -> str:
        """Flatten polymorphic CodePrep answer structures without losing content."""
        answer = record.get("answer")
        explanation = cls.normalize_whitespace(str(record.get("explanation") or ""))
        parts: list[str] = []

        if isinstance(answer, str):
            parts.append(cls.normalize_whitespace(answer))
        elif isinstance(answer, dict):
            if "answer" in answer and isinstance(answer["answer"], (str, bool)):
                parts.append(f"Answer: {answer['answer']}")
            if "text" in answer and answer["text"]:
                parts.append(cls.normalize_whitespace(str(answer["text"])))
            if "output" in answer and answer["output"] is not None:
                parts.append(f"Expected Output: {answer['output']}")
            if "selectedOption" in answer and answer["selectedOption"] is not None:
                parts.append(f"Correct Option: {answer['selectedOption']}")
            if "selectedOptions" in answer and answer["selectedOptions"]:
                parts.append(f"Correct Options: {', '.join(map(str, answer['selectedOptions']))}")
            if "bugLine" in answer and answer["bugLine"] is not None:
                parts.append(f"Buggy Line: {answer['bugLine']}")
            if "fix" in answer and answer["fix"]:
                parts.append(f"Fix: {answer['fix']}")
            if "code" in answer and answer["code"]:
                parts.append(f"Code:\n{str(answer['code']).strip()}")
            if not parts:
                parts.append(json.dumps(answer, ensure_ascii=False))
        elif answer is not None:
            parts.append(str(answer))

        if explanation:
            parts.append(f"Explanation: {explanation}")

        return "\n\n".join(p for p in parts if p).strip()

    @classmethod
    def _normalize_codeprep(
        cls, raw_records: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        normalized: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []

        for idx, rec in enumerate(raw_records):
            prompt = cls.normalize_whitespace(str(rec.get("prompt") or ""))
            ref_answer = cls.flatten_codeprep_answer(rec)
            tech = str(rec.get("technology") or "").strip().lower()
            difficulty = cls.map_codeprep_difficulty(rec.get("difficulty"))

            if len(prompt) < 5 or not ref_answer:
                quarantined.append({"source": "codeprep", "index": idx, "reason": "Missing prompt or answer"})
                continue
            if tech not in CODEPREP_DOMAIN_MAP or difficulty is None:
                quarantined.append({"source": "codeprep", "index": idx, "reason": f"Unsupported tech/difficulty: {tech}/{rec.get('difficulty')}"})
                continue

            domain, roles = CODEPREP_DOMAIN_MAP[tech]
            content_hash = cls.compute_content_hash(prompt)
            normalized.append(
                {
                    "question_id": cls.generate_stable_id("cp", content_hash),
                    "domain": domain,
                    "skill": normalize_identifier(tech),
                    "role_tags": roles,
                    "difficulty": difficulty,
                    "question_type": str(rec.get("type") or "short_answer").lower(),
                    "question_text": prompt,
                    "reference_answer": ref_answer,
                    "expected_concepts": [str(t).strip() for t in rec.get("tags", []) if str(t).strip()],
                    "follow_up_hints": [],
                    "source": {
                        "source_name": "CodePrep Open Interview Questions",
                        "source_url": "https://github.com/codeprepdev/codeprep-questions",
                        "license": "CC-BY-4.0",
                        "attribution": "CodePrep — https://codeprep.dev",
                        "requires_human_review": False,
                        "review_status": "verified_open_source",
                        "content_hash": content_hash,
                    },
                }
            )
        return normalized, quarantined

    @classmethod
    def _normalize_30_seconds(
        cls, raw_records: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        normalized: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []

        for idx, rec in enumerate(raw_records):
            question = cls.normalize_whitespace(str(rec.get("question") or ""))
            answer = cls.normalize_whitespace(str(rec.get("answer") or ""))
            difficulty = cls.map_30s_expertise(rec.get("expertise"))
            tags = [str(t).strip().lower() for t in rec.get("tags", []) if str(t).strip()]

            if len(question) < 5 or not answer:
                quarantined.append({"source": "30_seconds", "index": idx, "reason": "Missing question or answer"})
                continue
            if difficulty is None or not tags:
                quarantined.append({"source": "30_seconds", "index": idx, "reason": "Missing expertise or tags"})
                continue

            domain = next((THIRTY_SEC_TAG_DOMAIN_MAP[t] for t in tags if t in THIRTY_SEC_TAG_DOMAIN_MAP), "web_frontend")
            content_hash = cls.compute_content_hash(question)
            normalized.append(
                {
                    "question_id": cls.generate_stable_id("30s", content_hash),
                    "domain": domain,
                    "skill": normalize_identifier(tags[0]),
                    "role_tags": ["Full Stack Developer", "Software Engineer"],
                    "difficulty": difficulty,
                    "question_type": "conceptual",
                    "question_text": question,
                    "reference_answer": answer,
                    "expected_concepts": [str(g).strip() for g in rec.get("goodToHear", []) if str(g).strip()],
                    "follow_up_hints": [],
                    "source": {
                        "source_name": "30 Seconds of Interviews",
                        "source_url": "https://github.com/Chalarangelo/30-seconds-of-interviews",
                        "license": "MIT",
                        "attribution": "30 Seconds of Interviews contributors (MIT License)",
                        "requires_human_review": False,
                        "review_status": "verified_open_source",
                        "content_hash": content_hash,
                    },
                }
            )
        return normalized, quarantined

    @classmethod
    def _normalize_ds_technical(
        cls, raw_records: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        normalized: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []

        for idx, rec in enumerate(raw_records):
            question = cls.normalize_whitespace(str(rec.get("question") or ""))
            answer = cls.normalize_whitespace(str(rec.get("answer") or ""))
            section = str(rec.get("section") or "").strip().lower()

            if len(question) < 5 or not answer:
                quarantined.append({"source": "ds_technical", "index": idx, "reason": "Missing question or answer"})
                continue

            if "sql" in section:
                domain, skill, qtype = "sql_postgresql", "sql", "sql"
                roles = ["Python Developer", "Software Engineer", "Full Stack Developer"]
            elif "python" in section:
                domain, skill, qtype = "python", "python", "coding"
                roles = ["Python Developer", "Generative AI Developer", "Software Engineer"]
            else:
                domain, skill, qtype = "dsa", "algorithms", "coding"
                roles = ["Software Engineer", "Python Developer", "Java Developer"]

            content_hash = cls.compute_content_hash(question)
            normalized.append(
                {
                    "question_id": cls.generate_stable_id("dst", content_hash),
                    "domain": domain,
                    "skill": skill,
                    "role_tags": roles,
                    "difficulty": "medium",
                    "question_type": qtype,
                    "question_text": question,
                    "reference_answer": answer,
                    "expected_concepts": cls.extract_concepts_from_answer(answer),
                    "follow_up_hints": [],
                    "source": {
                        "source_name": "Data Science Interviews (Technical)",
                        "source_url": "https://github.com/alexeygrigorev/data-science-interviews",
                        "license": "CC-BY-4.0",
                        "attribution": "Alexey Grigorev & contributors (CC-BY-4.0)",
                        "requires_human_review": True,
                        "review_status": "requires_human_review",
                        "content_hash": content_hash,
                    },
                }
            )
        return normalized, quarantined

    @classmethod
    def _normalize_ds_theory(
        cls, raw_records: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        normalized: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []

        for idx, rec in enumerate(raw_records):
            question = cls.normalize_whitespace(str(rec.get("question") or ""))
            answer = cls.normalize_whitespace(str(rec.get("answer") or ""))
            if len(question) < 5 or not answer:
                quarantined.append({"source": "ds_theory", "index": idx, "reason": "Missing question or community answer"})
                continue

            difficulty = cls.map_ds_marker(rec.get("difficulty_marker"))
            section = str(rec.get("section") or "ml_theory").strip().lower()
            content_hash = cls.compute_content_hash(question)
            normalized.append(
                {
                    "question_id": cls.generate_stable_id("dsm", content_hash),
                    "domain": "generative_ai",
                    "skill": normalize_identifier(section),
                    "role_tags": ["Generative AI Developer", "Python Developer"],
                    "difficulty": difficulty,
                    "question_type": "conceptual",
                    "question_text": question,
                    "reference_answer": answer,
                    "expected_concepts": cls.extract_concepts_from_answer(answer),
                    "follow_up_hints": [],
                    "source": {
                        "source_name": "Data Science Interviews (Theory)",
                        "source_url": "https://github.com/alexeygrigorev/data-science-interviews",
                        "license": "CC-BY-4.0",
                        "attribution": "Alexey Grigorev & contributors (CC-BY-4.0)",
                        "requires_human_review": True,
                        "review_status": "requires_human_review",
                        "content_hash": content_hash,
                    },
                }
            )
        return normalized, quarantined

    @classmethod
    def _normalize_awesome_genai(
        cls, raw_records: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        normalized: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []

        for idx, rec in enumerate(raw_records):
            question = cls.normalize_whitespace(str(rec.get("question") or ""))
            answer = cls.normalize_whitespace(str(rec.get("answer") or ""))
            if len(question) < 5 or not answer:
                quarantined.append({"source": "awesome_genai", "index": idx, "reason": "Missing question or answer"})
                continue

            sub = str(rec.get("subsection") or "").strip().lower()
            sec = str(rec.get("section") or "generative_ai").strip().lower()
            domain = "rag_vector_db" if "embedding" in sub else "generative_ai"
            skill = "embeddings" if "embedding" in sub else normalize_identifier(sec.split("(")[0])
            content_hash = cls.compute_content_hash(question)
            normalized.append(
                {
                    "question_id": cls.generate_stable_id("gai", content_hash),
                    "domain": domain,
                    "skill": skill,
                    "role_tags": ["Generative AI Developer", "Python Developer"],
                    "difficulty": "medium",
                    "question_type": "conceptual",
                    "question_text": question,
                    "reference_answer": answer,
                    "expected_concepts": cls.extract_concepts_from_answer(answer),
                    "follow_up_hints": [],
                    "source": {
                        "source_name": "Awesome Generative AI Guide",
                        "source_url": "https://github.com/aishwaryanr/awesome-generative-ai-guide",
                        "license": "MIT",
                        "attribution": "Aishwarya N R (MIT License)",
                        "requires_human_review": True,
                        "review_status": "requires_human_review",
                        "content_hash": content_hash,
                    },
                }
            )
        return normalized, quarantined

    @classmethod
    def preprocess_all(
        cls, raw_datasets: dict[str, list[dict[str, Any]]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        """Normalize all loaded raw datasets and deduplicate by normalized question hash."""
        all_candidates: list[dict[str, Any]] = []
        quarantined: list[dict[str, Any]] = []

        normalizers = [
            ("codeprep", cls._normalize_codeprep),
            ("30_seconds", cls._normalize_30_seconds),
            ("ds_technical", cls._normalize_ds_technical),
            ("ds_theory", cls._normalize_ds_theory),
            ("awesome_genai", cls._normalize_awesome_genai),
        ]

        raw_counts: dict[str, int] = {}
        for key, fn in normalizers:
            rows = raw_datasets.get(key, [])
            raw_counts[key] = len(rows)
            norm, quar = fn(rows)
            all_candidates.extend(norm)
            quarantined.extend(quar)

        seen_hashes: dict[str, str] = {}
        deduplicated: list[dict[str, Any]] = []
        duplicates: list[dict[str, Any]] = []

        for item in all_candidates:
            chash = item["source"]["content_hash"]
            if chash in seen_hashes:
                duplicates.append(
                    {
                        "duplicate_question_id": item["question_id"],
                        "kept_question_id": seen_hashes[chash],
                        "content_hash": chash,
                        "question_text": item["question_text"][:120],
                    }
                )
                continue
            seen_hashes[chash] = item["question_id"]
            deduplicated.append(item)

        stats = {
            "raw_counts": raw_counts,
            "total_raw": sum(raw_counts.values()),
            "pre_dedup_normalized": len(all_candidates),
            "post_dedup_normalized": len(deduplicated),
            "quarantined_count": len(quarantined),
            "duplicate_count": len(duplicates),
        }
        return deduplicated, quarantined, duplicates, stats
