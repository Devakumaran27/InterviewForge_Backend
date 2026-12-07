import re
import unicodedata

SUPPORTED_DOMAINS: tuple[str, ...] = (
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
    "web_frontend",
)

SUPPORTED_ROLES: tuple[str, ...] = (
    "Generative AI Developer",
    "Python Developer",
    "Java Developer",
    "Full Stack Developer",
    "Software Engineer",
)

SKILL_ALIASES: dict[str, str] = {
    "ai_engineering": "generative_ai",
    "databases_sql": "sql",
    "http_apis": "rest_apis",
    "sql_postgresql": "sql",
    "rest_apis_fastapi": "fastapi",
    "rag_vector_db": "rag",
    "langchain_langgraph_mcp": "langgraph",
    "git_docker_deployment": "docker",
    "data_structures_and_algorithms": "algorithms",
}


def normalize_identifier(value: str) -> str:
    """Normalize Unicode, whitespace, and punctuation into canonical snake_case."""
    nfkc = unicodedata.normalize("NFKC", value)
    cleaned = nfkc.strip().lower()
    cleaned = re.sub(r"[\s\-/]+", "_", cleaned)
    cleaned = re.sub(r"[^a-z0-9_]", "", cleaned)
    return re.sub(r"_+", "_", cleaned).strip("_")


def normalize_skill(value: str) -> str:
    """Normalize a skill identifier and map known aliases to canonical skill names."""
    slug = normalize_identifier(value)
    return SKILL_ALIASES.get(slug, slug)
