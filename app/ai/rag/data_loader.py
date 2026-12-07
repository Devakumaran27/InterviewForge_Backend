import json
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR = Path("data/raw")


class DatasetLoadError(Exception):
    """Raised when a raw dataset file cannot be loaded or parsed."""


class DataLoader:
    """Read-only loader for raw JSON and Markdown interview datasets."""

    def __init__(self, raw_dir: Path | str = DEFAULT_RAW_DIR) -> None:
        self.raw_dir = Path(raw_dir)
        if not self.raw_dir.exists():
            raise FileNotFoundError(f"Raw dataset directory not found: {self.raw_dir}")

    def load_json(self, filename: str | Path) -> Any:
        """Load and parse a UTF-8 JSON file without modifying it."""
        path = Path(filename)
        if not path.is_absolute() and not path.exists():
            path = self.raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"JSON dataset file not found: {path}")

        try:
            content = path.read_text(encoding="utf-8")
            return json.loads(content)
        except json.JSONDecodeError as exc:
            raise DatasetLoadError(f"Invalid JSON in {path}: {exc.msg}") from exc
        except OSError as exc:
            raise DatasetLoadError(f"Failed to read {path}: {exc}") from exc

    def load_text(self, filename: str | Path) -> str:
        """Load a UTF-8 text/Markdown file without modifying it."""
        path = Path(filename)
        if not path.is_absolute() and not path.exists():
            path = self.raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise DatasetLoadError(f"Failed to read {path}: {exc}") from exc

    def load_codeprep_raw(self) -> list[dict[str, Any]]:
        """Load CodePrep questions list from codeprep_questions.json."""
        payload = self.load_json("codeprep_questions.json")
        if not isinstance(payload, dict) or not isinstance(payload.get("questions"), list):
            raise DatasetLoadError("codeprep_questions.json must contain a 'questions' list.")
        return payload["questions"]

    def load_30_seconds_raw(self) -> list[dict[str, Any]]:
        """Load 30 Seconds of Interviews records from 30_seconds_of_interviews.json."""
        payload = self.load_json("30_seconds_of_interviews.json")
        if not isinstance(payload, list):
            raise DatasetLoadError("30_seconds_of_interviews.json must be a JSON array.")
        return payload

    @staticmethod
    def parse_ds_interviews_technical(markdown_text: str) -> list[dict[str, Any]]:
        """Parse Q&A records from ds_interviews_technical.md."""
        records: list[dict[str, Any]] = []
        current_section = ""
        current_q: str | None = None
        current_ans_lines: list[str] = []
        sql_context: list[str] = []

        def flush_current() -> None:
            nonlocal current_q, current_ans_lines
            if current_q is not None:
                answer = "\n".join(current_ans_lines).strip()
                question_full = current_q
                if current_section.lower() == "sql" and sql_context:
                    question_full = f"{current_q}\n\nContext: {' '.join(sql_context)}"
                records.append(
                    {
                        "section": current_section,
                        "question": question_full,
                        "answer": answer,
                    }
                )
            current_q = None
            current_ans_lines = []

        q_pattern = re.compile(r"^\*\*(\d+)\)\*\*\s*(.+)$")
        for line in markdown_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                flush_current()
                current_section = stripped[3:].strip()
                sql_context = []
                continue

            if current_section.lower() == "table of contents" or not current_section:
                continue

            match = q_pattern.match(stripped)
            if match:
                flush_current()
                current_q = match.group(2).strip()
                continue

            if current_q is None:
                if (
                    current_section.lower() == "sql"
                    and stripped
                    and not stripped.startswith("<img")
                    and not stripped.startswith("Write SQL")
                ):
                    sql_context.append(stripped.lstrip("* ").strip())
                continue

            if stripped in ("<br/>", "<br>") or stripped.startswith("<img "):
                continue
            current_ans_lines.append(line)

        flush_current()
        return records

    @staticmethod
    def parse_ds_interviews_theory(markdown_text: str) -> list[dict[str, Any]]:
        """Parse Q&A records from ds_interviews_theory.md without treating headings as questions."""
        records: list[dict[str, Any]] = []
        current_section = ""
        current_q: str | None = None
        current_emoji: str | None = None
        current_ans_lines: list[str] = []

        def flush_current() -> None:
            nonlocal current_q, current_emoji, current_ans_lines
            if current_q is not None:
                records.append(
                    {
                        "section": current_section,
                        "question": current_q,
                        "difficulty_marker": current_emoji,
                        "answer": "\n".join(current_ans_lines).strip(),
                    }
                )
            current_q = None
            current_emoji = None
            current_ans_lines = []

        bold_q_pattern = re.compile(r"^\*\*(.+?)\*\*\s*$")
        for line in markdown_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("## "):
                flush_current()
                current_section = stripped[3:].strip()
                continue

            if current_section.lower() == "table of contents" or not current_section:
                continue

            match = bold_q_pattern.match(stripped)
            if match:
                candidate = match.group(1).strip()
                has_marker = any(m in candidate for m in ("👶", "⭐", "🚀"))
                if "?" in candidate or has_marker:
                    flush_current()
                    marker = None
                    for m in ("👶", "⭐", "🚀"):
                        if m in candidate:
                            marker = m
                            candidate = candidate.replace(m, "").strip()
                            break
                    current_q = candidate
                    current_emoji = marker
                    continue

            if current_q is None:
                continue

            if stripped in ("<br/>", "<br>"):
                continue
            current_ans_lines.append(line)

        flush_current()
        return records

    @staticmethod
    def parse_awesome_genai_markdown(markdown_text: str) -> list[dict[str, Any]]:
        """Parse numbered Q&A records from awesome_genai_60_questions.md."""
        records, _skipped = DataLoader.parse_awesome_genai_markdown_with_stats(markdown_text)
        return records

    @staticmethod
    def parse_awesome_genai_markdown_with_stats(
        markdown_text: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        """Parse numbered Q&A records and track skipped/incomplete items."""
        records: list[dict[str, Any]] = []
        skipped: list[dict[str, str]] = []
        current_section = ""
        current_subsection = ""
        q_lines: list[str] = []
        ans_lines: list[str] = []
        in_answer = False
        in_code = False

        def flush_current() -> None:
            nonlocal q_lines, ans_lines, in_answer
            if q_lines:
                q_text = " ".join(ln.strip() for ln in q_lines if ln.strip())
                q_text = re.sub(r"^\*{2,}|\*{2,}$", "", q_text).strip()
                q_text = re.sub(r"\*{4}", "", q_text).strip()
                ans_text = "\n".join(ans_lines).strip()
                if q_text and ans_text:
                    records.append(
                        {
                            "section": current_section,
                            "subsection": current_subsection,
                            "question": q_text,
                            "answer": ans_text,
                        }
                    )
                else:
                    skipped.append(
                        {
                            "section": current_section,
                            "question": q_text,
                            "reason": "Missing answer content",
                        }
                    )
            q_lines = []
            ans_lines = []
            in_answer = False

        top_q_pattern = re.compile(r"^(\d+)\.\s+(.+)$")
        bold_q_pattern = re.compile(r"^\*\*(\d+)\.\s+(.+)$")

        for raw_line in markdown_text.splitlines():
            stripped = raw_line.strip()
            if stripped.startswith("```"):
                in_code = not in_code

            if not in_code:
                if raw_line.startswith("## "):
                    flush_current()
                    current_section = stripped[3:].strip()
                    current_subsection = ""
                    continue
                if raw_line.startswith("### ") and not stripped.startswith("### **"):
                    flush_current()
                    current_subsection = stripped[4:].strip()
                    continue
                if not raw_line.startswith((" ", "\t")):
                    match = top_q_pattern.match(raw_line) or bold_q_pattern.match(raw_line)
                    if match:
                        flush_current()
                        q_lines.append(match.group(2).strip())
                        continue
                    if stripped == "---":
                        flush_current()
                        continue

            if q_lines:
                if not in_answer:
                    if stripped.startswith("- Answer:") or stripped.startswith("Answer:"):
                        in_answer = True
                        after = stripped.split("Answer:", 1)[1].strip()
                        if after:
                            ans_lines.append(after)
                    elif stripped == "":
                        in_answer = True
                    else:
                        q_lines.append(stripped)
                else:
                    ans_lines.append(raw_line)

        flush_current()
        return records, skipped

    def load_all_raw(self) -> dict[str, list[dict[str, Any]]]:
        """Load and parse all raw datasets into source-keyed dictionaries."""
        logger.info("Loading raw datasets from %s", self.raw_dir)
        tech_md = self.load_text("ds_interviews_technical.md")
        theory_md = self.load_text("ds_interviews_theory.md")
        genai_md = self.load_text("awesome_genai_60_questions.md")

        return {
            "codeprep": self.load_codeprep_raw(),
            "30_seconds": self.load_30_seconds_raw(),
            "ds_technical": self.parse_ds_interviews_technical(tech_md),
            "ds_theory": self.parse_ds_interviews_theory(theory_md),
            "awesome_genai": self.parse_awesome_genai_markdown(genai_md),
        }
