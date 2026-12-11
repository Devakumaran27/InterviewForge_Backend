"""AST-based repository audit enforcing <= 100 physical lines per Python function/method."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import sys

MAX_FUNCTION_LINES = 100
EXCLUDED_DIRS = frozenset({".venv", ".git", "__pycache__", ".pytest_cache", "node_modules"})


@dataclass(frozen=True)
class FunctionMeasurement:
    file_path: str
    qualified_name: str
    start_line: int
    end_line: int
    length: int


def discover_python_files(root: Path) -> list[Path]:
    """Discover repository-owned Python files while excluding virtualenvs and caches."""
    discovered: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        if any(part in EXCLUDED_DIRS for part in path.relative_to(root).parts):
            continue
        discovered.append(path)
    return discovered


class _FunctionVisitor(ast.NodeVisitor):
    def __init__(self, rel_path: str) -> None:
        self._rel_path = rel_path
        self._scope: list[str] = []
        self.measurements: list[FunctionMeasurement] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._scope.append(node.name)
        self.generic_visit(node)
        self._scope.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._scope.append(node.name)
        end_line = node.end_lineno or node.lineno
        self.measurements.append(
            FunctionMeasurement(
                file_path=self._rel_path,
                qualified_name=".".join(self._scope),
                start_line=node.lineno,
                end_line=end_line,
                length=end_line - node.lineno + 1,
            )
        )
        self.generic_visit(node)
        self._scope.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)


def audit_directory(
    root: Path,
    *,
    max_lines: int = MAX_FUNCTION_LINES,
) -> tuple[int, list[FunctionMeasurement], list[FunctionMeasurement], list[str]]:
    """Audit all Python files under root and return (files_count, all_funcs, violations, parse_errors)."""
    files = discover_python_files(root)
    all_funcs: list[FunctionMeasurement] = []
    parse_errors: list[str] = []

    for path in files:
        rel_path = path.relative_to(root).as_posix()
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path)
        except (SyntaxError, OSError) as exc:
            parse_errors.append(f"{rel_path}: {type(exc).__name__}: {exc}")
            continue

        visitor = _FunctionVisitor(rel_path)
        visitor.visit(tree)
        all_funcs.extend(visitor.measurements)

    violations = sorted(
        (m for m in all_funcs if m.length > max_lines),
        key=lambda m: (-m.length, m.file_path, m.start_line),
    )
    return len(files), all_funcs, violations, parse_errors


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent.parent
    file_count, all_funcs, violations, parse_errors = audit_directory(root)
    longest = max((m.length for m in all_funcs), default=0)

    print(
        f"Function length audit: files={file_count} functions={len(all_funcs)} "
        f"violations={len(violations)} parse_errors={len(parse_errors)} longest={longest}"
    )
    for err in parse_errors:
        print(f"PARSE_ERROR: {err}", file=sys.stderr)
    for item in violations:
        print(
            f"VIOLATION: {item.file_path}:{item.start_line}-{item.end_line} "
            f"{item.qualified_name} length={item.length}"
        )

    return 1 if (violations or parse_errors) else 0


if __name__ == "__main__":
    raise SystemExit(main())
