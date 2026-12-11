"""Unit tests for scripts/check_function_length.py."""

from __future__ import annotations

from pathlib import Path

from scripts.check_function_length import audit_directory, main


def _make_func(name: str, total_lines: int, *, is_async: bool = False) -> str:
    prefix = "async def" if is_async else "def"
    body_lines = ["    x = 1" for _ in range(total_lines - 2)]
    return "\n".join([f"{prefix} {name}() -> int:", *body_lines, "    return x"])


def test_boundary_line_counts_and_async_methods(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text(
        "\n\n".join(
            [
                _make_func("f_59", 59),
                _make_func("f_60", 60),
                _make_func("f_61", 61),
                _make_func("af_61", 61, is_async=True),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    files, all_funcs, violations, errors = audit_directory(tmp_path)
    assert files == 1
    assert len(all_funcs) == 4
    assert errors == []
    assert [(v.qualified_name, v.length) for v in violations] == [
        ("f_61", 61),
        ("af_61", 61),
    ]


def test_class_methods_nested_functions_and_excluded_dirs(tmp_path: Path) -> None:
    nested_body = "\n".join(["            y = 1" for _ in range(59)])
    (tmp_path / "mod.py").write_text(
        "class Outer:\n"
        "    def method(self) -> int:\n"
        "        def inner() -> int:\n"
        f"{nested_body}\n"
        "            return y\n"
        "        return inner()\n",
        encoding="utf-8",
    )
    for excluded in (".venv", ".git", "__pycache__", ".pytest_cache"):
        d = tmp_path / excluded
        d.mkdir()
        (d / "ignored.py").write_text(_make_func("too_long", 75) + "\n", encoding="utf-8")

    files, all_funcs, violations, errors = audit_directory(tmp_path)
    assert files == 1
    assert errors == []
    assert [(v.qualified_name, v.length) for v in violations] == [
        ("Outer.method", 63),
        ("Outer.method.inner", 61),
    ]
    assert main([str(tmp_path)]) == 1


def test_syntax_error_fails_with_exit_code_one(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def bad(:\n    pass\n", encoding="utf-8")
    assert main([str(tmp_path)]) == 1
