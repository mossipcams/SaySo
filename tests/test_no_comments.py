from __future__ import annotations

import ast
import io
import subprocess
import tokenize
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFINITIONS = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _tracked(pattern: str) -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--", pattern],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    paths = (REPO_ROOT / name for name in result.stdout.decode().split("\0") if name)
    return [path for path in paths if path.is_file()]


def _python_violations(path: Path) -> list[str]:
    source = path.read_text(encoding="utf-8")
    found = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        if token.start[0] == 1 and token.string.startswith("#!"):
            continue
        found.append(f"line {token.start[0]}: comment")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, DEFINITIONS) and ast.get_docstring(node) is not None:
            found.append(f"line {node.body[0].lineno}: docstring")
    return found


def _shell_violations(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [
        f"line {number}: comment"
        for number, line in enumerate(lines[1:], start=2)
        if line.lstrip().startswith("#")
    ]


def _report(failures: dict[str, list[str]]) -> str:
    return "\n".join(
        f"{name}: {', '.join(found)}" for name, found in sorted(failures.items())
    )


def test_tracked_python_has_no_comments_or_docstrings() -> None:
    failures = {}
    for path in _tracked("*.py"):
        found = _python_violations(path)
        if found:
            failures[path.relative_to(REPO_ROOT).as_posix()] = found
    assert not failures, _report(failures)


def test_tracked_shell_has_no_comment_lines_after_shebang() -> None:
    failures = {}
    for path in _tracked("*.sh"):
        found = _shell_violations(path)
        if found:
            failures[path.relative_to(REPO_ROOT).as_posix()] = found
    assert not failures, _report(failures)
