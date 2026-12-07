from __future__ import annotations

import ast
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SATELLITE_PREFIX = "satellite/"
INTEGRATION_PREFIX = "custom_components/sayso"
FORBIDDEN_SATELLITE_ROOTS = frozenset({"custom_components", "homeassistant"})
TOOL_EXECUTION_CALLS = frozenset({"async_call_tool", "async_add_assistant_content"})
TOOL_EXECUTOR = "custom_components/sayso/conversation.py"
LLAMA_CLIENT = "custom_components/sayso/client.py"
MODEL_DOWNLOAD = "custom_components/sayso/model_store.py"
SESSION_REQUEST_METHODS = frozenset({"get", "post", "put", "patch", "delete", "request"})


def _tracked_python(prefix: str) -> dict[str, ast.Module]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--", prefix],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    names = [name for name in result.stdout.decode().split("\0") if name.endswith(".py")]
    return {
        name: ast.parse((REPO_ROOT / name).read_text(encoding="utf-8"), filename=name)
        for name in names
    }


def _called_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _receiver_name(node: ast.expr) -> str:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Call):
        return _called_name(node) or ""
    return ""


def _is_session_request(call: ast.Call) -> bool:
    if not isinstance(call.func, ast.Attribute):
        return False
    if call.func.attr not in SESSION_REQUEST_METHODS:
        return False
    return "session" in _receiver_name(call.func.value).lower()


def _modules_with_calls(
    trees: dict[str, ast.Module],
    matches: Callable[[ast.Call], bool],
) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for name, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and matches(node):
                found.setdefault(name, set()).add(_called_name(node) or "")
    return found


def _imported_roots(tree: ast.Module) -> Iterable[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module.split(".")[0]


def test_satellite_never_imports_integration_or_home_assistant() -> None:
    violations = {
        name: sorted(FORBIDDEN_SATELLITE_ROOTS & set(_imported_roots(tree)))
        for name, tree in _tracked_python(SATELLITE_PREFIX).items()
    }
    violations = {name: found for name, found in violations.items() if found}
    assert not violations


def test_tool_execution_happens_only_in_the_validated_executor() -> None:
    sites = _modules_with_calls(
        _tracked_python(INTEGRATION_PREFIX),
        lambda call: _called_name(call) in TOOL_EXECUTION_CALLS,
    )
    assert sites == {TOOL_EXECUTOR: {"async_add_assistant_content"}}


def test_llama_cpp_http_is_only_issued_from_the_client_module() -> None:
    sites = _modules_with_calls(
        _tracked_python(INTEGRATION_PREFIX),
        _is_session_request,
    )
    assert set(sites) == {LLAMA_CLIENT, MODEL_DOWNLOAD}
