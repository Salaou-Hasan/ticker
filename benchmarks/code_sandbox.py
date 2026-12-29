"""Extract model-written Python and run unit tests in a restricted subprocess."""

import ast
import json
import os
import re
import subprocess
import sys
import tempfile

ALLOWED_IMPORTS = {
    "math",
    "re",
    "json",
    "collections",
    "itertools",
    "functools",
    "string",
    "statistics",
    "decimal",
    "fractions",
    "typing",
    "heapq",
    "bisect",
    "operator",
    "numbers",
}

FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "memoryview",
    "os",
    "sys",
    "subprocess",
    "socket",
    "pathlib",
    "shutil",
    "glob",
    "importlib",
    "builtins",
    "ctypes",
    "multiprocessing",
    "threading",
}


class UnsafeCode(ValueError):
    pass


class _SafetyVisitor(ast.NodeVisitor):
    def visit_Import(self, node):
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root not in ALLOWED_IMPORTS:
                raise UnsafeCode(f"import not allowed: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        root = (node.module or "").split(".")[0]
        if root not in ALLOWED_IMPORTS:
            raise UnsafeCode(f"import not allowed: {node.module}")
        self.generic_visit(node)

    def visit_Name(self, node):
        if node.id in FORBIDDEN_NAMES:
            raise UnsafeCode(f"name not allowed: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if node.attr.startswith("__"):
            raise UnsafeCode(f"dunder attribute not allowed: {node.attr}")
        self.generic_visit(node)


def extract_code(text, function_name):
    """Return the Python code block containing function_name if present."""
    if not text:
        return ""
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    for block in fenced:
        if re.search(rf"^\s*def\s+{re.escape(function_name)}\b", block, re.M):
            return block.strip()
    if fenced:
        return fenced[0].strip()

    pattern = rf"^\s*(?:def\s+{re.escape(function_name)}\b|(?:from|import)\s+)"
    match = re.search(pattern, text, re.M)
    snippet = text[match.start():] if match else text
    snippet = snippet.strip()
    # Drop trailing prose lines until the snippet compiles.
    lines = snippet.splitlines()
    while lines:
        candidate = "\n".join(lines).strip()
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            lines.pop()
    return ""


def _load_expected(expected):
    return json.loads(json.dumps(expected))


def _build_harness(code, tests):
    lines = [
        "import json",
        "import math",
        "import re",
        "import collections",
        "import itertools",
        "import functools",
        "import string",
        "import statistics",
        "import decimal",
        "import fractions",
    ]
    lines.append(code)
    lines.append("")
    lines.append("_bench_results = []")
    lines.append("def _bench_strict_eq(a, b):")
    lines.append("    if isinstance(b, bool):")
    lines.append("        return isinstance(a, bool) and a == b")
    lines.append("    if isinstance(b, (int, float)) and not isinstance(b, bool):")
    lines.append("        return isinstance(a, (int, float)) and not isinstance(a, bool) and a == b")
    lines.append("    if isinstance(b, dict):")
    lines.append("        return isinstance(a, dict) and set(a.keys()) == set(b.keys()) and all(_bench_strict_eq(a[k], b[k]) for k in b)")
    lines.append("    if isinstance(b, (list, tuple)):")
    lines.append("        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(_bench_strict_eq(x, y) for x, y in zip(a, b))")
    lines.append("    return a == b")
    lines.append("def _bench_run(name, fn, expected):")
    lines.append("    try:")
    lines.append("        value = fn()")
    lines.append("        ok = _bench_strict_eq(value, expected)")
    lines.append("        error = None")
    lines.append("    except Exception as exc:")
    lines.append("        ok = False")
    lines.append("        error = f'{type(exc).__name__}: {exc}'")
    lines.append("    _bench_results.append({'name': name, 'passed': bool(ok), 'error': error})")
    for test in tests:
        expected = _load_expected(test["expected"])
        lines.append(
            "_bench_run({}, lambda: {}, {})".format(
                json.dumps(test["name"]),
                test["call"],
                repr(expected),
            )
        )
    lines.append("print('BENCH_RESULT:' + json.dumps(_bench_results))")
    return "\n".join(lines) + "\n"


def score_code(item, response):
    """Run item['tests'] against extracted code. Returns score details."""
    function_name = item["function_name"]
    tests = item["tests"]
    total = len(tests)
    base = {
        "code_extracted": "",
        "tests": [{"name": t["name"], "passed": False, "error": "not run"} for t in tests],
        "passed": 0,
        "total": total,
        "execution_error": None,
        "safety_error": None,
    }
    code = extract_code(response, function_name)
    if not code:
        base["execution_error"] = "no Python code found"
        return {"score": 0.0, "details": base, "failure_reasons": ["no code found"]}
    base["code_extracted"] = code
    try:
        tree = ast.parse(code)
        _SafetyVisitor().visit(tree)
    except SyntaxError as exc:
        base["execution_error"] = f"SyntaxError: {exc}"
        return {"score": 0.0, "details": base, "failure_reasons": ["code syntax error"]}
    except UnsafeCode as exc:
        base["safety_error"] = str(exc)
        return {"score": 0.0, "details": base, "failure_reasons": [f"restricted environment: {exc}"]}

    harness = _build_harness(code, tests)
    env = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PATH": os.environ.get("PATH", ""),
    }
    for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP"):
        if key in os.environ:
            env[key] = os.environ[key]

    try:
        with tempfile.TemporaryDirectory(prefix="ticker_bench_") as workdir:
            script = os.path.join(workdir, "candidate.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(harness)
            proc = subprocess.run(
                [sys.executable, "-I", script],
                cwd=workdir,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
            )
    except subprocess.TimeoutExpired:
        base["execution_error"] = "timeout (8s)"
        return {"score": 0.0, "details": base, "failure_reasons": ["code timeout"]}
    except OSError as exc:
        base["execution_error"] = f"subprocess failed: {exc}"
        return {
            "score": 0.0,
            "details": base,
            "failure_reasons": ["code runner infrastructure error"],
            "infrastructure_error": True,
        }

    parsed = None
    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith("BENCH_RESULT:"):
            try:
                parsed = json.loads(line[len("BENCH_RESULT:"):])
            except json.JSONDecodeError:
                parsed = None
            break
    if parsed is None:
        err = (proc.stderr or proc.stdout or "").strip().splitlines()
        base["execution_error"] = "runtime error: " + (" | ".join(err[-3:]) if err else f"exit {proc.returncode}")
        return {"score": 0.0, "details": base, "failure_reasons": ["code did not run to completion"]}

    base["tests"] = parsed
    passed = sum(1 for t in parsed if t.get("passed"))
    base["passed"] = passed
    failures = [f"test failed: {t['name']}" for t in parsed if not t.get("passed")]
    return {"score": passed / total if total else 0.0, "details": base, "failure_reasons": failures}
