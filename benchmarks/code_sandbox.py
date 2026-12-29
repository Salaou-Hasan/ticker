"""Extract model-written Python and run unit tests in a restricted subprocess."""

import ast
import json
import os
import re
import signal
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
    "__builtins__",
    "__build_class__",
    "__loader__",
    "__spec__",
    "input",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "breakpoint",
    "help",
    "license",
    "credits",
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
    "signal",
}

# Attributes that enable common sandbox escapes.
FORBIDDEN_ATTRS = {
    "__globals__",
    "__getattribute__",
    "__dict__",
    "__class__",
    "__bases__",
    "__mro__",
    "__subclasses__",
    "__code__",
    "__closure__",
    "__func__",
    "__self__",
    "__module__",
    "__import__",
    "__builtins__",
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
        if node.attr.startswith("__") or node.attr in FORBIDDEN_ATTRS:
            raise UnsafeCode(f"attribute not allowed: {node.attr}")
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
    lines = snippet.splitlines()
    while lines:
        candidate = "\n".join(lines).strip()
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            lines.pop()
    return ""


def _validate_call(call, function_name):
    """Parse test call as data: fn_name(literal args...)."""
    try:
        node = ast.parse(call, mode="eval")
    except SyntaxError as exc:
        raise UnsafeCode(f"invalid test call: {exc}") from exc
    if not isinstance(node, ast.Expression) or not isinstance(node.body, ast.Call):
        raise UnsafeCode("test call must be a simple function call")
    fn = node.body.func
    if not isinstance(fn, ast.Name) or fn.id != function_name:
        raise UnsafeCode("test call must invoke the target function")
    if node.body.keywords:
        raise UnsafeCode("keyword arguments are not allowed in test calls")
    try:
        args = [ast.literal_eval(arg) for arg in node.body.args]
    except Exception as exc:
        raise UnsafeCode(f"test arguments must be literals: {exc}") from exc
    return args


def _load_expected(expected):
    # Ensure JSON-safe literal value.
    return json.loads(json.dumps(expected))


def _build_harness(code, function_name, tests):
    payload = {
        "function_name": function_name,
        "tests": [
            {
                "name": test["name"],
                "args": _validate_call(test["call"], function_name),
                "expected": _load_expected(test["expected"]),
            }
            for test in tests
        ],
    }
    harness = r'''
import builtins as _builtins
import json as _json
import sys as _sys

_PAYLOAD = _json.loads(_sys.argv[1])
_CODE = _sys.stdin.read()
_RESULT_PATH = _sys.argv[2]

# Best-effort memory cap (POSIX). On Windows this is a no-op.
try:
    import resource as _resource
    _limit = 256 * 1024 * 1024
    _resource.setrlimit(_resource.RLIMIT_AS, (_limit, _limit))
except Exception:
    pass

_SAFE_BUILTINS = {}
for _name in [
    "abs","all","any","bool","chr","dict","enumerate","filter","float","format",
    "frozenset","hash","hex","int","isinstance","issubclass","iter","len","list",
    "map","max","min","next","oct","ord","pow","print","range","repr","reversed",
    "round","set","slice","sorted","str","sum","tuple","type","zip","Exception",
    "ValueError","TypeError","KeyError","IndexError","ZeroDivisionError","NameError",
    "RuntimeError","StopIteration","AssertionError","AttributeError","OverflowError",
    "RecursionError","ArithmeticError","LookupError",
]:
    if hasattr(_builtins, _name):
        _SAFE_BUILTINS[_name] = getattr(_builtins, _name)

class _BlockedImport:
    def __call__(self, name, globals=None, locals=None, fromlist=(), level=0):
        root = (name or "").split(".")[0]
        allowed = {"math","re","json","collections","itertools","functools","string","statistics","decimal","fractions","typing","heapq","bisect","operator","numbers"}
        if root not in allowed:
            raise ImportError(f"import not allowed: {name}")
        return _builtins.__import__(name, globals, locals, fromlist, level)

_SAFE_BUILTINS["__import__"] = _BlockedImport()
_SAFE_BUILTINS["True"] = True
_SAFE_BUILTINS["False"] = False
_SAFE_BUILTINS["None"] = None

def _strict_eq(a, b):
    if isinstance(b, bool):
        return isinstance(a, bool) and a == b
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        return isinstance(a, (int, float)) and not isinstance(a, bool) and a == b
    if isinstance(b, dict):
        return isinstance(a, dict) and set(a.keys()) == set(b.keys()) and all(_strict_eq(a[k], b[k]) for k in b)
    if isinstance(b, (list, tuple)):
        return isinstance(a, (list, tuple)) and len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    return a == b

def _write(payload):
    with open(_RESULT_PATH, "w", encoding="utf-8") as f:
        _json.dump(payload, f)

results = []
try:
    ns = {"__builtins__": _SAFE_BUILTINS}
    exec(compile(_CODE, "<candidate>", "exec"), ns, ns)
    fn = ns.get(_PAYLOAD["function_name"])
    if not callable(fn):
        _write({"ok": False, "execution_error": "function not found: " + str(_PAYLOAD["function_name"]), "results": []})
        _sys.exit(0)
    for t in _PAYLOAD["tests"]:
        try:
            value = fn(*t["args"])
            ok = _strict_eq(value, t["expected"])
            err = None
        except Exception as exc:
            ok = False
            err = f"{type(exc).__name__}: {exc}"
        results.append({"name": t["name"], "passed": bool(ok), "error": err})
    _write({"ok": True, "execution_error": None, "results": results})
except SystemExit as exc:
    _write({"ok": False, "execution_error": f"SystemExit: {exc.code}", "results": results})
except Exception as exc:
    _write({"ok": False, "execution_error": f"{type(exc).__name__}: {exc}", "results": results})
'''
    return harness, payload


def _kill_process_tree(proc):
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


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
        harness, payload = _build_harness(code, function_name, tests)
    except SyntaxError as exc:
        base["execution_error"] = f"SyntaxError: {exc}"
        return {"score": 0.0, "details": base, "failure_reasons": ["code syntax error"]}
    except UnsafeCode as exc:
        base["safety_error"] = str(exc)
        return {"score": 0.0, "details": base, "failure_reasons": [f"restricted environment: {exc}"]}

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
            script = os.path.join(workdir, "runner.py")
            result_path = os.path.join(workdir, "result.json")
            with open(script, "w", encoding="utf-8") as f:
                f.write(harness)
            popen_kwargs = {
                "cwd": workdir,
                "env": env,
                "stdin": subprocess.PIPE,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(
                [sys.executable, "-I", script, json.dumps(payload), result_path],
                **popen_kwargs,
            )
            try:
                stdout, stderr = proc.communicate(input=code, timeout=8)
            except subprocess.TimeoutExpired:
                _kill_process_tree(proc)
                try:
                    proc.communicate(timeout=2)
                except Exception:
                    pass
                base["execution_error"] = "timeout (8s)"
                return {"score": 0.0, "details": base, "failure_reasons": ["code timeout"]}

            result = None
            if os.path.exists(result_path):
                try:
                    with open(result_path, encoding="utf-8") as f:
                        result = json.load(f)
                except Exception:
                    result = None
    except OSError as exc:
        base["execution_error"] = f"subprocess failed: {exc}"
        return {
            "score": 0.0,
            "details": base,
            "failure_reasons": ["code runner infrastructure error"],
            "infrastructure_error": True,
        }

    if not isinstance(result, dict):
        err = ((stderr or "") + "\n" + (stdout or "")).strip().splitlines()
        base["execution_error"] = "runtime error: " + (" | ".join(err[-3:]) if err else f"exit {proc.returncode}")
        return {"score": 0.0, "details": base, "failure_reasons": ["code did not run to completion"]}

    parsed = result.get("results") if isinstance(result.get("results"), list) else []
    if not result.get("ok") and not parsed:
        base["execution_error"] = result.get("execution_error") or "runtime error"
        return {"score": 0.0, "details": base, "failure_reasons": ["code did not run to completion"]}

    by_name = {t.get("name"): t for t in parsed if isinstance(t, dict)}
    merged = []
    for t in tests:
        got = by_name.get(t["name"])
        if isinstance(got, dict) and "passed" in got:
            merged.append({"name": t["name"], "passed": bool(got.get("passed")), "error": got.get("error")})
        else:
            merged.append({"name": t["name"], "passed": False, "error": (result.get("execution_error") or "not run")})
    base["tests"] = merged
    passed = sum(1 for t in merged if t.get("passed"))
    base["passed"] = passed
    failures = [f"test failed: {t['name']}" for t in merged if not t.get("passed")]
    if result.get("execution_error") and not failures:
        failures = [str(result["execution_error"])]
    return {"score": passed / total if total else 0.0, "details": base, "failure_reasons": failures}
