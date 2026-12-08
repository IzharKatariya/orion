import ast
import io
import sys
import time
import traceback
from typing import Any, Dict

ALLOWED_IMPORTS = {
    "math", "statistics", "decimal", "datetime", "json",
    "re", "collections", "itertools", "functools", "typing", "dataclasses",
}

BLOCKED_IMPORTS = {
    "os", "subprocess", "sys", "shutil", "socket", "requests",
    "httpx", "urllib", "pathlib", "importlib", "builtins", "ctypes",
}

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_IMPORTS:
        raise ImportError(f"import of '{root}' is not allowed in sandboxed execution")
    return __import__(name, globals, locals, fromlist, level)

SAFE_BUILTINS: Dict[str, Any] = {
    "__import__": _safe_import,
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "print": print, "range": range,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "Exception": Exception,
    "ValueError": ValueError, "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError, "KeyError": KeyError, "IndexError": IndexError,
}

async def run_python_snippet(code: str, timeout_seconds: int = 10) -> Dict[str, Any]:
    start = time.monotonic()

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "success": False,
            "output": "",
            "error": f"SyntaxError: {e}",
            "execution_ms": round((time.monotonic() - start) * 1000, 2),
        }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_IMPORTS or root not in ALLOWED_IMPORTS:
                    return {
                        "success": False,
                        "output": "",
                        "error": f"import of '{root}' is not allowed in sandboxed execution",
                        "execution_ms": 0.0,
                    }
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in BLOCKED_IMPORTS or root not in ALLOWED_IMPORTS:
                return {
                    "success": False,
                    "output": "",
                    "error": f"import of '{root}' is not allowed in sandboxed execution",
                    "execution_ms": 0.0,
                }

    captured_stdout = io.StringIO()
    namespace: Dict[str, Any] = {"__builtins__": SAFE_BUILTINS}
    old_stdout = sys.stdout

    try:
        sys.stdout = captured_stdout
        exec(compile(tree, "<orion_sandbox>", "exec"), namespace)  # nosec B102
        return {
            "success": True,
            "output": captured_stdout.getvalue(),
            "error": None,
            "execution_ms": round((time.monotonic() - start) * 1000, 2),
        }
    except Exception:
        return {
            "success": False,
            "output": captured_stdout.getvalue(),
            "error": traceback.format_exc(),
            "execution_ms": round((time.monotonic() - start) * 1000, 2),
        }
    finally:
        sys.stdout = old_stdout

async def lint_code(code: str) -> Dict[str, Any]:
    start = time.monotonic()
    issues = []

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "passed": False,
            "issues": [f"SyntaxError line {e.lineno}: {e.msg}"],
            "execution_ms": round((time.monotonic() - start) * 1000, 2),
        }

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(f"Line {node.lineno}: bare except clause - catch specific exceptions")
        if isinstance(node, ast.Compare):
            for op in node.ops:
                if isinstance(op, ast.Eq):
                    issues.append(f"Line {node.lineno}: consider using 'is None' instead of '== None'")

    return {
        "passed": len(issues) == 0,
        "issues": issues,
        "line_count": len(code.splitlines()),
        "execution_ms": round((time.monotonic() - start) * 1000, 2),
    }

async def explain_traceback(traceback_text: str) -> Dict[str, Any]:
    lines = traceback_text.strip().splitlines()
    error_line = lines[-1] if lines else "Unknown error"
    error_type = error_line.split(":")[0].strip() if ":" in error_line else error_line

    file_refs = [l for l in lines if l.strip().startswith("File")]
    last_file_ref = file_refs[-1] if file_refs else "Unknown location"

    return {
        "error_type": error_type,
        "error_message": error_line,
        "last_location": last_file_ref,
        "full_traceback": traceback_text,
        "suggestion": f"Fix the {error_type} at {last_file_ref}",
    }
