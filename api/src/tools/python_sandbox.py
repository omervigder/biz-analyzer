"""Python sandbox execution tool — safe execution of analytical code.

Provides a restricted execution environment for running custom statistical
models, data transformations, and calculations that don't fit into the
pre-built tool library.

Security model:
- Restricted builtins (no file I/O, exec, eval, network access)
- Timeout enforcement
- Memory limit via output size cap
- Pre-imported safe libraries (numpy, pandas, scipy, sklearn)
"""

from __future__ import annotations

import io
import logging
import signal
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from typing import Any

logger = logging.getLogger(__name__)

# Maximum execution time in seconds
MAX_EXECUTION_TIME = 30

# Maximum output size in characters
MAX_OUTPUT_SIZE = 50000

# Safe builtins allowed in sandbox
SAFE_BUILTINS = {
    "abs", "all", "any", "bin", "bool", "chr", "dict", "dir",
    "divmod", "enumerate", "filter", "float", "format", "frozenset",
    "getattr", "hasattr", "hash", "hex", "int", "isinstance", "issubclass",
    "iter", "len", "list", "map", "max", "min", "next", "oct", "ord",
    "pow", "print", "range", "repr", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "type", "zip",
}

# Forbidden patterns in code (basic safety checks)
FORBIDDEN_PATTERNS = [
    "import os", "import sys", "import subprocess", "import shutil",
    "import socket", "import urllib", "import requests", "import httpx",
    "__import__", "eval(", "exec(", "compile(",
    "open(", "file(", "os.system", "os.popen",
    "subprocess", "Popen",
]


def execute_python(
    code: str,
    input_data: dict[str, Any] | None = None,
    timeout: int = MAX_EXECUTION_TIME,
) -> dict[str, Any]:
    """Execute Python code in a restricted sandbox.

    The code has access to:
    - numpy (as np)
    - pandas (as pd)
    - scipy.stats (as stats)
    - sklearn modules
    - math, statistics, collections, itertools, functools
    - Any data passed via input_data (available as `data` variable)

    Args:
        code: Python code to execute
        input_data: Data to make available as the `data` variable
        timeout: Maximum execution time in seconds

    Returns:
        dict with:
            - output: stdout from execution
            - result: value of the `result` variable if set
            - error: error message if execution failed
            - execution_time_ms: execution duration
    """
    logger.info(f"Sandbox executing {len(code)} chars of Python code")

    # Safety check: scan for forbidden patterns
    code_lower = code.lower()
    for pattern in FORBIDDEN_PATTERNS:
        if pattern.lower() in code_lower:
            return {
                "output": "",
                "result": None,
                "error": f"Security violation: forbidden pattern '{pattern}' detected",
                "execution_time_ms": 0,
            }

    # Build execution namespace with safe imports
    namespace = _build_namespace(input_data)

    # Capture stdout/stderr
    stdout_capture = io.StringIO()
    stderr_capture = io.StringIO()

    import time
    start_time = time.time()

    try:
        # Set timeout (Unix only)
        if sys.platform != "win32":
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(timeout)

        try:
            with redirect_stdout(stdout_capture), redirect_stderr(stderr_capture):
                exec(compile(code, "<sandbox>", "exec"), namespace)
        finally:
            if sys.platform != "win32":
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)

        elapsed_ms = (time.time() - start_time) * 1000

        # Extract result variable if set
        result = namespace.get("result", None)

        # Serialize result
        if result is not None:
            result = _serialize_result(result)

        # Get output
        output = stdout_capture.getvalue()[:MAX_OUTPUT_SIZE]
        errors = stderr_capture.getvalue()[:5000]

        return {
            "output": output,
            "result": result,
            "error": errors if errors else None,
            "execution_time_ms": round(elapsed_ms, 1),
        }

    except TimeoutError:
        elapsed_ms = (time.time() - start_time) * 1000
        return {
            "output": stdout_capture.getvalue()[:MAX_OUTPUT_SIZE],
            "result": None,
            "error": f"Execution timed out after {timeout} seconds",
            "execution_time_ms": round(elapsed_ms, 1),
        }
    except Exception as e:
        elapsed_ms = (time.time() - start_time) * 1000
        tb = traceback.format_exc()
        return {
            "output": stdout_capture.getvalue()[:MAX_OUTPUT_SIZE],
            "result": None,
            "error": f"{type(e).__name__}: {e}\n{tb[-1000:]}",
            "execution_time_ms": round(elapsed_ms, 1),
        }


def _build_namespace(input_data: dict[str, Any] | None) -> dict[str, Any]:
    """Build the execution namespace with safe imports and input data."""
    import math
    import statistics
    import collections
    import itertools
    import functools
    from datetime import datetime, timedelta

    import numpy as np
    import pandas as pd
    from scipy import stats as scipy_stats

    namespace: dict[str, Any] = {
        "__builtins__": {name: getattr(__builtins__ if isinstance(__builtins__, dict) else type(__builtins__), name, None)
                        for name in SAFE_BUILTINS
                        if hasattr(__builtins__ if isinstance(__builtins__, dict) else type(__builtins__), name)},
        # Safe standard library
        "math": math,
        "statistics": statistics,
        "collections": collections,
        "itertools": itertools,
        "functools": functools,
        "datetime": datetime,
        "timedelta": timedelta,
        # Data science libraries
        "np": np,
        "numpy": np,
        "pd": pd,
        "pandas": pd,
        "stats": scipy_stats,
        "scipy_stats": scipy_stats,
    }

    # Add sklearn if available
    try:
        from sklearn import cluster, preprocessing, metrics, decomposition, linear_model
        namespace["sklearn_cluster"] = cluster
        namespace["sklearn_preprocessing"] = preprocessing
        namespace["sklearn_metrics"] = metrics
        namespace["sklearn_decomposition"] = decomposition
        namespace["sklearn_linear_model"] = linear_model
    except ImportError:
        pass

    # Fix builtins — ensure print works
    namespace["__builtins__"]["print"] = print
    namespace["__builtins__"]["range"] = range
    namespace["__builtins__"]["len"] = len
    namespace["__builtins__"]["enumerate"] = enumerate
    namespace["__builtins__"]["zip"] = zip
    namespace["__builtins__"]["map"] = map
    namespace["__builtins__"]["filter"] = filter
    namespace["__builtins__"]["sorted"] = sorted
    namespace["__builtins__"]["reversed"] = reversed
    namespace["__builtins__"]["isinstance"] = isinstance
    namespace["__builtins__"]["type"] = type
    namespace["__builtins__"]["dict"] = dict
    namespace["__builtins__"]["list"] = list
    namespace["__builtins__"]["set"] = set
    namespace["__builtins__"]["tuple"] = tuple
    namespace["__builtins__"]["str"] = str
    namespace["__builtins__"]["int"] = int
    namespace["__builtins__"]["float"] = float
    namespace["__builtins__"]["bool"] = bool

    # Input data
    if input_data:
        namespace["data"] = input_data

    # Result placeholder
    namespace["result"] = None

    return namespace


def _serialize_result(result: Any) -> Any:
    """Serialize execution result to JSON-compatible format."""
    import numpy as np
    import pandas as pd

    if isinstance(result, pd.DataFrame):
        return result.head(100).to_dict(orient="records")
    elif isinstance(result, pd.Series):
        return result.head(100).to_dict()
    elif isinstance(result, np.ndarray):
        return result.tolist()[:1000]
    elif isinstance(result, np.integer):
        return int(result)
    elif isinstance(result, np.floating):
        return float(result)
    elif isinstance(result, (dict, list, str, int, float, bool, type(None))):
        return result
    else:
        return str(result)[:MAX_OUTPUT_SIZE]


def _timeout_handler(signum, frame):
    """Signal handler for execution timeout."""
    raise TimeoutError("Code execution timed out")
