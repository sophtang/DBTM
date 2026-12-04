# Adapted from https://github.com/JaeyeonKim01/PUMA
# Vendored from s-flm/sandbox_gsm8k.py.
import signal
import contextlib
import io
import re
import warnings
import math
import numpy as np


def _safe_exec_no_timer(code: str):
    """Execute code in a restricted env (timeout applied by caller)."""
    safe_builtins = {
        "abs": abs, "min": min, "max": max, "sum": sum,
        "len": len, "range": range, "enumerate": enumerate,
        "int": int, "float": float, "str": str, "bool": bool,
        "round": round,
        "print": print,
    }

    def _limited_import(name, globals=None, locals=None,
                        fromlist=(), level=0):
        if name == "math":
            return __import__(name, globals, locals, fromlist, level)
        raise ImportError(f"Import blocked: {name}")

    safe_builtins["__import__"] = _limited_import
    import math as _math
    ns = {"__builtins__": safe_builtins, "math": _math}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                exec(code, ns, ns)
    return ns


@contextlib.contextmanager
def _time_limit(timeout_s: float):
    has_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    old_handler = None
    if has_alarm:
        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        yield
    finally:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)


class _Timeout(Exception):
    pass


def _timeout_handler(signum, frame):
    raise _Timeout()


def _extract_code(text):
    fence = re.search(r"```(?:python)?\s*(.*?)```", text,
                      flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    i = text.find("def ")
    if i != -1:
        text = text[i:]
    text = text.strip()
    if not text:
        return text
    try:
        compile(text, "<sample>", "exec")
        return text
    except SyntaxError as err:
        if err.lineno is None or err.lineno <= 1:
            return text
        error_lineno = err.lineno
    lines = text.splitlines()
    candidate = "\n".join(lines[:error_lineno - 1]).strip()
    if not candidate:
        return text
    try:
        compile(candidate, "<sample>", "exec")
        return candidate
    except SyntaxError:
        return text


def _to_number(x):
    if x is None:
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            return None
        xf = float(x)
        if abs(xf - round(xf)) < 1e-6:
            return int(round(xf))
        return xf
    if isinstance(x, str):
        m = re.search(r"[-+]?\$?\d[\d,]*\.?\d*", x)
        if not m:
            return None
        s = m.group(0).replace(",", "").replace("$", "")
        if s.count(".") == 1:
            f = float(s)
            if abs(f - round(f)) < 1e-6:
                return int(round(f))
            return f
        return int(s)
    return None


def _extract_gold_answer(answer):
    match = re.search(r"####\s*(.+)", answer)
    if match is not None:
        return _to_number(match.group(1))
    return _to_number(answer)


def _extract_text_answer(text: str):
    if not text:
        return None
    patterns = [
        r"(?:final answer|answer|result)\s*(?:is|=|:)\s*([-+]?\$?\d[\d,]*\.?\d*)",
        r"####\s*([-+]?\$?\d[\d,]*\.?\d*)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            return _to_number(matches[-1])
    matches = re.findall(r"[-+]?\$?\d[\d,]*\.?\d*", text)
    if matches:
        return _to_number(matches[-1])
    return None


def _numbers_equal(pred, gold):
    if pred is None or gold is None:
        return False
    if isinstance(pred, float) or isinstance(gold, float):
        return abs(float(pred) - float(gold)) <= 1e-3
    return int(pred) == int(gold)


def evaluate_samples(sample, answer, timeout_s):
    """Run model-generated code; check if its return matches GSM8K gold."""
    code = _extract_code(sample)
    try:
        with _time_limit(timeout_s):
            ns = _safe_exec_no_timer(code)
            fn = ns.get("simple_math_problem", None)
            if fn is None:
                return False
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                with contextlib.redirect_stderr(stderr):
                    out = fn()
    except (_Timeout, Exception):
        return False

    gold = _extract_gold_answer(answer)
    out = _to_number(out)
    if out is None:
        out = _extract_text_answer(stdout.getvalue())
    return _numbers_equal(out, gold)


def executed_answer(sample, timeout_s):
    """Run model-generated code; return the executed number (or None)."""
    code = _extract_code(sample)
    try:
        with _time_limit(timeout_s):
            ns = _safe_exec_no_timer(code)
            fn = ns.get("simple_math_problem", None)
            if fn is None:
                return None
            stdout = io.StringIO()
            stderr = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                with contextlib.redirect_stderr(stderr):
                    out = fn()
    except (_Timeout, Exception):
        return None
    val = _to_number(out)
    if val is None:
        val = _extract_text_answer(stdout.getvalue())
    return val


def majority_correct(responses, answer, timeout_s):
    """Self-consistency: modal executed answer over `responses` vs gold."""
    from collections import Counter
    vals = [executed_answer(r, timeout_s) for r in responses]
    vals = [v for v in vals if v is not None]
    if not vals:
        return False
    pred = Counter(vals).most_common(1)[0][0]
    return _numbers_equal(pred, _extract_gold_answer(answer))
