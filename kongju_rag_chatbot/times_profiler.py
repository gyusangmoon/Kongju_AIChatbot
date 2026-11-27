"""Log start/end times for Python functions in this project.

Add ``from times_profiler import start`` and ``start()`` near the top of the
Streamlit app (after imports). Logs are appended to ``times/function_times.txt``.
"""

from __future__ import annotations

import sys
import threading
import time
from datetime import datetime
from pathlib import Path


_LOG_DIR: Path | None = None
_LOG_FILE: Path | None = None
_LOCAL = threading.local()
_LOCK = threading.Lock()
_ENABLED = False


def _is_project_function(filename: str) -> bool:
    """Only trace the Streamlit app and its RAG module."""
    try:
        name = Path(filename).name.lower()
    except (OSError, TypeError):
        return False
    return name in {"app.py", "app_with_function_timing.py", "rag_core.py"}


def _write(line: str) -> None:
    if _LOG_DIR is None or _LOG_FILE is None:
        return
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with _LOG_FILE.open("a", encoding="utf-8") as log:
            log.write(line + "\n")


def _profile(frame, event, arg):
    if event not in ("call", "return"):
        return

    filename = frame.f_code.co_filename
    if not _is_project_function(filename):
        return

    function = frame.f_code.co_name
    key = id(frame)
    active = getattr(_LOCAL, "active", None)
    if active is None:
        active = _LOCAL.active = {}

    if event == "call":
        started = time.perf_counter()
        active[key] = (started, filename, frame.f_code.co_firstlineno)
        line = (
            f"START {datetime.now().astimezone().isoformat(timespec='milliseconds')} "
            f"{function} ({filename}:{frame.f_code.co_firstlineno})"
        )
    else:
        info = active.pop(key, None)
        if info is None:
            return
        started, filename, first_line = info
        elapsed = time.perf_counter() - started
        line = (
            f"END   {datetime.now().astimezone().isoformat(timespec='milliseconds')} "
            f"{function} ({filename}:{first_line}) duration={elapsed:.6f}s"
        )

    print(line, flush=True)
    try:
        _write(line)
    except OSError as error:
        # Logging failures should not prevent the Streamlit app from running.
        print(f"함수 시간 로그 저장 실패: {error}", file=sys.stderr, flush=True)


def start() -> None:
    """Trace app.py/rag_core.py functions to a times folder beside the app."""
    global _ENABLED, _LOG_DIR, _LOG_FILE
    # Use the caller's app location, not the terminal's current directory.
    caller_file = sys._getframe(1).f_code.co_filename
    try:
        app_dir = Path(caller_file).resolve().parent
    except (OSError, RuntimeError):
        app_dir = Path.cwd()
    _LOG_DIR = app_dir / "times"
    _LOG_FILE = _LOG_DIR / "function_times.txt"
    _ENABLED = True
    _write(f"\n=== PROFILER START {datetime.now().astimezone().isoformat(timespec='seconds')} ===")
    # Streamlit reruns the script and may use a different ScriptRunner thread.
    # Install the profiler for this thread on every rerun, even if this module
    # was imported earlier and its _ENABLED flag is already True.
    sys.setprofile(_profile)
    threading.setprofile(_profile)


def stop() -> None:
    """Stop tracing in the current thread."""
    global _ENABLED
    sys.setprofile(None)
    _ENABLED = False
    _write(f"=== PROFILER STOP {datetime.now().astimezone().isoformat(timespec='seconds')} ===")
