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
_TRACE_FILES: set[str] = set()


# 청크/게시글마다(수만 번) 호출되는 작은 함수는 로그를 폭증시키므로 기록하지 않는다.
_SKIP_FUNCTIONS = {
    "<listcomp>", "<dictcomp>", "<setcomp>", "<genexpr>", "<lambda>",
    "clean_chunk_text", "parse_date", "strip_josa", "term_variants",
    "title_match", "has_repeated_sentence",
}


def _is_project_function(filename: str) -> bool:
    """Check a precomputed set; this runs for every Python profile event."""
    return filename in _TRACE_FILES


def _write(line: str) -> None:
    if _LOG_DIR is None or _LOG_FILE is None:
        return
    _LOG_DIR.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with _LOG_FILE.open("a", encoding="utf-8") as log:
            log.write(line + "\n")


def log_timing(message: str) -> None:
    """Write a stage timing to the active per-run log file."""
    line = (
        f"[TIMING] {datetime.now().astimezone().isoformat(timespec='milliseconds')} "
        f"{message}"
    )
    print(line, flush=True)
    try:
        _write(line)
    except OSError as error:
        print(f"시간 로그 저장 실패: {error}", file=sys.stderr, flush=True)


def _profile(frame, event, arg):
    if event not in ("call", "return"):
        return

    filename = frame.f_code.co_filename
    if not _is_project_function(filename):
        return

    function = frame.f_code.co_name
    # Comprehensions can run once per indexed chunk; tracing each one floods
    # the terminal and can make a single search appear stuck.
    if function in _SKIP_FUNCTIONS:
        return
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
    global _ENABLED, _LOG_DIR, _LOG_FILE, _TRACE_FILES
    # Use the caller's app location, not the terminal's current directory.
    caller_file = sys._getframe(1).f_code.co_filename
    try:
        app_file = Path(caller_file).resolve()
        app_dir = app_file.parent
    except (OSError, RuntimeError):
        app_file = Path(caller_file)
        app_dir = Path.cwd()

    # Resolve the small set of files to trace once. Avoid creating Path objects
    # while profiling every call in large third-party imports such as PyTorch.
    _TRACE_FILES = {
        caller_file,
        str(app_file),
        str(app_dir / "app.py"),
        str(app_dir / "app_with_function_timing.py"),
        str(app_dir / "rag_core.py"),
        str(app_dir / "chat_logic.py"),
    }
    _LOG_DIR = app_dir / "times"

    # Streamlit은 질문을 입력할 때도 앱 코드를 다시 실행하므로,
    # 로그 파일명은 프로세스에서 처음 start()가 호출될 때만 정합니다.
    if _LOG_FILE is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        _LOG_FILE = _LOG_DIR / f"function_times_{timestamp}.txt"
        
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
