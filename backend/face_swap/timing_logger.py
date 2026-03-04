"""
Append timing for each endpoint/process to a JSON file as the process completes.
Thread-safe: one lock for read-modify-write. Keeps last N entries to avoid unbounded growth.
"""
import json
import os
import threading
from datetime import datetime, timezone
from typing import Any, Optional

try:
    from config import TIMING_LOG_PATH
except ImportError:
    TIMING_LOG_PATH = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "timing_log.json",
    )

_LOCK = threading.Lock()
MAX_ENTRIES = 5000


def log_timing(process_name: str, duration_sec: float, **extra: Any) -> None:
    """
    Append one timing record to the JSON log file.
    Called at the end of an endpoint or process.
    :param process_name: e.g. "upload_video", "crop_faces_quick", "run_face_swap"
    :param duration_sec: elapsed time in seconds
    :param extra: optional keys (uid, generation_id, num_frames, etc.) stored in the record
    """
    record = {
        "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        "process": process_name,
        "duration_sec": round(duration_sec, 3),
        **{k: v for k, v in extra.items() if v is not None},
    }
    with _LOCK:
        path = TIMING_LOG_PATH
        try:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = []
            if not isinstance(data, list):
                data = []
            data.append(record)
            if len(data) > MAX_ENTRIES:
                data = data[-MAX_ENTRIES:]
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            # Do not break the app if log write fails
            import logging
            logging.getLogger(__name__).warning("timing_log write failed: %s", e)
