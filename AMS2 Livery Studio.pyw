"""
AMS2 AI Livery Studio - double-click launcher (no console window).

.pyw files run with pythonw.exe, which has no console. Anything the app would have printed (progress notes,
warnings, errors) goes to a log file instead:
    %APPDATA%\\AMS2 AI Livery Studio\\logs\\studio.log
If something goes wrong you get a message box pointing at that file. Use `python main.py` when you want the
console back (e.g. for debugging).
"""

import datetime
import faulthandler
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.constants import APP_NAME  # noqa: E402  (after the sys.path tweak)

LOG_DIR = Path(os.environ.get("APPDATA", os.path.expanduser("~"))) / APP_NAME / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "studio.log"


def _open_log():
    # keep the previous session's log next to this one, start a fresh file each launch
    try:
        if LOG_FILE.exists():
            LOG_FILE.replace(LOG_DIR / "studio.previous.log")
    except OSError:
        pass
    f = open(LOG_FILE, "w", encoding="utf-8", buffering=1, errors="replace")
    f.write(f"{APP_NAME} - started {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
    return f


_log = _open_log()
if sys.stdout is None:   # pythonw: no console, so print() output goes to the log
    sys.stdout = _log
if sys.stderr is None:
    sys.stderr = _log
faulthandler.enable(file=_log)  # hard crashes (Qt / native code) still leave a trace in the log

_last_box = 0.0


def _show_error(text: str) -> None:
    """Message box for an unexpected error - at most one every 30 s so a repeating error can't flood the screen."""
    global _last_box
    if time.time() - _last_box < 30:
        return
    _last_box = time.time()
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        if QApplication.instance() is None:
            raise RuntimeError("no Qt app yet")
        QMessageBox.critical(None, APP_NAME, f"{text}\n\nDetails were written to:\n{LOG_FILE}")
    except Exception:
        import ctypes  # Qt not up (e.g. startup failed): plain Windows message box

        ctypes.windll.user32.MessageBoxW(None, f"{text}\n\nDetails: {LOG_FILE}", APP_NAME, 0x10)


def _excepthook(exc_type, exc, tb):
    _log.write("\n" + "".join(traceback.format_exception(exc_type, exc, tb)))
    _log.flush()
    _show_error(f"Unexpected error: {exc_type.__name__}: {exc}")


sys.excepthook = _excepthook

# Own taskbar identity, so Windows shows the studio's icon instead of grouping it under Python
try:
    import ctypes

    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SimModding.AMS2AILiveryStudio")
except Exception:
    pass

try:
    import main

    main.main()
except SystemExit:
    raise
except Exception as e:  # startup failed before the window appeared
    _excepthook(type(e), e, e.__traceback__)
    sys.exit(1)
