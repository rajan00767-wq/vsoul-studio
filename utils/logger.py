import logging
import logging.handlers
import sys
from pathlib import Path

# Logs only ever went to stdout -- fine for an attached console, but a
# detached process (Task Scheduler, a supervisor that doesn't redirect
# stdout) loses every line permanently the moment it scrolls or the
# process exits. 10 x 5MB rotating files survive both.
_LOG_DIR = Path("logs")

if sys.platform == "win32":
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        try:
            _LOG_DIR.mkdir(exist_ok=True)
            file_handler = logging.handlers.RotatingFileHandler(
                _LOG_DIR / "app.log",
                maxBytes=5 * 1024 * 1024,
                backupCount=10,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            # A read-only filesystem or permissions issue must not prevent
            # the app from logging to stdout at all.
            pass

        logger.setLevel(logging.INFO)
    return logger
