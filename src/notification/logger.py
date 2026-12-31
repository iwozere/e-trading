"""
Provides logging utilities for the trading system, including console and file logging.

This module sets up application-wide logging configuration and exposes a logger for use throughout the project.

Supports multiprocessing-safe logging through QueueHandler and QueueListener.

IMPORT-TIME SIDE EFFECTS
------------------------
Importing this module (or any module that calls ``setup_logger``) has the following
side effects that run **once at first import**, before any user code executes:

1. ``logs/log/`` directory is created (``log_dir.mkdir(parents=True, exist_ok=True)``).
2. ``logging.config.dictConfig(LOG_CONFIG)`` is called, which reconfigures the
   Python root logger and all named loggers globally for the current process.
3. In child/spawned processes the log filenames are suffixed with the child PID
   to avoid cross-process file-handle contention.

Re-entrancy guard: ``logging.config.dictConfig`` is idempotent for the same config
dict, but importing this module in a spawned process will re-run the config block
with the child's PID suffix.  This is intentional.  Do NOT import this module from
``__init__.py`` files of packages that are also imported by spawned workers unless
the PID-suffix behaviour is acceptable.
"""

import atexit
import logging
import sys
import threading
from contextvars import ContextVar
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from multiprocessing import Manager, Queue
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    # Use insert(0) to prioritize project modules, but only if not already present.
    sys.path.insert(0, str(PROJECT_ROOT))

import logging.config

# Ensure log directory exists relative to project root
log_dir = PROJECT_ROOT / "logs" / "log"
log_dir.mkdir(parents=True, exist_ok=True)

# Constants for log file configuration
MAX_BYTES = 50 * 1024 * 1024  # 50MB (Reduced from 500MB for P2.2)
BACKUP_COUNT = 10  # Keep 10 backup files (Reduced from 99 for P2.2)

# Context variable to track the current logging context
_logging_context: ContextVar[str | None] = ContextVar("logging_context", default=None)

import re


class SensitiveDataFilter(logging.Filter):
    """
    Filter to mask sensitive data like API keys and tokens in log messages.

    This is a defense-in-depth backstop only — it cannot catch all forms of
    secret leakage (nested JSON, custom encoding, structured payloads).  The
    primary defence is keeping secrets/PII out of log arguments at the call site.
    """

    SENSITIVE_KEYS = [
        "apikey",
        "api_key",
        "token",
        "secret",
        "api-key",
        "app_key",
        "app_secret",
        "password",
        "passwd",
        "authorization",
        "access_token",
        "refresh_token",
    ]

    # Regex to match key=value patterns in URLs or strings
    # Matches: key=value, key:value, "key":"value", 'key':'value'
    # Supports various delimiters: &, ?, ", ', or space
    MASK_PATTERN = re.compile(rf'({"|".join(SENSITIVE_KEYS)})[=:]\s*(["\']?)([a-zA-Z0-9.\-_/+]{{4,}})\2', re.IGNORECASE)

    # Match HTTP Authorization header values: "Bearer <token>" or "Basic <credentials>"
    # Handles base64 characters (+, /, =) that the key=value pattern misses.
    BEARER_PATTERN = re.compile(r"\b(Bearer|Basic|Token)\s+([A-Za-z0-9+/=._\-]{8,})", re.IGNORECASE)

    # Short query-string names that carry a secret: IBKR Flex sends its token as "t", Google APIs use "key".
    # Only matched right after "?" or "&", because the bare names are too common in ordinary text.
    URL_PARAM_PATTERN = re.compile(r"([?&](?:t|key)=)[^&\s\"'<>)]+", re.IGNORECASE)

    def filter(self, record):
        if isinstance(record.msg, str):
            record.msg = self._mask_sensitive_data(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {
                    k: self._mask_sensitive_data(v) if isinstance(v, str) else v for k, v in record.args.items()
                }
            else:
                record.args = tuple(self._mask_sensitive_data(v) if isinstance(v, str) else v for v in record.args)
        # Also mask the fully-rendered message to catch pre-formatted strings
        # (e.g. urllib3 passes the full URL with apikey as a single arg)
        try:
            rendered = record.getMessage()
            masked = self._mask_sensitive_data(rendered)
            if masked != rendered:
                record.msg = masked
                record.args = None
        except Exception:
            pass
        # Mask exception tracebacks too. logging.Formatter appends exc_info's
        # formatted text (which embeds str(exception) — e.g. a requests.HTTPError
        # whose message is "... for url: <url-with-api_key-in-query-string>")
        # *after* filters have already run and *without* re-checking them, so
        # the masking above never touches it. Pre-render and mask it here into
        # record.exc_text — Formatter.format() only calls formatException() when
        # exc_text is still falsy, so a pre-populated value short-circuits it.
        if record.exc_info:
            try:
                exc_text = logging.Formatter().formatException(record.exc_info)
                record.exc_text = self._mask_sensitive_data(exc_text)
            except Exception:
                pass
        stack_info = getattr(record, "stack_info", None)
        if isinstance(stack_info, str):
            try:
                record.stack_info = self._mask_sensitive_data(stack_info)
            except Exception:
                pass
        return True

    def _mask_sensitive_data(self, text: str) -> str:
        """Replace sensitive values with [MASKED]."""

        def mask_match(match):
            key = match.group(1)
            quote = match.group(2)
            value = match.group(3)
            if len(value) <= 6:
                return f"{key}={quote}[MASKED]{quote}"
            return f"{key}={quote}{value[:2]}...[MASKED]{quote}"

        def mask_bearer(match):
            scheme = match.group(1)
            return f"{scheme} [MASKED]"

        text = self.MASK_PATTERN.sub(mask_match, text)
        text = self.BEARER_PATTERN.sub(mask_bearer, text)
        text = self.URL_PARAM_PATTERN.sub(r"\1[MASKED]", text)
        return text


####################################################################
# Simple logger, which logs to console
####################################################################
def print_log(msg: str):
    """Log a plain message at INFO level using the module logger."""
    logging.getLogger(__name__).info(msg)


####################################################################
# This is the logger that will be used in the application.
# Example usage:
# from src.notification.logger import setup_logger
# _logger = setup_logger(__name__)
####################################################################
LOG_CONFIG: Dict[str, Any] = {
    "version": 1,
    "formatters": {
        "detailed": {
            "format": "%(asctime)s - [PID %(process)d] - %(levelname)s - %(filename)s - %(funcName)s - %(lineno)d - %(message)s"
        },
        "standard": {"format": "%(asctime)s - [PID %(process)d] - %(levelname)s - %(message)s"},
    },
    "filters": {"mask_sensitive": {"()": SensitiveDataFilter}},
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "standard",  # Less verbose for console
            "filters": ["mask_sensitive"],
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(PROJECT_ROOT / "logs" / "log" / "app.log"),
            "maxBytes": MAX_BYTES,
            "backupCount": BACKUP_COUNT,
            "level": "DEBUG",
            "formatter": "detailed",
            "filters": ["mask_sensitive"],
        },
        "trade_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(PROJECT_ROOT / "logs" / "log" / "trades.log"),
            "maxBytes": MAX_BYTES,
            "backupCount": BACKUP_COUNT,
            "level": "DEBUG",
            "formatter": "detailed",
            "filters": ["mask_sensitive"],
        },
        "order_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(PROJECT_ROOT / "logs" / "log" / "orders.log"),
            "maxBytes": MAX_BYTES,
            "backupCount": BACKUP_COUNT,
            "level": "DEBUG",
            "formatter": "detailed",
            "filters": ["mask_sensitive"],
        },
        "telegram_screener_bot_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(PROJECT_ROOT / "logs" / "log" / "telegram_screener_bot.log"),
            "maxBytes": MAX_BYTES,
            "backupCount": BACKUP_COUNT,
            "level": "DEBUG",
            "formatter": "detailed",
            "filters": ["mask_sensitive"],
        },
        "telegram_background_services_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(PROJECT_ROOT / "logs" / "log" / "telegram_background_services.log"),
            "maxBytes": MAX_BYTES,
            "backupCount": BACKUP_COUNT,
            "level": "DEBUG",
            "formatter": "detailed",
            "filters": ["mask_sensitive"],
        },
        "telegram_alert_monitor_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(PROJECT_ROOT / "logs" / "log" / "telegram_alert_monitor.log"),
            "maxBytes": MAX_BYTES,
            "backupCount": BACKUP_COUNT,
            "level": "DEBUG",
            "formatter": "detailed",
            "filters": ["mask_sensitive"],
        },
        "telegram_schedule_processor_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(PROJECT_ROOT / "logs" / "log" / "telegram_schedule_processor.log"),
            "maxBytes": MAX_BYTES,
            "backupCount": BACKUP_COUNT,
            "level": "DEBUG",
            "formatter": "detailed",
            "filters": ["mask_sensitive"],
        },
        "error_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(PROJECT_ROOT / "logs" / "log" / "app_errors.log"),
            "maxBytes": MAX_BYTES,
            "backupCount": BACKUP_COUNT,
            "level": "ERROR",
            "formatter": "detailed",
            "filters": ["mask_sensitive"],
        },
    },
    "loggers": {
        "matplotlib": {
            "level": "WARNING",
            "handlers": ["console"],
            "propagate": False,
        },
        "live_trader": {
            "handlers": ["console", "file"],
            "level": "DEBUG",
            "propagate": False,
        },
        "telegram_screener_bot": {
            "handlers": ["console", "telegram_screener_bot_file"],
            "level": "DEBUG",
            "propagate": False,
        },
        "telegram_background_services": {
            "handlers": ["console", "telegram_background_services_file"],
            "level": "DEBUG",
            "propagate": False,
        },
        "telegram_alert_monitor": {
            "handlers": ["console", "telegram_alert_monitor_file"],
            "level": "DEBUG",
            "propagate": False,
        },
        "telegram_schedule_processor": {
            "handlers": ["console", "telegram_schedule_processor_file"],
            "level": "DEBUG",
            "propagate": False,
        },
        # Add notification manager with context awareness
        "src.notification.async_notification_manager": {
            "handlers": ["console"],  # Will be dynamically configured
            "level": "DEBUG",
            "propagate": True,  # Allow propagation to parent loggers
        },
        # Trading-specific loggers
        "orders": {
            "handlers": ["console", "order_file"],
            "level": "INFO",
            "propagate": False,
        },
        "trades": {
            "handlers": ["console", "trade_file"],
            "level": "INFO",
            "propagate": False,
        },
    },
    # error_file must be attached somewhere: dictConfig opens the file of every configured handler, and an unused
    # handler is garbage-collected at once with its file still open (ResourceWarning, app_errors.log never written).
    "root": {"handlers": ["console", "file", "error_file"], "level": "DEBUG"},
}

# --- PATCH LOG_CONFIG for UTF-8 encoding, env-driven log levels, and child-process filenames ---
# Determine if we are in a main process or a fork/spawn child
import multiprocessing
import os

# Respect LOG_LEVEL env var; default to INFO so production is not DEBUG by default.
# Individual handlers that are intentionally stricter (e.g. error_file at ERROR) are
# left unchanged — only handlers/loggers currently set to DEBUG are adjusted.
_LOG_LEVEL_NAME: str = os.environ.get("LOG_LEVEL", "INFO").upper()
if not hasattr(logging, _LOG_LEVEL_NAME):
    _LOG_LEVEL_NAME = "INFO"

# Robust check for main process
# On Windows/spawn, parent_process() is None only for the true root process
# But sometimes frameworks mangle this. Let's check the name too.
try:
    _current = multiprocessing.current_process()
    _is_main_process = _current.name == "MainProcess"

    # Double check with parent process if available (Python 3.8+)
    if hasattr(multiprocessing, "parent_process"):
        _parent = multiprocessing.parent_process()
        if _parent is not None:
            _is_main_process = False

    # Check if we are imported as __main__ vs module? No, logger is imported.
except Exception:
    _is_main_process = True


# These keys are not accepted by logging.NullHandler
INVALID_NULL_HANDLER_KEYS = ["filename", "maxBytes", "backupCount", "encoding", "delay"]

for handler_name in LOG_CONFIG["handlers"]:
    handler_config = LOG_CONFIG["handlers"][handler_name]

    # Ensure encoding is UTF-8 for all file handlers
    if "filename" in handler_config:
        handler_config["encoding"] = "utf-8"

        # If we are in a child process, append PID to filename to avoid locking/rollover issues
        if not _is_main_process:
            import os

            base_filename = handler_config["filename"]
            # Check if it already has a PID (avoid double appending if re-imported)
            pid_suffix = f".{os.getpid()}"
            if not base_filename.endswith(pid_suffix):
                new_filename = f"{base_filename}{pid_suffix}"
                handler_config["filename"] = new_filename


# Promote DEBUG → _LOG_LEVEL_NAME for every handler and logger that was DEBUG.
# Error-only handlers (level "ERROR") and named loggers already at INFO+ are untouched.
for _hcfg in LOG_CONFIG["handlers"].values():
    if _hcfg.get("level") == "DEBUG":
        _hcfg["level"] = _LOG_LEVEL_NAME

for _lcfg in LOG_CONFIG.get("loggers", {}).values():
    if _lcfg.get("level") == "DEBUG":
        _lcfg["level"] = _LOG_LEVEL_NAME

if LOG_CONFIG.get("root", {}).get("level") == "DEBUG":
    LOG_CONFIG["root"]["level"] = _LOG_LEVEL_NAME

logging.config.dictConfig(LOG_CONFIG)
_logger = logging.getLogger(__name__)

# Global queue listener for multiprocessing-safe logging
_queue_listener = None
_log_queue = None
_manager = None
_listener_lock = threading.Lock()


def _create_file_handlers(pid_suffix: str = ""):
    """
    Create all file handlers for multiprocessing-safe logging.

    Args:
        pid_suffix: Optional suffix to append to filenames (e.g., ".1234")

    Returns:
        list: List of configured file handlers
    """
    handlers = []

    def get_log_path(name: str) -> str:
        base_path = str(PROJECT_ROOT / "logs" / "log" / name)
        if pid_suffix:
            return f"{base_path}.{pid_suffix}"
        return base_path

    _level = getattr(logging, _LOG_LEVEL_NAME, logging.INFO)
    _mask_filter = SensitiveDataFilter()

    # Create file handler for main app log
    file_handler = RotatingFileHandler(
        get_log_path("app.log"), maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    file_handler.setLevel(_level)
    file_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - [PID %(process)d] - %(levelname)s - %(filename)s - %(funcName)s - %(lineno)d - %(message)s"
        )
    )
    file_handler.addFilter(_mask_filter)
    handlers.append(file_handler)

    # Create trade log handler
    trade_handler = RotatingFileHandler(
        get_log_path("trades.log"), maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    trade_handler.setLevel(_level)
    trade_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - [PID %(process)d] - %(levelname)s - %(filename)s - %(funcName)s - %(lineno)d - %(message)s"
        )
    )
    trade_handler.addFilter(_mask_filter)
    handlers.append(trade_handler)

    # Create order log handler
    order_handler = RotatingFileHandler(
        get_log_path("orders.log"), maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    order_handler.setLevel(_level)
    order_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - [PID %(process)d] - %(levelname)s - %(filename)s - %(funcName)s - %(lineno)d - %(message)s"
        )
    )
    order_handler.addFilter(_mask_filter)
    handlers.append(order_handler)

    # Create error log handler
    error_handler = RotatingFileHandler(
        get_log_path("app_errors.log"), maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8"
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - [PID %(process)d] - %(levelname)s - %(filename)s - %(funcName)s - %(lineno)d - %(message)s"
        )
    )
    error_handler.addFilter(_mask_filter)
    handlers.append(error_handler)

    return handlers


def setup_multiprocessing_logging():
    """
    Set up multiprocessing-safe logging using QueueHandler and QueueListener.

    This should be called ONCE in the main process before spawning workers.
    Worker processes will automatically use QueueHandler to send logs to the main process.

    Returns:
        Queue: The log queue that worker processes should use
    """
    global _queue_listener, _log_queue, _manager

    with _listener_lock:
        if _queue_listener is not None:
            # Already set up
            return _log_queue

        # Create a manager and a queue for log messages
        if _manager is None:
            _manager = Manager()
        _log_queue = _manager.Queue(-1)

        # Create file handlers
        file_handlers = _create_file_handlers()

        # Create console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, _LOG_LEVEL_NAME, logging.INFO))
        console_handler.setFormatter(logging.Formatter("%(asctime)s - [PID %(process)d] - %(levelname)s - %(message)s"))

        # Combine all handlers
        all_handlers = [console_handler] + file_handlers

        # Create and start the queue listener
        _queue_listener = QueueListener(_log_queue, *all_handlers, respect_handler_level=True)
        _queue_listener.start()

        # Register cleanup function
        atexit.register(shutdown_multiprocessing_logging)

        _logger.info("Multiprocessing-safe logging initialized")

        return _log_queue


def shutdown_multiprocessing_logging():
    """
    Shut down the queue listener and manager.

    This is automatically called at exit via atexit.register().
    """
    global _queue_listener, _manager

    with _listener_lock:
        if _queue_listener is not None:
            _queue_listener.stop()
            _queue_listener = None

        if _manager is not None:
            _manager.shutdown()
            _manager = None

        _logger.info("Multiprocessing-safe logging shut down")


def get_multiprocessing_logger(name: str, level: int = logging.DEBUG, external_queue: Optional[Queue] = None) -> logging.Logger:
    """
    Get a logger configured for multiprocessing.

    Args:
        name: Logger name
        level: Logging level
        external_queue: Optional shared queue to use (crucial for joblib workers)

    Returns:
        logging.Logger: Configured logger
    """
    global _log_queue

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Use external queue if provided, otherwise fallback to global
    queue_to_use = external_queue or _log_queue

    # Remove existing handlers to avoid duplicates/collisions
    logger.handlers.clear()

    # Add queue handler if we have a queue
    if queue_to_use is not None:
        queue_handler = QueueHandler(queue_to_use)
        queue_handler.setLevel(level)
        logger.addHandler(queue_handler)

        if not _is_main_process:
            # CHILD PROCESS: Also add local file handlers with PID suffix to avoid rollover lock issues
            # This ensures logs go to the central queue (via main) AND to a local PID-dedicated file.
            pass

        logger.propagate = False
    else:
        # Fallback to local config
        pass

    # For child processes, automatically add PID-suffixed file handlers to the root
    if not _is_main_process:
        root = logging.getLogger()
        # Only add if not already present
        has_pid_handler = any(
            isinstance(h, RotatingFileHandler) and str(os.getpid()) in h.baseFilename for h in root.handlers
        )

        if not has_pid_handler:
            # Add PID-suffixed file handlers to root so all loggers benefit
            child_handlers = _create_file_handlers(pid_suffix=str(os.getpid()))
            for h in child_handlers:
                root.addHandler(h)

    return logger


def _ancestor_file_handler_names(logger: logging.Logger) -> set[str]:
    """
    Collect file paths of RotatingFileHandlers that a logger's records already reach via propagation.

    Args:
        logger: Logger whose ancestor chain to inspect (the logger's own handlers are excluded).

    Returns:
        Set of handler baseFilename values found on propagating ancestors.
    """
    names: set[str] = set()
    current: logging.Logger = logger
    while current.propagate and isinstance(current.parent, logging.Logger):
        current = current.parent
        names.update(h.baseFilename for h in current.handlers if isinstance(h, RotatingFileHandler))
    return names


class ContextAwareLogger:
    """
    A logger that can inherit logging context from its parent.
    This allows child modules to log to the same file as their calling module.
    """

    def __init__(self, name: str, parent_logger_name: Optional[str] = None):
        self.name = name
        self.parent_logger_name = parent_logger_name
        self.logger = logging.getLogger(name)

        # If we have a parent logger, inherit its file handlers
        if parent_logger_name:
            self._inherit_parent_handlers(parent_logger_name)

    def _inherit_parent_handlers(self, parent_name: str):
        """Share (not clone) RotatingFileHandler instances from parent logger.

        Cloning a RotatingFileHandler to the same file path creates two independent
        rotation states that race on rotation — this method avoids that by adding
        the existing handler object directly so both loggers share one instance.
        """
        parent_logger = logging.getLogger(parent_name)
        existing_filenames = {h.baseFilename for h in self.logger.handlers if isinstance(h, RotatingFileHandler)}
        # A handler already on an ancestor (e.g. the module logger for a
        # f"{__name__}.ClassName" logger) is reached via propagation; adding it here
        # too would write every record twice.
        existing_filenames |= _ancestor_file_handler_names(self.logger)
        for handler in parent_logger.handlers:
            if isinstance(handler, RotatingFileHandler):
                if handler.baseFilename not in existing_filenames:
                    self.logger.addHandler(handler)
                    existing_filenames.add(handler.baseFilename)

    def debug(self, msg, *args, **kwargs):
        self.logger.debug(msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        self.logger.info(msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        self.logger.warning(msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        self.logger.error(msg, *args, **kwargs)

    def exception(self, msg, *args, **kwargs):
        self.logger.exception(msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs):
        self.logger.critical(msg, *args, **kwargs)


def _apply_context_to_existing_logger(logger_name: str, context_name: str):
    """
    Apply context to an existing logger that was already created.
    This is useful for loggers created at import time.

    Handler instances are shared rather than cloned to avoid independent rotation
    state on the same file (which causes a race on log rotation).
    """
    logger = logging.getLogger(logger_name)
    context_logger = logging.getLogger(context_name)

    existing_filenames = {h.baseFilename for h in logger.handlers if isinstance(h, RotatingFileHandler)}
    for handler in context_logger.handlers:
        if isinstance(handler, RotatingFileHandler):
            if handler.baseFilename not in existing_filenames:
                logger.addHandler(handler)
                existing_filenames.add(handler.baseFilename)


def set_logging_context(context_name: str):
    """
    Set the current logging context.
    This allows child modules to inherit the logging context.

    Args:
        context_name: The name of the logging context (e.g., 'telegram_screener_bot')
    """
    _logging_context.set(context_name)

    # Apply context to existing notification loggers
    _apply_context_to_existing_logger("src.notification.async_notification_manager", context_name)


def get_logging_context() -> str | None:
    """Get the current logging context"""
    return _logging_context.get()


def setup_logger(
    name: str,
    log_file: Optional[str] = None,
    level: int = logging.DEBUG,
    inherit_from: Optional[str] = None,
    use_multiprocessing: bool = False,
    **kwargs,
) -> logging.Logger:
    """
    Set up the logger with custom configuration.

    Args:
        name (str): Name of the logger.
        log_file (str, optional): Path to the log file. If None, uses default handlers.
        level (int, optional): Logging level. Defaults to logging.DEBUG.
        inherit_from (str, optional): Parent logger name to inherit handlers from.
        use_multiprocessing (bool, optional): If True, use multiprocessing-safe logging.
                                             This should be True for code that runs in
                                             worker processes (e.g., Optuna trials).

    Returns:
        logging.Logger: Configured logger instance.
    """
    # If multiprocessing mode is requested, use queue-based logging
    if use_multiprocessing:
        # Check if we have an external queue in kwargs (hacky but works for joblib passing)
        external_queue = kwargs.get("external_queue")
        return get_multiprocessing_logger(name, level, external_queue=external_queue)
    # Check if we should inherit from a parent logger
    if inherit_from:
        return ContextAwareLogger(name, inherit_from).logger

    # Check if we have a logging context set
    context = get_logging_context()
    if context:
        # Inherit from the context logger for notification modules
        if name.startswith("src.notification."):
            return ContextAwareLogger(name, context).logger

    # Standard logger setup
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Only add custom handlers if logger has no handlers and log_file is specified
    if not logger.hasHandlers() and log_file:
        # Ensure the log directory exists
        log_dir = Path(log_file).resolve().parent
        if log_dir and not log_dir.exists():
            log_dir.mkdir(parents=True, exist_ok=True)

        # Create file handler with UTF-8 encoding
        file_handler = RotatingFileHandler(log_file, maxBytes=MAX_BYTES, backupCount=BACKUP_COUNT, encoding="utf-8")
        file_handler.setLevel(level)
        file_formatter = logging.Formatter(
            "%(asctime)s - [PID %(process)d] - %(levelname)s - %(filename)s - %(funcName)s - %(lineno)d - %(message)s"
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    # Ensure all existing StreamHandlers (console) use UTF-8 if possible
    for handler in logger.handlers:
        if isinstance(handler, logging.StreamHandler):
            stream = getattr(handler, "stream", None)
            if stream and hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8")
                except Exception:
                    pass

    return logger


def setup_context_logger(name: str, context_name: str, level: int = logging.DEBUG) -> logging.Logger:
    """
    Set up a logger that inherits from a specific context.

    Args:
        name (str): Name of the logger.
        context_name (str): Name of the context logger to inherit from.
        level (int, optional): Logging level. Defaults to logging.DEBUG.

    Returns:
        logging.Logger: Configured logger instance.
    """
    return setup_logger(name, inherit_from=context_name, level=level)
