"""Internal routes for system-to-system communication — no auth, localhost only."""

import hmac
import json
import re

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ValidationError

from src.api.config import settings
from src.data.db.services.notification_service import NotificationService
from src.data.db.services.telegram_service import telegram_service
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

router = APIRouter(prefix="/internal", tags=["internal"])

_LOCALHOST = {"127.0.0.1", "::1"}
_TOKEN_HEADER = "X-Internal-Token"

# Vector's `final_shape` transform already prefixes alert.text with "[type/source] "
# (see docs/monitoring-setup.md). Strip that off before re-wrapping in "[Monitoring/...]"
# below, otherwise the source shows up twice, e.g.
# "[Monitoring/session-1.scope] [systemd/session-1.scope] Read error ...".
_SOURCE_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")

# Same keywords Vector's `errors_only` filter matches on (docs/monitoring-setup.md).
_ERROR_KEYWORD_RE = re.compile(r"(?i)(error|exception|critical|traceback|fatal)")

# Python-logging line at a non-alerting level, e.g. "2026-11-27 01:09:23,982 INFO name: ...".
_LOW_LEVEL_LINE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}[,.\d]*\s+(DEBUG|INFO)\b")

# Zero-count summaries such as "0 error(s)", "0 errors", "0 exceptions".
_ZERO_COUNT_RE = re.compile(r"(?i)\b0\s+(errors?|error\(s\)|exceptions?|exception\(s\)|fatals?)")

# Harmless lines that contain an error keyword. Keep each pattern specific to one known message.
#   - syslogin_perform_logout: sshd could not write the utmp logout record when an SSH session
#     closed; the session itself ended normally.
_KNOWN_HARMLESS_RE = re.compile(r"syslogin_perform_logout: logout\(\) returned an error")


def _is_noise(text: str) -> bool:
    """
    Tell whether a forwarded log line only looked like an error to Vector's keyword filter.

    Vector keeps any line containing "error" etc., so INFO progress lines such as
    "... 37 request(s), 364 phrase(s) stored, 0 error(s)" were raised as alerts.
    Known harmless messages (_KNOWN_HARMLESS_RE) are dropped as well.

    Args:
        text: Alert text as sent by Vector (may carry a "[type/source] " prefix).

    Returns:
        True if the line should be dropped instead of alerted on.
    """
    line = _SOURCE_PREFIX_RE.sub("", text.splitlines()[0] if text else "", count=1)
    if _LOW_LEVEL_LINE_RE.match(line) or _KNOWN_HARMLESS_RE.search(line):
        return True
    return not _ERROR_KEYWORD_RE.search(_ZERO_COUNT_RE.sub("", line))


def _check_internal_access(request: Request) -> None:
    """Verify request is from localhost and carries the correct shared secret."""
    if not request.client or request.client.host not in _LOCALHOST:
        raise HTTPException(status_code=403, detail="Forbidden")
    if settings.internal_api_token:
        incoming = request.headers.get(_TOKEN_HEADER, "")
        if not hmac.compare_digest(incoming, settings.internal_api_token):
            raise HTTPException(status_code=403, detail="Forbidden")


class LogAlertRequest(BaseModel):
    text: str
    source: str


def _parse_alerts(raw: bytes) -> list[LogAlertRequest]:
    """
    Parse a Vector HTTP sink request body into alerts.

    Accepts a JSON array, a single JSON object, or newline-delimited JSON objects, so no
    event is lost whatever framing and batch size the sink uses. Invalid events are skipped
    with a warning as long as the request holds at least one valid event.

    Args:
        raw: Request body.

    Returns:
        The valid alerts, in the order they were sent. Empty only for an empty array.

    Raises:
        HTTPException: 422 if the body is not JSON or holds no valid event.
    """
    try:
        text = raw.decode()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
            if not data:
                raise
    except ValueError as e:  # JSONDecodeError and UnicodeDecodeError
        raise HTTPException(status_code=422, detail=f"Invalid JSON: {e}") from e

    events = data if isinstance(data, list) else [data]
    alerts: list[LogAlertRequest] = []
    last_error: ValidationError | None = None
    for event in events:
        try:
            alerts.append(LogAlertRequest.model_validate(event))
        except ValidationError as e:
            last_error = e
            _logger.warning("Skipped invalid log alert event: %s", e)

    if last_error is not None and not alerts:
        raise HTTPException(status_code=422, detail=str(last_error)) from last_error
    return alerts


def _build_subject(alert: LogAlertRequest) -> str:
    """
    Build a subject showing the source and the start of the error line.

    alert.text comes from Vector as "[systemd/service] ERROR: ..."; that leading tag is
    stripped so it isn't shown twice alongside our own "[Monitoring/source]".

    Args:
        alert: The alert to describe.

    Returns:
        Subject line for the notification.
    """
    first_line = alert.text.splitlines()[0] if alert.text else alert.source
    first_line = _SOURCE_PREFIX_RE.sub("", first_line, count=1)
    return f"[Monitoring/{alert.source}] {first_line[:120]}"


@router.post("/log-alert", include_in_schema=False)
async def receive_log_alert(request: Request) -> dict:
    """Receive log error alerts from Vector. Restricted to localhost + shared secret."""
    _check_internal_access(request)

    received = _parse_alerts(await request.body())
    if not received:
        return {"ok": True}

    alerts = []
    for alert in received:
        if _is_noise(alert.text):
            _logger.debug("Dropped non-error log alert: source=%s", alert.source)
        else:
            alerts.append(alert)
    if not alerts:
        return {"ok": True, "dropped": "noise"}

    # Only admins with a linked Telegram identity can receive this — channels is
    # hardcoded to ["telegram"] below, and a role='admin' row with no Telegram
    # identity (e.g. a local-only admin account) has nowhere to deliver to.
    admin_ids = telegram_service.get_admin_user_ids()

    if not admin_ids:
        _logger.warning("No Telegram-linked admin users found — %d log alert(s) not delivered: %s", len(alerts), alerts[0].source)
        return {"ok": True, "warning": "no admin users found"}

    svc = NotificationService()
    for alert in alerts:
        subject = _build_subject(alert)
        for admin_id in admin_ids:
            svc.create_message(
                {
                    "message_type": "system_alert",
                    "channels": ["telegram"],
                    "recipient_id": admin_id,
                    "content": {"title": subject, "message": alert.text, "source": alert.source},
                    "priority": "HIGH",
                }
            )
        _logger.info("Log alert queued for %d admin(s): source=%s", len(admin_ids), alert.source)
    return {"ok": True}
