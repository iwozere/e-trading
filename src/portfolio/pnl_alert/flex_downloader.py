"""
IBKR Flex Web Service downloader.

Pulls the "Open Positions" Flex Query report from IBKR's Flex Web Service
(the 2-step SendRequest / GetStatement REST API) and saves it to disk, so
``ibkr_xml_loader`` always has a same-day export to read instead of a stale
manually-exported file.
"""

import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import requests

from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

_SEND_REQUEST_URL = "https://ndcdyn.interactivebrokers.com/AccountManagement/FlexWebService/SendRequest"
_FLEX_VERSION = "3"
_POLL_INTERVAL_SECONDS = 5
_POLL_MAX_ATTEMPTS = 10  # ~50s total; IBKR statements are usually ready within a few seconds
_REQUEST_TIMEOUT_SECONDS = 30
_NETWORK_RETRY_DELAYS_SECONDS = (10, 30, 60)  # the Pi's DNS/route dropouts seen in December 2026 were short
# For the whole download: the scheduler stops the job after 300 s, and it still has to run on the last saved file.
_NETWORK_RETRY_BUDGET_SECONDS = 120
_STATEMENT_IN_PROGRESS_ERROR_CODE = "1019"
TOKEN_EXPIRED_ERROR_CODE = "1012"
TOKEN_EXPIRED_TITLE = "IBKR Flex token expired — renew in Client Portal"
_DEFAULT_ALERT_CHANNELS = ("telegram", "email")

_FILE_STEM = "Open_Positions"


MessageCreator = Callable[[Dict[str, Any]], Any]


class FlexQueryError(RuntimeError):
    """Raised when IBKR's Flex Web Service returns a non-recoverable error."""


class FlexTokenExpiredError(FlexQueryError):
    """Raised when IBKR rejects the Flex Web Service token as expired (error 1012)."""


def _flex_error(step: str, error_code: str, error_message: str) -> FlexQueryError:
    """
    Build the exception for an IBKR error response.

    Args:
        step: Which call failed ("SendRequest" or "GetStatement").
        error_code: IBKR ErrorCode.
        error_message: IBKR ErrorMessage.

    Returns:
        `FlexTokenExpiredError` for error 1012, otherwise `FlexQueryError`.
    """
    error_cls = FlexTokenExpiredError if error_code == TOKEN_EXPIRED_ERROR_CODE else FlexQueryError
    return error_cls(f"{step} failed ({error_code}): {error_message}")


def _get_with_retry(url: str, params: Dict[str, str], retry_until: float) -> requests.Response:
    """
    GET a Flex Web Service URL, retrying network errors, timeouts and HTTP 5xx.

    Args:
        url: Address to call.
        params: Query parameters (they include the token, so they are never logged).
        retry_until: `time.monotonic()` value after which no new attempt starts.

    Returns:
        The successful response.

    Raises:
        requests.RequestException: If the last attempt fails, or on any other HTTP error.
    """
    for delay in (*_NETWORK_RETRY_DELAYS_SECONDS, None):
        try:
            resp = requests.get(url, params=params, timeout=_REQUEST_TIMEOUT_SECONDS)
            resp.raise_for_status()
            return resp
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
            status = exc.response.status_code if exc.response is not None else None
            if (status is not None and status < 500) or delay is None or time.monotonic() + delay > retry_until:
                raise
            _logger.warning("Flex Web Service call failed (%s), next try in %d s", f"HTTP {status}" if status else type(exc).__name__, delay)
            time.sleep(delay)
    raise AssertionError("unreachable: the last attempt returns or raises")


def _send_request(token: str, query_id: str, retry_until: float) -> Tuple[str, str]:
    """
    Kick off report generation.

    Args:
        token: Flex Web Service token.
        query_id: Flex Query id to run.
        retry_until: See `_get_with_retry`.

    Returns:
        (reference_code, statement_url) to poll for the finished report.

    Raises:
        FlexQueryError: If IBKR rejects the request (e.g. bad token/query id).
    """
    resp = _get_with_retry(_SEND_REQUEST_URL, {"t": token, "q": query_id, "v": _FLEX_VERSION}, retry_until)
    root = ET.fromstring(resp.content)

    status = (root.findtext("Status") or "").strip()
    if status != "Success":
        error_code = root.findtext("ErrorCode") or "unknown"
        error_message = root.findtext("ErrorMessage") or "no message"
        raise _flex_error("SendRequest", error_code, error_message)

    reference_code = root.findtext("ReferenceCode")
    statement_url = root.findtext("Url")
    if not reference_code or not statement_url:
        raise FlexQueryError("SendRequest succeeded but response is missing ReferenceCode/Url")

    return reference_code, statement_url


def _get_statement(token: str, reference_code: str, statement_url: str, retry_until: float) -> bytes:
    """
    Poll GetStatement until the report is ready.

    Args:
        token: Flex Web Service token.
        reference_code: Reference code returned by `_send_request`.
        statement_url: Statement URL returned by `_send_request`.
        retry_until: See `_get_with_retry`.

    Returns:
        Raw XML bytes of the finished FlexQueryResponse report.

    Raises:
        FlexQueryError: If IBKR returns a non-recoverable error, or the
            report never becomes ready within the retry budget.
    """
    for attempt in range(1, _POLL_MAX_ATTEMPTS + 1):
        resp = _get_with_retry(statement_url, {"q": reference_code, "t": token, "v": _FLEX_VERSION}, retry_until)
        root = ET.fromstring(resp.content)
        if root.tag == "FlexQueryResponse":
            return resp.content

        # root.tag == "FlexStatementResponse" with Status Warn/Fail
        error_code = root.findtext("ErrorCode") or ""
        error_message = root.findtext("ErrorMessage") or "no message"
        if error_code == _STATEMENT_IN_PROGRESS_ERROR_CODE:
            _logger.debug(
                "Flex statement not ready yet (attempt %d/%d): %s",
                attempt,
                _POLL_MAX_ATTEMPTS,
                error_message,
            )
            time.sleep(_POLL_INTERVAL_SECONDS)
            continue

        raise _flex_error("GetStatement", error_code, error_message)

    raise FlexQueryError(f"Flex statement not ready after {_POLL_MAX_ATTEMPTS} attempts")


def download_flex_statement(token: str, query_id: str) -> bytes:
    """
    Download any Flex Query report through the Flex Web Service.

    Runs the 2-step SendRequest / GetStatement flow for `query_id` and returns
    the raw report XML. Short network failures are retried (see `_get_with_retry`). Used by both the "Open Positions" query (this module)
    and the "My Trades" query (`src.portfolio.trade_ledger`).

    Args:
        token: Flex Web Service token.
        query_id: Flex Query id to run.

    Returns:
        Raw XML bytes of the finished FlexQueryResponse report.

    Raises:
        FlexQueryError: On any failure — IBKR error response, network error,
            or unparseable response — so callers only need to catch one type.
            An expired token raises the `FlexTokenExpiredError` subclass.
    """
    retry_until = time.monotonic() + _NETWORK_RETRY_BUDGET_SECONDS
    try:
        reference_code, statement_url = _send_request(token, query_id, retry_until)
        return _get_statement(token, reference_code, statement_url, retry_until)
    except (requests.RequestException, ET.ParseError) as exc:
        # The text of a requests error holds the full URL with the token. "from None" also keeps the original error,
        # and with it the token, out of logged tracebacks.
        raise FlexQueryError(f"Flex Web Service request failed: {str(exc).replace(token, '[MASKED]')}") from None


def build_token_expired_message(recipient_id: int, channels: Sequence[str], source: str) -> Dict[str, Any]:
    """
    Build the notification-DB message telling the owner to renew the Flex token.

    Args:
        recipient_id: User ID receiving the alert.
        channels: Delivery channels (subset of "telegram", "email").
        source: Job that hit the error, e.g. "portfolio.pnl_alert".

    Returns:
        Message dict for `NotificationService.create_message`.
    """
    text = "\n".join(
        [
            f"IBKR rejected the Flex Web Service token (error {TOKEN_EXPIRED_ERROR_CODE}: token has expired).",
            f"Job: {source}",
            "",
            "Until it is renewed, pnl_alert and management run on the last downloaded Open Positions file,",
            "and the trade ledger cannot download new trades.",
            "",
            "To fix: Client Portal > Settings > Account Settings > Reporting > Flex Web Service Configuration (gear),",
            "generate a new token, then update IBKR_FLEX_TOKEN in config/donotshare/.env on dev and the Pi.",
        ]
    )
    return {
        "message_type": "ALERT",
        "channels": list(channels),
        "recipient_id": str(recipient_id),
        "content": {"title": TOKEN_EXPIRED_TITLE, "message": text, "source": source},
        "priority": "HIGH",
        "message_metadata": {"source": source, "flex_error_code": TOKEN_EXPIRED_ERROR_CODE},
    }


def send_token_expired_alert(
    recipient_id: Optional[int],
    channels: Sequence[str] = _DEFAULT_ALERT_CHANNELS,
    *,
    source: str,
    create_message: Optional[MessageCreator] = None,
) -> bool:
    """
    Queue the "IBKR Flex token expired" alert.

    Never raises: a failure to queue is logged, so the calling job carries on.

    Args:
        recipient_id: User ID receiving the alert; None skips the alert.
        channels: Delivery channels (subset of "telegram", "email").
        source: Job that hit the error, e.g. "portfolio.pnl_alert".
        create_message: Message creator (defaults to `NotificationService.create_message`).

    Returns:
        True when the alert was queued.
    """
    if recipient_id is None:
        _logger.warning("IBKR Flex token expired but no recipient configured for %s; alert not sent", source)
        return False

    try:
        if create_message is None:
            from src.data.db.services.notification_service import NotificationService

            create_message = NotificationService().create_message
        create_message(build_token_expired_message(recipient_id, channels, source))
    except Exception:
        _logger.exception("Failed to queue IBKR Flex token-expired alert for %s", source)
        return False

    _logger.info("Queued IBKR Flex token-expired alert from %s to user %s via %s", source, recipient_id, list(channels))
    return True


def download_open_positions_xml(
    out_dir: Path,
    *,
    token: str | None = None,
    query_id: str | None = None,
    alert_recipient_id: Optional[int] = None,
    alert_channels: Sequence[str] = _DEFAULT_ALERT_CHANNELS,
    alert_source: str = "portfolio.pnl_alert",
) -> Path | None:
    """
    Download the "Open Positions" Flex Query report and save it to disk.

    Writes two files into `out_dir`:
    - `Open_Positions.xml` (overwritten every run — fixed name for simple configs)
    - `Open_Positions-YYYY-MM-DD.xml` (date-stamped — for glob-based configs
      and as a same-day audit trail)

    Best-effort: on any failure (missing credentials, network error, IBKR
    error response), this logs and returns None without raising, so callers
    can fall back to whatever `Open_Positions.xml` is already on disk —
    matching this pipeline's existing "IBKR unreachable" tolerance.

    Args:
        out_dir: Directory to write the XML files into.
        token: Flex Web Service token. Defaults to the IBKR_FLEX_TOKEN env var.
        query_id: Flex Query id for "Open Positions". Defaults to the
            IBKR_FLEX_QUERY_ID env var.
        alert_recipient_id: User ID to alert when the token has expired.
            None (the default, e.g. dry runs) logs the error without alerting.
        alert_channels: Channels for the token-expired alert.
        alert_source: Calling job, named in the alert.

    Returns:
        Path to the date-stamped file on success, None on failure or when
        credentials are not configured.
    """
    if token is None or query_id is None:
        from config.donotshare.donotshare import IBKR_FLEX_QUERY_ID, IBKR_FLEX_TOKEN

        token = token or IBKR_FLEX_TOKEN
        query_id = query_id or IBKR_FLEX_QUERY_ID

    if not token or not query_id:
        _logger.info("IBKR_FLEX_TOKEN / IBKR_FLEX_QUERY_ID not configured; skipping Flex Query download")
        return None

    try:
        xml_bytes = download_flex_statement(token, query_id)
    except FlexTokenExpiredError:
        _logger.error("Failed to download Open Positions Flex Query report: %s", TOKEN_EXPIRED_TITLE)
        send_token_expired_alert(alert_recipient_id, alert_channels, source=alert_source)
        return None
    except FlexQueryError:
        _logger.exception("Failed to download Open Positions Flex Query report")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    fixed_path = out_dir / f"{_FILE_STEM}.xml"
    dated_path = out_dir / f"{_FILE_STEM}-{datetime.now(timezone.utc).date().isoformat()}.xml"

    fixed_path.write_bytes(xml_bytes)
    dated_path.write_bytes(xml_bytes)
    _logger.info("Saved Flex Query Open Positions report to %s and %s", fixed_path, dated_path)

    return dated_path


def configured_out_dir(config_path: Optional[Path] = None) -> Optional[Path]:
    """
    Return the directory the scheduled pnl_alert run reads Open Positions from.

    Used by the manual `python flex_downloader.py` run so it refreshes the same
    file the runner loads (`ibkr_xml_path` in `pnl_alert.yaml`), not a copy
    elsewhere. Relative paths are resolved against the project root.

    Args:
        config_path: pnl_alert YAML; defaults to `DEFAULT_CONFIG_PATH` under the project root.

    Returns:
        The directory of `ibkr_xml_path`, or None when the XML source is disabled.
    """
    from src.portfolio.pnl_alert.config import DEFAULT_CONFIG_PATH, load_config

    cfg = load_config(str(config_path or PROJECT_ROOT / DEFAULT_CONFIG_PATH))
    if not cfg.ibkr_xml_path:
        return None
    xml_path = Path(cfg.ibkr_xml_path)
    if not xml_path.is_absolute():
        xml_path = PROJECT_ROOT / xml_path
    return xml_path.parent


if __name__ == "__main__":
    import json

    target_dir = configured_out_dir()
    if target_dir is None:
        _logger.warning("ibkr_xml_path is empty in pnl_alert.yaml; nothing to download")
        result_path = None
    else:
        result_path = download_open_positions_xml(target_dir)
    result = {"success": result_path is not None, "path": str(result_path) if result_path else None}
    print(f"__SCHEDULER_RESULT__:{json.dumps(result)}")
