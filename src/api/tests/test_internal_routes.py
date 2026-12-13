"""
Tests for internal routes (log-alert forwarding from Vector).
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from src.api.internal_routes import receive_log_alert


def _make_request(body: dict | list | bytes, host: str = "127.0.0.1") -> MagicMock:
    """Build a duck-typed Request stand-in — the handler only touches
    request.client.host, request.headers, and request.body(). Bytes are sent as they are."""
    request = MagicMock()
    request.client.host = host
    request.headers = {}
    request.body = AsyncMock(return_value=body if isinstance(body, bytes) else json.dumps(body).encode())
    return request


@pytest.mark.asyncio
async def test_log_alert_queues_only_telegram_linked_admins():
    """
    Regression: log-alert must resolve admins via the Telegram-linked admin
    list, not every role='admin' row. A local-only admin account with no
    Telegram identity has nowhere to deliver a telegram-channel message to
    and will always fail delivery (see monitoring.txt incident).
    """
    request = _make_request({"text": "[systemd/foo] ERROR: boom", "source": "foo.service"})

    with (
        patch("src.api.internal_routes.settings.internal_api_token", ""),
        patch("src.api.internal_routes.telegram_service") as mock_telegram_service,
        patch("src.api.internal_routes.NotificationService") as mock_notification_service,
    ):
        mock_telegram_service.get_admin_user_ids.return_value = ["111"]
        mock_svc = mock_notification_service.return_value

        result = await receive_log_alert(request)

    assert result == {"ok": True}
    mock_telegram_service.get_admin_user_ids.assert_called_once()
    mock_svc.create_message.assert_called_once()
    queued = mock_svc.create_message.call_args[0][0]
    assert queued["recipient_id"] == "111"
    assert queued["channels"] == ["telegram"]
    assert queued["content"]["source"] == "foo.service"


@pytest.mark.asyncio
async def test_log_alert_no_telegram_admins_skips_delivery():
    """No admin has a Telegram identity — nothing should be queued."""
    request = _make_request({"text": "ERROR: boom", "source": "foo.service"})

    with (
        patch("src.api.internal_routes.settings.internal_api_token", ""),
        patch("src.api.internal_routes.telegram_service") as mock_telegram_service,
        patch("src.api.internal_routes.NotificationService") as mock_notification_service,
    ):
        mock_telegram_service.get_admin_user_ids.return_value = []

        result = await receive_log_alert(request)

    assert result == {"ok": True, "warning": "no admin users found"}
    mock_notification_service.return_value.create_message.assert_not_called()


@pytest.mark.asyncio
async def test_log_alert_subject_does_not_duplicate_source_prefix():
    """
    Regression: Vector already prefixes alert.text with "[type/source] " (see
    docs/monitoring-setup.md's final_shape transform). The subject built here must
    strip that off before adding its own "[Monitoring/source]" tag, otherwise the
    source is shown twice, e.g. "[Monitoring/session-1.scope] [systemd/session-1.scope]
    Read error ...".
    """
    request = _make_request(
        {"text": "[systemd/session-1.scope] Read error from remote host 1.2.3.4", "source": "session-1.scope"}
    )

    with (
        patch("src.api.internal_routes.settings.internal_api_token", ""),
        patch("src.api.internal_routes.telegram_service") as mock_telegram_service,
        patch("src.api.internal_routes.NotificationService") as mock_notification_service,
    ):
        mock_telegram_service.get_admin_user_ids.return_value = ["111"]
        mock_svc = mock_notification_service.return_value

        await receive_log_alert(request)

    queued = mock_svc.create_message.call_args[0][0]
    subject = queued["content"]["title"]
    assert subject == "[Monitoring/session-1.scope] Read error from remote host 1.2.3.4"
    # Original, unstripped text is still preserved in the message body.
    assert queued["content"]["message"] == "[systemd/session-1.scope] Read error from remote host 1.2.3.4"


@pytest.mark.parametrize(
    "text",
    [
        "[systemd/nightly.service] 2026-11-27 01:09:23,982 INFO ideas_gathering.suggest: suggest youtube en-US 'app for': "
        "37 request(s), 364 phrase(s) stored, 0 error(s)",
        "[systemd/foo.service] 2026-11-27 01:09:23,982 DEBUG foo: retrying after error",
        "[systemd/foo.service] batch done, 0 errors, 0 exceptions",
        "[systemd/session-126.scope] syslogin_perform_logout: logout() returned an error",
    ],
)
@pytest.mark.asyncio
async def test_log_alert_drops_non_error_lines(text: str):
    """Regression: INFO/DEBUG lines, "0 error(s)" summaries and known harmless messages must not raise alerts."""
    request = _make_request({"text": text, "source": "nightly.service"})

    with (
        patch("src.api.internal_routes.settings.internal_api_token", ""),
        patch("src.api.internal_routes.telegram_service") as mock_telegram_service,
        patch("src.api.internal_routes.NotificationService") as mock_notification_service,
    ):
        result = await receive_log_alert(request)

    assert result == {"ok": True, "dropped": "noise"}
    mock_telegram_service.get_admin_user_ids.assert_not_called()
    mock_notification_service.return_value.create_message.assert_not_called()


@pytest.mark.parametrize(
    "text",
    [
        "[systemd/foo.service] 2026-11-27 01:09:23,982 ERROR foo: boom",
        "[systemd/foo.service] 2026-11-27 01:09:23,982 WARNING foo: 3 error(s), 0 exceptions",
        "[systemd/foo.service] Traceback (most recent call last):",
        "[systemd/session-126.scope] error: Failed password for root from 203.0.113.1",
    ],
)
@pytest.mark.asyncio
async def test_log_alert_keeps_real_errors(text: str):
    """Real error lines still go through the noise guard."""
    request = _make_request({"text": text, "source": "foo.service"})

    with (
        patch("src.api.internal_routes.settings.internal_api_token", ""),
        patch("src.api.internal_routes.telegram_service") as mock_telegram_service,
        patch("src.api.internal_routes.NotificationService") as mock_notification_service,
    ):
        mock_telegram_service.get_admin_user_ids.return_value = ["111"]
        result = await receive_log_alert(request)

    assert result == {"ok": True}
    mock_notification_service.return_value.create_message.assert_called_once()


@pytest.mark.asyncio
async def test_log_alert_rejects_non_localhost():
    request = _make_request({"text": "ERROR: boom", "source": "foo.service"}, host="203.0.113.1")

    with pytest.raises(Exception) as exc_info:
        await receive_log_alert(request)

    assert getattr(exc_info.value, "status_code", None) == 403


_EVENT_A = {"text": "[systemd/a.service] ERROR: a", "source": "a.service"}
_EVENT_B = {"text": "[systemd/b.service] ERROR: b", "source": "b.service"}
_EVENT_NOISE = {"text": "[systemd/c.service] done, 0 errors", "source": "c.service"}


@pytest.mark.parametrize(
    "body",
    [
        [_EVENT_A, _EVENT_B],
        [_EVENT_A, _EVENT_NOISE, _EVENT_B],
        [_EVENT_NOISE, {"unexpected": 1}, _EVENT_A, _EVENT_B],
        f"{json.dumps(_EVENT_A)}\n{json.dumps(_EVENT_B)}\n".encode(),
    ],
    ids=["array", "array-with-noise", "array-with-invalid-event", "newline-delimited"],
)
@pytest.mark.asyncio
async def test_log_alert_queues_every_event_in_a_batch(body: list | bytes):
    """Regression: only the first event of a batched request was handled, the others were lost."""
    with (
        patch("src.api.internal_routes.settings.internal_api_token", ""),
        patch("src.api.internal_routes.telegram_service") as mock_telegram_service,
        patch("src.api.internal_routes.NotificationService") as mock_notification_service,
    ):
        mock_telegram_service.get_admin_user_ids.return_value = ["111"]
        result = await receive_log_alert(_make_request(body))

    assert result == {"ok": True}
    calls = mock_notification_service.return_value.create_message.call_args_list
    assert [c[0][0]["content"]["source"] for c in calls] == ["a.service", "b.service"]


@pytest.mark.parametrize("body", [b"", b"not json", b"\xff", {"unexpected": 1}, [1]])
@pytest.mark.asyncio
async def test_log_alert_rejects_invalid_body(body: dict | list | bytes):
    """A body without a single valid event is a 422, not a silent success."""
    with patch("src.api.internal_routes.settings.internal_api_token", ""), pytest.raises(HTTPException) as exc_info:
        await receive_log_alert(_make_request(body))

    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_log_alert_accepts_empty_array():
    """An empty batch is fine and queues nothing."""
    with patch("src.api.internal_routes.settings.internal_api_token", ""):
        assert await receive_log_alert(_make_request([])) == {"ok": True}
