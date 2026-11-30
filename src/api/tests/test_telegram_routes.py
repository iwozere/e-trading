#!/usr/bin/env python3
"""
Unit Tests for Telegram Bot Management API Routes
------------------------------------------------

Tests for the Telegram bot management endpoints including:
- User management (list, verify, approve, reset)
- Alert management (list, toggle, delete, config)
- Schedule management (list, toggle, delete, update)
- Broadcast messaging
- Audit logging and statistics
"""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.api.auth import get_current_user, require_admin
from src.api.main import app
from src.api.models import User

# Create test client
client = TestClient(app)

# Mock user for authentication
mock_admin_user = User(id=1, email="admin@test.com", role="admin", is_active=True)

mock_regular_user = User(id=2, email="user@test.com", role="trader", is_active=True)


@pytest.fixture(autouse=True)
def _admin_auth():
    """Authenticate every request as the admin (patching the route module's auth functions has no effect)."""
    app.dependency_overrides[require_admin] = lambda: mock_admin_user
    app.dependency_overrides[get_current_user] = lambda: mock_admin_user
    yield
    app.dependency_overrides.clear()


class TestTelegramUserManagement:
    """Test cases for Telegram user management endpoints."""

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_get_telegram_users_all(self, mock_service):
        """Test getting all Telegram users."""
        # Mock authentication by overriding the dependency
        app.dependency_overrides[require_admin] = lambda: mock_admin_user

        # Mock database response
        mock_users = [
            {
                "telegram_user_id": "123456789",
                "email": "test@example.com",
                "verified": True,
                "approved": False,
                "language": "en",
                "is_admin": False,
                "max_alerts": 5,
                "max_schedules": 5,
            },
            {
                "telegram_user_id": "987654321",
                "email": "user2@example.com",
                "verified": False,
                "approved": False,
                "language": "en",
                "is_admin": False,
                "max_alerts": 5,
                "max_schedules": 5,
            },
        ]
        mock_service.get_users_list.return_value = mock_users

        # Make request
        response = client.get("/api/telegram/users")

        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert len(data["data"]) == 2
        assert data["data"][0]["telegram_user_id"] == "123456789"
        assert data["data"][0]["verified"] is True
        assert data["data"][1]["verified"] is False
        mock_service.get_users_list.assert_called_once()

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_get_telegram_users_verified_filter(self, mock_service):
        """The status filter is passed to the service, which returns only matching users."""
        # The service does the filtering, so it returns only the verified user
        mock_service.get_users_list.return_value = [
            {
                "telegram_user_id": "123456789",
                "email": "test@example.com",
                "verified": True,
                "approved": False,
                "language": "en",
                "is_admin": False,
                "max_alerts": 5,
                "max_schedules": 5,
            },
        ]

        response = client.get("/api/telegram/users?status=verified")

        assert response.status_code == 200
        mock_service.get_users_list.assert_called_once_with("verified")
        data = response.json()
        assert data["total"] == 1
        assert data["data"][0]["telegram_user_id"] == "123456789"
        assert data["data"][0]["verified"] is True

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_verify_telegram_user_success(self, mock_service):
        """Test successful user verification."""
        # Mock authentication
        app.dependency_overrides[require_admin] = lambda: mock_admin_user

        # Mock service response
        mock_service.verify_user.return_value = {"message": "User verified successfully"}

        # Make request
        response = client.post("/api/telegram/users/123456789/verify")

        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert "verified successfully" in data["message"]
        mock_service.verify_user.assert_called_once_with("123456789")

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_approve_telegram_user_success(self, mock_service):
        """Test successful user approval."""

        # Mock service responses
        mock_service.approve_user.return_value = {"message": "User approved successfully"}

        # Make request
        response = client.post("/api/telegram/users/123456789/approve")

        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert "approved successfully" in data["message"]
        mock_service.approve_user.assert_called_once_with("123456789")

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_approve_telegram_user_not_verified(self, mock_service):
        """Test user approval when user is not verified."""

        # Mock service response - user not verified (should raise HTTPException)
        from fastapi import HTTPException

        mock_service.approve_user.side_effect = HTTPException(status_code=400, detail="User must be verified first")

        # Make request
        response = client.post("/api/telegram/users/123456789/approve")

        # Assertions
        assert response.status_code == 400
        data = response.json()
        assert "must be verified" in data["detail"]

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_approve_telegram_user_not_found(self, mock_service):
        """Test user approval when user doesn't exist."""

        # Mock service response - user not found (should raise HTTPException)
        from fastapi import HTTPException

        mock_service.approve_user.side_effect = HTTPException(status_code=404, detail="User not found")

        # Make request
        response = client.post("/api/telegram/users/999999999/approve")

        # Assertions
        assert response.status_code == 404
        data = response.json()
        assert "not found" in data["detail"]

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_reset_telegram_user_email_success(self, mock_service):
        """Test successful email reset."""

        # Mock database responses
        mock_service.reset_user_email.return_value = {"message": "Email reset successfully"}

        # Make request
        response = client.post("/api/telegram/users/123456789/reset-email")

        # Assertions
        assert response.status_code == 200
        data = response.json()
        assert "Email reset" in data["message"]
        mock_service.reset_user_email.assert_called_once_with("123456789")

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_get_telegram_user_stats(self, mock_service):
        """The route returns the service's user statistics unchanged."""
        mock_service.get_user_stats.return_value = {
            "total_users": 4,
            "verified_users": 3,
            "approved_users": 2,
            "pending_approvals": 1,
            "admin_users": 1,
        }

        response = client.get("/api/telegram/stats/users")

        assert response.status_code == 200
        assert response.json() == mock_service.get_user_stats.return_value


class TestTelegramAlertManagement:
    """Test cases for Telegram alert management endpoints."""

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_get_telegram_alerts_all(self, mock_service):
        """Alerts come back as a paginated response."""
        mock_service.get_alerts_list.return_value = [
            {
                "id": 1,
                "user_id": "123456789",
                "ticker": "BTCUSDT",
                "price": 50000.0,
                "condition": "above",
                "active": True,
                "email": False,
                "created": "2024-01-01T00:00:00Z",
            }
        ]

        response = client.get("/api/telegram/alerts")

        assert response.status_code == 200
        mock_service.get_alerts_list.assert_called_once_with(None, 1, 50)
        data = response.json()
        assert data["total"] == 1
        assert data["data"][0]["id"] == 1
        assert data["data"][0]["ticker"] == "BTCUSDT"
        assert data["data"][0]["active"] is True

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_toggle_telegram_alert_success(self, mock_service):
        """Toggling returns the service's result."""
        mock_service.toggle_alert.return_value = {
            "id": "1",
            "active": False,
            "is_active": False,
            "message": "Alert 1 deactivated successfully",
        }

        response = client.post("/api/telegram/alerts/1/toggle")

        assert response.status_code == 200
        assert "deactivated successfully" in response.json()["message"]
        mock_service.toggle_alert.assert_called_once_with(1)

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_toggle_telegram_alert_not_found(self, mock_service):
        """Toggling a missing alert returns 404."""
        mock_service.toggle_alert.side_effect = ValueError("Alert not found")

        response = client.post("/api/telegram/alerts/999/toggle")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"]

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_delete_telegram_alert_success(self, mock_service):
        """Deleting returns the service's confirmation."""
        mock_service.delete_alert.return_value = {"message": "Alert 1 deleted successfully"}

        response = client.delete("/api/telegram/alerts/1")

        assert response.status_code == 200
        assert "deleted successfully" in response.json()["message"]
        mock_service.delete_alert.assert_called_once_with(1)

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_delete_telegram_alert_not_found(self, mock_service):
        """Deleting a missing alert returns 404, not 500."""
        mock_service.delete_alert.side_effect = ValueError("Alert not found")

        response = client.delete("/api/telegram/alerts/999")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"]


class TestTelegramBroadcast:
    """Test cases for Telegram broadcast endpoints."""

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_send_telegram_broadcast_success(self, mock_service):
        """The broadcast message goes to the service and its delivery counts are returned."""
        mock_service.send_broadcast.return_value = {
            "message": "Broadcast sent successfully",
            "broadcast_id": "7",
            "total_recipients": 2,
            "successful_deliveries": 2,
            "failed_deliveries": 0,
        }

        response = client.post("/api/telegram/broadcast", json={"message": "Test broadcast message"})

        assert response.status_code == 200
        mock_service.send_broadcast.assert_called_once_with("Test broadcast message")
        data = response.json()
        assert data["total_recipients"] == 2
        assert data["successful_deliveries"] == 2
        assert data["failed_deliveries"] == 0


class TestTelegramAudit:
    """Test cases for Telegram audit endpoints."""

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_get_telegram_audit_logs(self, mock_service):
        """Audit logs come back paginated, with the filters passed through."""
        mock_service.get_audit_logs.return_value = [
            {
                "id": 1,
                "telegram_user_id": "123456789",
                "command": "/start",
                "success": True,
                "created": "2024-01-01T00:00:00Z",
            }
        ]

        response = client.get("/api/telegram/audit")

        assert response.status_code == 200
        mock_service.get_audit_logs.assert_called_once_with(
            limit=50, offset=0, user_id=None, command=None, success_only=None
        )
        data = response.json()
        assert data["total"] == 1
        assert data["data"][0]["command"] == "/start"
        assert data["data"][0]["success"] is True

    @patch("src.api.telegram_routes.telegram_app_service")
    def test_get_user_audit_logs(self, mock_service):
        """Audit logs for one user use the default limit of 50."""
        mock_service.get_user_audit_logs.return_value = [
            {"id": 1, "command": "/start", "success": True, "created": "2024-01-01T00:00:00Z"}
        ]

        response = client.get("/api/telegram/users/123456789/audit")

        assert response.status_code == 200
        mock_service.get_user_audit_logs.assert_called_once_with("123456789", 50)
        data = response.json()
        assert data["total"] == 1
        assert data["data"][0]["command"] == "/start"


if __name__ == "__main__":
    pytest.main([__file__])
