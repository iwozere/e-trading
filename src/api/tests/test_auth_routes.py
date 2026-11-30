#!/usr/bin/env python3
"""
Unit Tests for Authentication Routes
----------------------------------

Tests for authentication endpoints including:
- User login and logout
- Token refresh
- Password validation
- Session management
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.api.auth import create_access_token, create_refresh_token
from src.api.rate_limiter import limiter


@pytest.fixture(autouse=True)
def bypass_rate_limit(monkeypatch):
    """Disable rate limit for unit tests."""
    monkeypatch.setattr(limiter, "enabled", False)


def _db_user_lookup_returns(mock_get_database_service: MagicMock, user) -> None:
    """Make `get_database_service().uow()` return a session whose User lookup yields `user`."""
    uow = mock_get_database_service.return_value.uow.return_value.__enter__.return_value
    uow.s.query.return_value.filter.return_value.first.return_value = user


class TestAuthenticationRoutes:
    """Test cases for authentication route endpoints."""

    @patch("src.api.auth_routes.webui_app_service")
    def test_login_success(self, mock_service, client):
        """Test successful user login."""
        # Mock successful authentication
        mock_user_data = {"id": 1, "email": "admin@test.com", "role": "admin", "is_active": True}
        mock_service.authenticate_user.return_value = mock_user_data

        login_data = {"username": "admin", "password": "admin"}

        response = client.post("/auth/login", json=login_data)

        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"
        assert data["user"]["email"] == "admin@test.com"
        assert data["user"]["role"] == "admin"

        mock_service.authenticate_user.assert_called_once_with("admin", "admin")

    @patch("src.api.auth_routes.webui_app_service")
    def test_login_invalid_credentials(self, mock_service, client):
        """Test login with invalid credentials."""
        # Mock failed authentication
        mock_service.authenticate_user.return_value = None

        login_data = {"username": "admin", "password": "wrongpassword"}

        response = client.post("/auth/login", json=login_data)

        assert response.status_code == 401
        data = response.json()
        assert "Incorrect username or password" in data["detail"]

    def test_login_missing_username(self, client):
        """Test login with missing username."""
        login_data = {"password": "admin"}

        response = client.post("/auth/login", json=login_data)

        assert response.status_code == 422  # Validation error

    def test_login_missing_password(self, client):
        """Test login with missing password."""
        login_data = {"username": "admin"}

        response = client.post("/auth/login", json=login_data)

        assert response.status_code == 422  # Validation error

    def test_login_empty_credentials(self, client):
        """Test login with empty credentials."""
        login_data = {"username": "", "password": ""}

        response = client.post("/auth/login", json=login_data)

        assert response.status_code == 401
        data = response.json()
        assert "Incorrect username or password" in data["detail"]

    @patch("src.api.auth_routes.webui_app_service")
    def test_login_service_error(self, mock_service, client):
        """Test login when authentication service fails."""
        # Mock service error
        mock_service.authenticate_user.side_effect = Exception("Database connection failed")

        login_data = {"username": "admin", "password": "admin"}

        response = client.post("/auth/login", json=login_data)

        assert response.status_code == 500
        data = response.json()
        assert "Internal server error" in data["detail"]

    @patch("src.api.auth_routes.verify_token")
    def test_refresh_token_success(self, mock_verify_token, client):
        """Test successful token refresh."""
        # Mock token verification
        mock_verify_token.return_value = {"sub": "1", "username": "admin", "type": "refresh"}

        # No database mocking needed since refresh token doesn't use database

        # Create a valid refresh token
        refresh_token = create_refresh_token({"sub": "1", "username": "admin"})

        refresh_data = {"refresh_token": refresh_token}

        response = client.post("/auth/refresh", json=refresh_data)

        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert "refresh_token" in data
        assert data["token_type"] == "bearer"

    def test_refresh_token_missing(self, client):
        """Test token refresh with missing refresh token."""
        refresh_data = {}

        response = client.post("/auth/refresh", json=refresh_data)

        assert response.status_code == 422  # Validation error

    @patch("src.api.auth_routes.verify_token")
    def test_refresh_token_invalid(self, mock_verify_token, client):
        """Test token refresh with invalid refresh token."""
        from src.api.auth import AuthenticationError

        mock_verify_token.side_effect = AuthenticationError("Invalid token")

        refresh_data = {"refresh_token": "invalid.token.here"}

        response = client.post("/auth/refresh", json=refresh_data)

        assert response.status_code == 401
        data = response.json()
        assert "Invalid token" in data["detail"]

    @patch("src.api.auth_routes.verify_token")
    def test_refresh_token_wrong_type(self, mock_verify_token, client):
        """Test token refresh with access token instead of refresh token."""
        # Mock token verification returning access token type
        mock_verify_token.return_value = {
            "sub": "1",
            "username": "admin",
            "type": "access",  # Wrong type
        }

        # Create an access token (wrong type)
        access_token = create_access_token({"sub": "1", "username": "admin"})

        refresh_data = {"refresh_token": access_token}

        response = client.post("/auth/refresh", json=refresh_data)

        assert response.status_code == 401
        data = response.json()
        assert "Invalid token type" in data["detail"]

    @patch("src.api.auth_routes.get_database_service")
    def test_refresh_token_user_not_found(self, mock_db_service, client):
        """Refresh is refused when the token's user no longer exists."""
        _db_user_lookup_returns(mock_db_service, None)
        refresh_token = create_refresh_token({"sub": "999", "username": "nonexistent"})

        response = client.post("/auth/refresh", json={"refresh_token": refresh_token})

        assert response.status_code == 401
        assert "not found or inactive" in response.json()["detail"]

    @patch("src.api.auth_routes.get_database_service")
    def test_refresh_token_inactive_user(self, mock_db_service, client, mock_inactive_user):
        """Refresh is refused for a deactivated user."""
        _db_user_lookup_returns(mock_db_service, mock_inactive_user)
        refresh_token = create_refresh_token({"sub": str(mock_inactive_user.id), "username": "inactive"})

        response = client.post("/auth/refresh", json={"refresh_token": refresh_token})

        assert response.status_code == 401
        assert "not found or inactive" in response.json()["detail"]

    @patch("src.api.auth_routes.webui_app_service")
    @patch("src.api.auth_routes.get_database_service")
    def test_refresh_token_active_user(self, mock_db_service, mock_service, client, mock_admin_user):
        """Refresh issues new tokens with the role currently stored in the database."""
        _db_user_lookup_returns(mock_db_service, mock_admin_user)
        refresh_token = create_refresh_token({"sub": str(mock_admin_user.id), "username": "admin"})

        response = client.post("/auth/refresh", json={"refresh_token": refresh_token})

        assert response.status_code == 200
        data = response.json()
        assert data["access_token"] and data["refresh_token"]
        assert data["user"]["role"] == "admin"

    def test_logout_success(self, authenticated_client_admin, auth_headers_admin):
        """Test successful logout."""
        response = authenticated_client_admin.post("/auth/logout", headers=auth_headers_admin)

        assert response.status_code == 200
        data = response.json()
        assert data["message"] == "Successfully logged out"

    def test_logout_unauthenticated(self, client):
        """Test logout without authentication."""
        response = client.post("/auth/logout")

        assert response.status_code == 401  # No authorization header (FastAPI's HTTPBearer answers 401)

    @patch("src.api.auth_routes.webui_app_service")
    def test_login_with_audit_logging(self, mock_service, client):
        """Test login with audit logging."""
        # Mock successful authentication
        mock_user_data = {"id": 1, "email": "admin@test.com", "role": "admin", "is_active": True}
        mock_service.authenticate_user.return_value = mock_user_data

        login_data = {"username": "admin", "password": "admin"}

        response = client.post("/auth/login", json=login_data)

        assert response.status_code == 200

        # Verify audit logging was called
        mock_service.log_user_action.assert_called()
        call_args = mock_service.log_user_action.call_args[1]  # Get keyword arguments
        assert call_args["action"] == "login"

    @patch("src.api.auth_routes.webui_app_service")
    def test_logout_with_audit_logging(self, mock_service, authenticated_client_admin, auth_headers_admin):
        """Test logout with audit logging."""
        response = authenticated_client_admin.post("/auth/logout", headers=auth_headers_admin)

        assert response.status_code == 200

        # Verify audit logging was called
        mock_service.log_user_action.assert_called()
        call_args = mock_service.log_user_action.call_args[1]  # Get keyword arguments
        assert call_args["action"] == "logout"


class TestAuthenticationValidation:
    """Test cases for authentication input validation."""

    def test_login_data_validation_types(self, client):
        """Test login data type validation."""
        # Test with non-string username
        login_data = {"username": 123, "password": "admin"}

        response = client.post("/auth/login", json=login_data)
        assert response.status_code == 422

        # Test with non-string password
        login_data = {"username": "admin", "password": 123}

        response = client.post("/auth/login", json=login_data)
        assert response.status_code == 422

    def test_refresh_token_validation(self, client):
        """Test refresh token validation."""
        # Test with non-string refresh token
        refresh_data = {"refresh_token": 123}

        response = client.post("/auth/refresh", json=refresh_data)
        assert response.status_code == 422

    def test_login_username_length_limits(self, client):
        """Test username length validation."""
        # Test with very long username
        long_username = "a" * 1000
        login_data = {"username": long_username, "password": "admin"}

        response = client.post("/auth/login", json=login_data)
        # Should handle gracefully (either validation error or authentication failure)
        assert response.status_code in [400, 401, 422]

    @patch("src.api.auth_routes.webui_app_service")
    def test_login_special_characters(self, mock_service, client):
        """Test login with special characters in credentials."""
        mock_service.authenticate_user.return_value = None

        # Test with special characters
        login_data = {"username": "admin@test.com", "password": "p@ssw0rd!#$"}

        response = client.post("/auth/login", json=login_data)

        # Should handle special characters properly
        assert response.status_code == 401  # Invalid credentials (expected)
        mock_service.authenticate_user.assert_called_once_with("admin@test.com", "p@ssw0rd!#$")


if __name__ == "__main__":
    pytest.main([__file__])
