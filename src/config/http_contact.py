"""
User-Agent strings with a contact for the public data sources that ask for one (SEC EDGAR, Wikimedia, GDELT, ...).

The contact e-mail comes from ``HTTP_CONTACT_EMAIL`` (environment or ``config/donotshare/.env``), so no personal
address is kept in the public repository.
"""

import functools

from src.config.provider_config import get_api_key
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)

CONTACT_KEY = "HTTP_CONTACT_EMAIL"
#: Used when no e-mail is configured: still identifies the client, but SEC may refuse it.
FALLBACK_CONTACT = "https://github.com/iwozere/e-trading"


@functools.cache
def _contact() -> str:
    """Return the configured contact e-mail, or the repository URL (warning once per process)."""
    email = (get_api_key(CONTACT_KEY) or "").strip()
    if email:
        return email
    _logger.warning("%s is not set; using the repository URL as contact, which SEC EDGAR may refuse", CONTACT_KEY)
    return FALLBACK_CONTACT


def contact_user_agent(app_name: str = "e-trading-research") -> str:
    """
    Build a User-Agent of the form ``<app name> <contact>``.

    Args:
        app_name: Name the client identifies itself with.

    Returns:
        The User-Agent header value.
    """
    return f"{app_name} {_contact()}"
