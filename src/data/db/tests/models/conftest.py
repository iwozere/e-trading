"""
Model test fixtures.

The model tests run on the same throwaway PostgreSQL database the repository tests create (see
src/data/db/tests/repos/conftest.py). The parent conftest's TEST_DB_URL fixtures are overridden here
because TEST_DB_URL is usually not set, which silently skipped every model test that touches the DB.
"""

# Named individually (not `import *`): fixtures starting with "_" are skipped by a wildcard import, which would
# break the engine -> _test_db_url -> _db_admin_engine chain and drop the autouse _apply_migrations fixture.
from src.data.db.tests.repos.conftest import (  # noqa: F401
    _apply_migrations,
    _db_admin_engine,
    _test_db_url,
    db_session,
    engine,
)
