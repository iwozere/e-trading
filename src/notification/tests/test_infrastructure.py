#!/usr/bin/env python3
"""
Test script for notification service core infrastructure.

Tests the FastAPI application, message queue, and processor functionality.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import text  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from src.data.db.services.database_service import get_database_service  # noqa: E402

# The queue, processor and database service commit through the global DatabaseService, so the module points it
# at the throwaway PostgreSQL test database (src/data/db/tests/repos/conftest.py) instead of the app database.
# Otherwise these tests would write to - and the processor would pick up real pending messages from - the dev DB.
from src.data.db.tests.repos.conftest import _apply_migrations, _db_admin_engine, _test_db_url, engine  # noqa: E402, F401
from src.notification.logger import setup_logger  # noqa: E402
from src.notification.service.config import config  # noqa: E402
from src.notification.service.message_queue import MessagePriority, message_queue  # noqa: E402
from src.notification.service.processor import message_processor  # noqa: E402

_logger = setup_logger(__name__)

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _test_database(engine):  # noqa: F811 - pytest injects the imported fixture by parameter name
    """Route the global DatabaseService to the test DB; drop the committed message rows afterwards."""
    db_service = get_database_service()
    db_service.engine = engine  # type: ignore[attr-defined]
    db_service.SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)  # type: ignore[attr-defined]
    try:
        yield
    finally:
        del db_service.engine  # type: ignore[attr-defined]
        del db_service.SessionLocal  # type: ignore[attr-defined]
        with engine.begin() as conn:
            conn.execute(text("TRUNCATE msg_messages CASCADE"))


async def test_database_connection():
    """Test database connection and initialization."""
    print("Testing database connection...")

    try:
        # Initialize database tables using database service
        db_service = get_database_service()
        db_service.init_databases()
        print("✓ Database tables created")

        with db_service.uow() as r:
            # Test basic query using SQLAlchemy text
            from sqlalchemy import text

            r.s.execute(text("SELECT 1"))
            print("✓ Database connection successful")

            # Test message creation
            message_data = {
                "message_type": "test_message",
                "channels": ["telegram"],
                "content": {"text": "Test message"},
                "priority": MessagePriority.NORMAL.value,
            }

            message = r.notifications.create_message(message_data)
            print(f"✓ Message created with ID: {message.id}")

            # Test message retrieval
            retrieved_message = r.notifications.get_message(message.id)
            if retrieved_message:
                print(f"✓ Message retrieved: {retrieved_message.message_type}")
            else:
                print("✗ Failed to retrieve message")

    except Exception as e:
        print(f"✗ Database test failed: {e}")
        raise AssertionError("test_database_connection failed; see captured output")


async def test_message_queue():
    """Test message queue functionality."""
    print("\nTesting message queue...")

    try:
        # Test message enqueueing
        message_data = {
            "message_type": "queue_test",
            "channels": ["telegram", "email"],
            "content": {"text": "Queue test message"},
            "recipient_id": "test_user",
        }

        message_id = message_queue.enqueue(message_data, MessagePriority.HIGH)
        print(f"✓ Message enqueued with ID: {message_id}")

        # Test message dequeuing
        messages = message_queue.dequeue(limit=5)
        if messages:
            print(f"✓ Dequeued {len(messages)} messages")
            for msg in messages:
                print(f"  - Message {msg.id}: {msg.message_type} (priority: {msg.priority.value})")
        else:
            print("✓ No messages in queue (expected if database is clean)")

        # Test queue statistics
        stats = message_queue.get_queue_stats()
        print(f"✓ Queue stats: {json.dumps(stats, indent=2, default=str)}")

    except Exception as e:
        print(f"✗ Message queue test failed: {e}")
        raise AssertionError("test_message_queue failed; see captured output")


async def test_message_processor():
    """Test message processor functionality."""
    print("\nTesting message processor...")

    try:
        # Start processor
        await message_processor.start()
        print("✓ Message processor started")

        # Wait a moment for processor to initialize
        await asyncio.sleep(1)

        # Check processor status
        if message_processor.is_running:
            print("✓ Message processor is running")
        else:
            print("✗ Message processor is not running")
            raise AssertionError("test_message_processor failed; see captured output")

        # Get processor statistics
        stats = message_processor.get_stats()
        print(f"✓ Processor stats: {json.dumps(stats, indent=2, default=str)}")

        # Enqueue a test message for processing
        message_data = {
            "message_type": "processor_test",
            # Unregistered channel on purpose: the processor runs for real and must not send to Telegram.
            "channels": ["infrastructure_test"],
            "content": {"text": "Processor test message"},
            "recipient_id": "test_user",
        }

        message_id = message_queue.enqueue(message_data, MessagePriority.CRITICAL)
        print(f"✓ Test message enqueued for processing: {message_id}")

        # Wait for processing
        print("Waiting for message processing...")
        await asyncio.sleep(3)

        # Check updated stats
        updated_stats = message_processor.get_stats()
        print(f"✓ Updated processor stats: {json.dumps(updated_stats, indent=2, default=str)}")

        # Shutdown processor
        await message_processor.shutdown()
        print("✓ Message processor shutdown complete")

    except Exception as e:
        print(f"✗ Message processor test failed: {e}")
        raise AssertionError("test_message_processor failed; see captured output")


async def test_configuration():
    """Test configuration loading."""
    print("\nTesting configuration...")

    try:
        print(f"✓ Service name: {config.service_name}")
        print(f"✓ Version: {config.version}")
        print(f"✓ Database URL: {config.database.url}")
        print(f"✓ Server: {config.server.host}:{config.server.port}")
        print(f"✓ Max workers: {config.processing.max_workers}")
        print(f"✓ Batch size: {config.processing.batch_size}")

        # Test channel configuration
        enabled_channels = [name for name in ["telegram", "email", "sms"] if config.is_channel_enabled(name)]
        print(f"✓ Enabled channels: {enabled_channels}")

        # Test rate limits
        for channel in ["telegram", "email", "sms"]:
            rate_limit = config.get_rate_limit_for_channel(channel)
            print(f"✓ {channel} rate limit: {rate_limit} messages/minute")

    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        raise AssertionError("test_configuration failed; see captured output")


async def main():
    """Run all tests."""
    print("=== Notification Service Infrastructure Tests ===\n")

    tests = [
        ("Configuration", test_configuration),
        ("Database Connection", test_database_connection),
        ("Message Queue", test_message_queue),
        ("Message Processor", test_message_processor),
    ]

    results = []

    for test_name, test_func in tests:
        print(f"Running {test_name} test...")
        try:
            await test_func()
            results.append((test_name, True))
        except Exception as e:
            print(f"✗ {test_name} test crashed: {e}")
            results.append((test_name, False))

        print()

    # Summary
    print("=== Test Results ===")
    passed = 0
    total = len(results)

    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1

    print(f"\nPassed: {passed}/{total}")

    if passed == total:
        print("🎉 All tests passed!")
        return 0
    else:
        print("❌ Some tests failed!")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
