"""
Notification Service Repository

Repository layer for notification service operations.
Provides data access methods for messages, delivery status, channel health, rate limits, and channel configs.
"""

import json
from datetime import UTC, datetime, timedelta
from typing import Any, Dict, List

from sqlalchemy import and_, cast, or_, text
from sqlalchemy.dialects.postgresql import ARRAY, TEXT
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.data.db.models.model_notification import (
    ChannelConfig,
    DeliveryStatus,
    Message,
    MessageDeliveryStatus,
    MessagePriority,
    MessageStatus,
    RateLimit,
)
from src.data.db.repos.repo_system_health import SystemHealthRepository
from src.notification.channels.base import ChannelHealth, ChannelHealthStatus
from src.notification.logger import setup_logger

_logger = setup_logger(__name__)


class MessageRepository:
    """Repository for message operations."""

    def __init__(self, session: Session):
        """
        Initialize the repository with a database session.

        Args:
            session: SQLAlchemy database session
        """
        self.session = session

    def create_message(self, message_data: Dict[str, Any]) -> Message:
        """
        Create a new message.

        Args:
            message_data: Dictionary with message data

        Returns:
            Created Message object

        Raises:
            IntegrityError: If message creation fails
        """
        try:
            # Filter message_data for valid model attributes
            import sqlalchemy as sa

            valid_attrs = {c.key for c in sa.inspect(Message).mapper.column_attrs}
            filtered_data = {k: v for k, v in message_data.items() if k in valid_attrs}

            message = Message(**filtered_data)
            self.session.add(message)
            self.session.flush()  # Get the ID without committing
            _logger.info("Created message %s with type %s", message.id, message.message_type)
            return message
        except IntegrityError:
            _logger.exception("Failed to create message:")
            raise

    def get_message(self, message_id: int) -> Message | None:
        """
        Get a message by ID.

        Args:
            message_id: Message ID

        Returns:
            Message object or None if not found
        """
        return self.session.query(Message).filter(Message.id == message_id).first()

    def list_messages(
        self,
        status: MessageStatus | None = None,
        priority: MessagePriority | None = None,
        recipient_id: str | None = None,
        message_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
        order_by: str = "created_at",
        order_desc: bool = True,
    ) -> List[Message]:
        """
        List messages with optional filtering.

        Args:
            status: Filter by status
            priority: Filter by priority
            recipient_id: Filter by recipient ID
            message_type: Filter by message type
            limit: Maximum number of results
            offset: Number of results to skip
            order_by: Field to order by
            order_desc: Order in descending order

        Returns:
            List of Message objects
        """
        query = self.session.query(Message)

        if status is not None:
            query = query.filter(Message.status == status.value)

        if priority is not None:
            query = query.filter(Message.priority == priority.value)

        if recipient_id is not None:
            query = query.filter(Message.recipient_id == recipient_id)

        if message_type is not None:
            query = query.filter(Message.message_type == message_type)

        # Apply ordering
        order_field = getattr(Message, order_by, Message.created_at)
        if order_desc:
            query = query.order_by(order_field.desc())
        else:
            query = query.order_by(order_field.asc())

        return query.offset(offset).limit(limit).all()

    def update_message(self, message_id: int, update_data: Dict[str, Any]) -> Message | None:
        """
        Update a message.

        Args:
            message_id: Message ID
            update_data: Dictionary with fields to update

        Returns:
            Updated Message object or None if not found
        """
        message = self.get_message(message_id)
        if not message:
            return None

        try:
            for key, value in update_data.items():
                if hasattr(message, key):
                    setattr(message, key, value)

            self.session.flush()
            _logger.info("Updated message %s", message.id)
            return message
        except Exception as e:
            _logger.error("Failed to update message %s: %s", message_id, e)
            raise

    def get_pending_messages(
        self,
        current_time: datetime,
        priority: MessagePriority | None = None,
        channels: List[str] | None = None,
        limit: int = 100,
    ) -> List[Message]:
        """
        Get pending messages that are ready for processing.

        Args:
            current_time: Current timestamp
            priority: Filter by priority
            channels: Filter by specific channels
            limit: Maximum number of results

        Returns:
            List of pending Message objects
        """
        query = self.session.query(Message).filter(
            and_(Message.status == MessageStatus.PENDING.value, Message.scheduled_for <= current_time)
        )

        if priority is not None:
            query = query.filter(Message.priority == priority.value)

        if channels:
            # Filter messages where ANY of the specified channels are present
            query = query.filter(Message.channels.overlap(cast(channels, ARRAY(TEXT))))

        # Order by priority (CRITICAL first) then by scheduled_for
        priority_order = text(
            "CASE priority WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 WHEN 'NORMAL' THEN 3 WHEN 'LOW' THEN 4 END"
        )

        return query.order_by(priority_order, Message.scheduled_for.asc()).limit(limit).all()

    def get_failed_messages_for_retry(
        self, current_time: datetime, retry_delay_minutes: int = 5, limit: int = 50, channels: List[str] | None = None
    ) -> List[Message]:
        """
        Get failed messages that can be retried.

        Args:
            current_time: Current timestamp
            retry_delay_minutes: Minimum delay before retry
            limit: Maximum number of results
            channels: Optional list of channels to filter by

        Returns:
            List of failed Message objects ready for retry
        """
        retry_cutoff = current_time - timedelta(minutes=retry_delay_minutes)

        query = self.session.query(Message).filter(
            and_(
                Message.status == MessageStatus.FAILED.value,
                Message.retry_count < Message.max_retries,
                or_(Message.processed_at.is_(None), Message.processed_at <= retry_cutoff),
            )
        )

        if channels:
            query = query.filter(Message.channels.overlap(cast(channels, ARRAY(TEXT))))

        return (
            query.order_by(Message.processed_at.asc())
            .limit(limit)
            .all()
        )

    def cleanup_old_messages(self, days_to_keep: int = 30) -> int:
        """
        Clean up old delivered messages.

        Args:
            days_to_keep: Number of days of messages to keep

        Returns:
            Number of messages deleted
        """
        cutoff_date = datetime.now(UTC) - timedelta(days=days_to_keep)

        deleted_count = (
            self.session.query(Message)
            .filter(and_(Message.created_at < cutoff_date, Message.status == MessageStatus.DELIVERED.value))
            .delete()
        )

        _logger.info("Cleaned up %s old messages", deleted_count)
        return deleted_count

    def get_queue_health_for_channels(self, channels: List[str]) -> Dict[str, Any]:
        """
        Get queue health metrics for specific channels.

        Args:
            channels: List of channel names to monitor (e.g., ["telegram"], ["email", "sms"])

        Returns:
            Dictionary with queue health metrics:
            - pending: Count of pending messages
            - processing: Count of messages currently processing
            - failed_last_hour: Count of failures in last hour
            - delivered_last_hour: Count of deliveries in last hour
            - stuck_messages: Count of messages stuck in processing
        """
        from sqlalchemy import func

        current_time = datetime.now(UTC)
        one_hour_ago = current_time - timedelta(hours=1)
        five_min_ago = current_time - timedelta(minutes=5)

        # Build channel filters (messages where ANY of the specified channels are present)
        channel_filters = [Message.channels.contains([ch]) for ch in channels]

        if not channel_filters:
            # No channels specified, return empty metrics
            return {"pending": 0, "processing": 0, "failed_last_hour": 0, "delivered_last_hour": 0, "stuck_messages": 0}

        # Build channel filters (messages where ANY of the specified channels are present)
        pending_count = (
            self.session.query(func.count(Message.id))
            .filter(
                Message.status == MessageStatus.PENDING.value, Message.channels.overlap(cast(channels, ARRAY(TEXT)))
            )
            .scalar()
            or 0
        )

        # Processing count
        processing_count = (
            self.session.query(func.count(Message.id))
            .filter(
                Message.status == MessageStatus.PROCESSING.value, Message.channels.overlap(cast(channels, ARRAY(TEXT)))
            )
            .scalar()
            or 0
        )

        # Failed in last hour
        failed_last_hour = (
            self.session.query(func.count(Message.id))
            .filter(
                Message.status == MessageStatus.FAILED.value,
                Message.created_at >= one_hour_ago,
                Message.channels.overlap(cast(channels, ARRAY(TEXT))),
            )
            .scalar()
            or 0
        )

        # Delivered in last hour
        delivered_last_hour = (
            self.session.query(func.count(Message.id))
            .filter(
                Message.status == MessageStatus.DELIVERED.value,
                Message.processed_at >= one_hour_ago,
                Message.channels.overlap(cast(channels, ARRAY(TEXT))),
            )
            .scalar()
            or 0
        )

        # Stuck messages (processing for > 5 minutes)
        stuck_messages = (
            self.session.query(func.count(Message.id))
            .filter(
                Message.status == MessageStatus.PROCESSING.value,
                Message.created_at < five_min_ago,
                Message.channels.overlap(cast(channels, ARRAY(TEXT))),
            )
            .scalar()
            or 0
        )

        return {
            "pending": pending_count,
            "processing": processing_count,
            "failed_last_hour": failed_last_hour,
            "delivered_last_hour": delivered_last_hour,
            "stuck_messages": stuck_messages,
        }

    def _claim_pending_messages(self, limit: int, lock_instance_id: str, channels: List[str] | None) -> List[Message]:
        """
        Atomically lock up to ``limit`` due PENDING messages for ``lock_instance_id``.

        The single copy of the claim SQL, shared by ``OptimizedMessageRepository`` (a second copy
        drifted once and silently stopped delivery). Locks older than 5 minutes count as stale.
        Errors propagate; callers decide whether to re-raise or roll back.

        Args:
            limit: Maximum number of messages to claim.
            lock_instance_id: Identifier of the claiming instance.
            channels: Only claim messages addressed to at least one of these channels.

        Returns:
            Claimed messages, priority first then oldest ``scheduled_for``.
        """
        current_time = datetime.now(UTC)
        # Constant SQL fragment (no user input); the channel list itself is a bound parameter.
        channel_condition = "AND channels && CAST(:channels AS TEXT[])" if channels else ""
        query = text(f"""
            UPDATE msg_messages
            SET locked_by = :lock_instance_id,
                locked_at = :current_time
            WHERE id IN (
                SELECT id FROM msg_messages
                WHERE status = 'PENDING'
                AND scheduled_for <= :current_time
                {channel_condition}
                AND (
                    locked_by IS NULL
                    OR locked_at < :stale_threshold
                )
                ORDER BY
                    CASE priority
                        WHEN 'CRITICAL' THEN 1
                        WHEN 'HIGH' THEN 2
                        WHEN 'NORMAL' THEN 3
                        WHEN 'LOW' THEN 4
                    END,
                    scheduled_for ASC
                LIMIT :limit
                FOR UPDATE SKIP LOCKED
            )
            RETURNING *
        """)
        params: Dict[str, Any] = {
            "lock_instance_id": lock_instance_id,
            "current_time": current_time,
            "stale_threshold": current_time - timedelta(minutes=5),
            "limit": limit,
        }
        if channels:
            params["channels"] = channels

        messages = []
        for row in self.session.execute(query, params):
            message = Message()
            for column in row._mapping.keys():
                setattr(message, column, row._mapping[column])
            messages.append(message)

        if messages:
            _logger.info("Claimed %s messages for processing by instance %s", len(messages), lock_instance_id)
        return messages

    def get_pending_messages_with_lock(
        self, limit: int = 10, lock_instance_id: str | None = None, channels: List[str] | None = None
    ) -> List[Message]:
        """
        Get pending messages with distributed locking for database-centric processing.

        This method atomically claims messages for processing by a specific instance,
        preventing multiple notification service instances from processing the same message.

        Args:
            limit: Maximum number of messages to claim
            lock_instance_id: Unique identifier for the processing instance
            channels: Filter by specific channels

        Returns:
            List of Message objects claimed for processing
        """
        if not lock_instance_id:
            raise ValueError("lock_instance_id is required for distributed processing")

        try:
            return self._claim_pending_messages(limit, lock_instance_id, channels)
        except Exception:
            _logger.exception("Error claiming messages with lock:")
            # Re-raise so the enclosing UoW can roll back the session.
            # Returning [] here would leave the session in a needs-rollback state
            # and cause PendingRollbackError on the subsequent commit.
            raise

    def release_message_lock(self, message_id: int, lock_instance_id: str) -> bool:
        """
        Release the lock on a message after processing.

        Args:
            message_id: Message ID to unlock
            lock_instance_id: Instance ID that owns the lock

        Returns:
            True if lock was released, False otherwise
        """
        try:
            updated_rows = (
                self.session.query(Message)
                .filter(and_(Message.id == message_id, Message.locked_by == lock_instance_id))
                .update({"locked_by": None, "locked_at": None})
            )

            if updated_rows > 0:
                _logger.debug("Released lock on message %s", message_id)
                return True
            else:
                _logger.warning("Could not release lock on message %s (not owned by %s)", message_id, lock_instance_id)
                return False

        except Exception as e:
            _logger.error("Error releasing lock on message %s: %s", message_id, e)
            return False

    def cleanup_stale_locks(self, stale_threshold_minutes: int = 5) -> int:
        """
        Clean up stale message locks from failed or crashed instances.

        Args:
            stale_threshold_minutes: Minutes after which a lock is considered stale

        Returns:
            Number of stale locks cleaned up
        """
        try:
            stale_threshold = datetime.now(UTC) - timedelta(minutes=stale_threshold_minutes)

            updated_rows = (
                self.session.query(Message)
                .filter(and_(Message.locked_by.isnot(None), Message.locked_at < stale_threshold))
                .update({"locked_by": None, "locked_at": None})
            )

            if updated_rows > 0:
                _logger.info("Cleaned up %s stale message locks", updated_rows)

            return updated_rows

        except Exception:
            _logger.exception("Error cleaning up stale locks:")
            return 0


class DeliveryStatusRepository:
    """Repository for delivery status operations."""

    def __init__(self, session: Session):
        """
        Initialize the repository with a database session.

        Args:
            session: SQLAlchemy database session
        """
        self.session = session

    def create_delivery_status(self, status_data: Dict[str, Any]) -> MessageDeliveryStatus:
        """
        Create a new delivery status.

        Args:
            status_data: Dictionary with delivery status data

        Returns:
            Created MessageDeliveryStatus object
        """
        try:
            delivery_status = MessageDeliveryStatus(**status_data)
            self.session.add(delivery_status)
            self.session.flush()
            _logger.info("Created delivery status %s for message %s", delivery_status.id, delivery_status.message_id)
            return delivery_status
        except IntegrityError:
            _logger.exception("Failed to create delivery status:")
            raise

    def ensure_pending_deliveries(self, message_id: int, channels: List[str]) -> List[MessageDeliveryStatus]:
        """
        Make sure the message has one msg_delivery_status row per requested channel.

        Per-channel consumers (claim_pending_deliveries) only ever see a message through
        these rows, so every enqueue path must create them. Idempotent: channels that
        already have a row (from an earlier call, or created by the database itself on
        insert) are left alone, so no channel ends up with two rows and is delivered twice.

        Args:
            message_id: The msg_messages row the deliveries belong to.
            channels: Channel names the message was queued for.

        Returns:
            The newly created rows (empty if every channel already had one).
        """
        existing = {d.channel for d in self.get_delivery_statuses_by_message(message_id)}
        created = []
        for channel in dict.fromkeys(channels):
            if channel in existing:
                continue
            created.append(
                self.create_delivery_status(
                    {"message_id": message_id, "channel": channel, "status": DeliveryStatus.PENDING.value}
                )
            )
        return created

    def get_delivery_status(self, status_id: int) -> MessageDeliveryStatus | None:
        """
        Get a delivery status by ID.

        Args:
            status_id: Delivery status ID

        Returns:
            MessageDeliveryStatus object or None if not found
        """
        return self.session.query(MessageDeliveryStatus).filter(MessageDeliveryStatus.id == status_id).first()

    def get_delivery_statuses_by_message(self, message_id: int) -> List[MessageDeliveryStatus]:
        """
        Get all delivery statuses for a message.

        Args:
            message_id: Message ID

        Returns:
            List of MessageDeliveryStatus objects
        """
        return (
            self.session.query(MessageDeliveryStatus)
            .filter(MessageDeliveryStatus.message_id == message_id)
            .order_by(MessageDeliveryStatus.created_at.desc())
            .all()
        )

    def update_delivery_status(self, status_id: int, update_data: Dict[str, Any]) -> MessageDeliveryStatus | None:
        """
        Update a delivery status.

        Args:
            status_id: Delivery status ID
            update_data: Dictionary with fields to update

        Returns:
            Updated MessageDeliveryStatus object or None if not found
        """
        delivery_status = self.get_delivery_status(status_id)
        if not delivery_status:
            return None

        try:
            for key, value in update_data.items():
                if hasattr(delivery_status, key):
                    setattr(delivery_status, key, value)

            self.session.flush()
            _logger.info("Updated delivery status %s", delivery_status.id)
            return delivery_status
        except Exception as e:
            _logger.error("Failed to update delivery status %s: %s", status_id, e)
            raise

    def claim_pending_deliveries(
        self, channels: List[str], limit: int = 10, stale_minutes: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Atomically claim per-channel delivery rows for the given channels.

        Scoped to msg_delivery_status rather than the whole msg_messages row, so a
        message requesting multiple channels (e.g. ["telegram", "email"]) is consumed
        independently by each channel's own service instead of being fully claimed by
        whichever service's overlap match on the message row fires first -- see
        monitoring.txt, 2026-09-02 "Channel instance not available: telegram".

        Claims rows that are PENDING, or SENT but stuck past `stale_minutes` (a
        consumer claimed the row then crashed before writing back DELIVERED/FAILED),
        transitioning them to SENT as the "claimed, attempting delivery" marker --
        reusing the existing DeliveryStatus enum instead of adding separate lock
        columns to this table.

        Args:
            channels: Channel names this consumer can deliver (e.g. ["telegram"]).
            limit: Maximum number of rows to claim.
            stale_minutes: Minutes after which a SENT row is considered abandoned.

        Returns:
            List of dicts with the delivery row id/channel plus the message fields
            needed to attempt delivery (content, metadata, recipient, etc.).
        """
        current_time = datetime.now(UTC)
        stale_threshold = current_time - timedelta(minutes=stale_minutes)

        try:
            query = text("""
                UPDATE msg_delivery_status
                SET status = 'SENT', updated_at = :current_time
                WHERE id IN (
                    SELECT ds.id
                    FROM msg_delivery_status ds
                    JOIN msg_messages m ON m.id = ds.message_id
                    WHERE ds.channel = ANY(CAST(:channels AS TEXT[]))
                      AND (
                          ds.status = 'PENDING'
                          OR (ds.status = 'SENT' AND ds.updated_at < :stale_threshold)
                      )
                      AND m.scheduled_for <= :current_time
                      AND m.status != 'CANCELLED'
                    ORDER BY
                        CASE m.priority
                            WHEN 'CRITICAL' THEN 1
                            WHEN 'HIGH' THEN 2
                            WHEN 'NORMAL' THEN 3
                            WHEN 'LOW' THEN 4
                        END,
                        m.scheduled_for ASC
                    LIMIT :limit
                    FOR UPDATE OF ds SKIP LOCKED
                )
                RETURNING id, message_id, channel
            """)

            params = {
                "channels": channels,
                "current_time": current_time,
                "stale_threshold": stale_threshold,
                "limit": limit,
            }
            claimed_rows = self.session.execute(query, params).fetchall()

            if not claimed_rows:
                return []

            message_ids = list({row.message_id for row in claimed_rows})
            messages = {m.id: m for m in self.session.query(Message).filter(Message.id.in_(message_ids)).all()}

            results: List[Dict[str, Any]] = []
            for row in claimed_rows:
                message = messages.get(row.message_id)
                if message is None:
                    # Shouldn't happen (FK to msg_messages), but don't let one bad row drop the rest.
                    _logger.warning("Claimed delivery %s references missing message %s", row.id, row.message_id)
                    continue
                results.append(
                    {
                        "delivery_status_id": row.id,
                        "message_id": row.message_id,
                        "channel": row.channel,
                        "message_type": message.message_type,
                        "priority": message.priority,
                        "recipient_id": message.recipient_id,
                        "content": message.content,
                        "message_metadata": message.message_metadata,
                        "scheduled_for": message.scheduled_for,
                        "retry_count": message.retry_count,
                        "max_retries": message.max_retries,
                    }
                )

            if results:
                _logger.info("Claimed %s deliveries for channels %s", len(results), channels)

            return results

        except Exception:
            _logger.exception("Error claiming pending deliveries:")
            # Re-raise so the enclosing UoW rolls back rather than committing a
            # session left in a needs-rollback state.
            raise

    def record_delivery_result(
        self,
        delivery_status_id: int,
        status: str,
        error_message: str | None = None,
        response_time_ms: int | None = None,
        external_id: str | None = None,
    ) -> Message | None:
        """
        Record the outcome of one channel's delivery attempt and roll it up to the
        parent message's overall status.

        A message can request several channels (e.g. ["telegram", "email"]); each is
        now delivered independently by whichever consumer owns that channel (see
        claim_pending_deliveries). The parent Message.status only becomes terminal
        once every one of its per-channel msg_delivery_status rows is terminal:
        DELIVERED if at least one channel succeeded, FAILED if none did. While some
        channels are still PENDING/SENT, Message.status is left at PROCESSING so it
        isn't mistaken for done and isn't re-claimed by the whole-message overlap
        path (get_pending_messages_with_lock) older callers still use.

        Args:
            delivery_status_id: The msg_delivery_status row to update.
            status: New DeliveryStatus value ("DELIVERED", "FAILED", ...).
            error_message: Error detail when status is a failure.
            response_time_ms: Optional delivery latency.
            external_id: Optional provider message id.

        Returns:
            The updated parent Message, or None if the delivery row wasn't found.
        """
        delivery = self.get_delivery_status(delivery_status_id)
        if not delivery:
            _logger.warning("record_delivery_result: delivery status %s not found", delivery_status_id)
            return None

        update_data: Dict[str, Any] = {"status": status}
        if status == DeliveryStatus.DELIVERED.value:
            update_data["delivered_at"] = datetime.now(UTC)
        if error_message is not None:
            update_data["error_message"] = error_message
        if response_time_ms is not None:
            update_data["response_time_ms"] = response_time_ms
        if external_id is not None:
            update_data["external_id"] = external_id

        self.update_delivery_status(delivery_status_id, update_data)

        message_id = delivery.message_id
        sibling_statuses = [d.status for d in self.get_delivery_statuses_by_message(message_id)]

        terminal = {DeliveryStatus.DELIVERED.value, DeliveryStatus.FAILED.value, DeliveryStatus.BOUNCED.value}
        if not all(s in terminal for s in sibling_statuses):
            rollup_status = MessageStatus.PROCESSING.value
        elif any(s == DeliveryStatus.DELIVERED.value for s in sibling_statuses):
            rollup_status = MessageStatus.DELIVERED.value
        else:
            rollup_status = MessageStatus.FAILED.value

        message = self.session.query(Message).filter(Message.id == message_id).first()
        if message is None:
            return None

        message.status = rollup_status
        message.processed_at = datetime.now(UTC)
        if rollup_status == MessageStatus.FAILED.value and error_message:
            message.last_error = error_message
        self.session.flush()

        return message

    def record_delivery_success(
        self,
        delivery_status_id: int,
        response_time_ms: int | None = None,
        external_id: str | None = None,
    ) -> Message | None:
        """Convenience wrapper: record a successful per-channel delivery attempt."""
        return self.record_delivery_result(
            delivery_status_id,
            DeliveryStatus.DELIVERED.value,
            response_time_ms=response_time_ms,
            external_id=external_id,
        )

    def record_delivery_failure(
        self, delivery_status_id: int, error_message: str, permanent: bool = False
    ) -> Message | None:
        """
        Record a failed per-channel delivery attempt.

        Retries just this channel -- the same immediate-retry-on-next-poll
        behaviour the old whole-message claim path used -- while the parent
        message's shared retry_count/max_retries budget allows it, or marks
        this channel terminally FAILED (rolling up the parent message's
        status via record_delivery_result) once that budget is exhausted.
        The retry budget stays per-message rather than per-channel, same as
        before this method existed: one shared counter across all of a
        message's channels.

        Args:
            delivery_status_id: The msg_delivery_status row that failed.
            error_message: Error description.
            permanent: Skip the retry budget and go straight to terminal FAILED
                (e.g. a missing/invalid recipient -- retrying won't help).

        Returns:
            The (possibly updated) parent Message, or None if not found.
        """
        delivery = self.get_delivery_status(delivery_status_id)
        if not delivery:
            _logger.warning("record_delivery_failure: delivery status %s not found", delivery_status_id)
            return None

        message = self.session.query(Message).filter(Message.id == delivery.message_id).first()
        if message is None:
            return None

        if not permanent and message.retry_count < message.max_retries:
            self.update_delivery_status(delivery_status_id, {"status": DeliveryStatus.PENDING.value})
            message.retry_count += 1
            message.last_error = error_message
            self.session.flush()
            _logger.warning(
                "Delivery %s (message %s) failed, retry %s/%s: %s",
                delivery_status_id,
                message.id,
                message.retry_count,
                message.max_retries,
                error_message,
            )
            return message

        return self.record_delivery_result(delivery_status_id, DeliveryStatus.FAILED.value, error_message=error_message)

    def get_delivery_statistics(self, channel: str | None = None, days: int = 30) -> Dict[str, Any]:
        """
        Get delivery statistics for a time period.

        Args:
            channel: Filter by channel
            days: Number of days to look back

        Returns:
            Dictionary with statistics
        """
        cutoff_date = datetime.now(UTC) - timedelta(days=days)

        query = self.session.query(MessageDeliveryStatus).filter(MessageDeliveryStatus.created_at >= cutoff_date)

        if channel is not None:
            query = query.filter(MessageDeliveryStatus.channel == channel)

        # Get counts by status
        status_counts = {}
        for status in DeliveryStatus:
            count = query.filter(MessageDeliveryStatus.status == status.value).count()
            status_counts[status.value] = count

        # Get total count
        total_count = query.count()

        # Get average response time for delivered messages
        delivered_statuses = query.filter(
            and_(
                MessageDeliveryStatus.status == DeliveryStatus.DELIVERED.value,
                MessageDeliveryStatus.response_time_ms.isnot(None),
            )
        ).all()

        avg_response_time = None
        if delivered_statuses:
            response_times = [ds.response_time_ms for ds in delivered_statuses if ds.response_time_ms is not None]
            if response_times:
                avg_response_time = sum(response_times) / len(response_times)

        return {
            "total_deliveries": total_count,
            "status_counts": status_counts,
            "average_response_time_ms": avg_response_time,
            "period_days": days,
            "channel": channel,
        }

    def get_channel_delivery_rates(
        self, cutoff_date: datetime, channel: str | None = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Get delivery rates grouped by channel.

        Args:
            cutoff_date: Only include deliveries after this date
            channel: Filter by specific channel

        Returns:
            Dictionary with channel delivery rates
        """
        query = self.session.query(MessageDeliveryStatus).filter(MessageDeliveryStatus.created_at >= cutoff_date)

        if channel:
            query = query.filter(MessageDeliveryStatus.channel == channel)

        # Group by channel and calculate rates
        from sqlalchemy import case, func

        channel_stats = (
            self.session.query(
                MessageDeliveryStatus.channel,
                func.count(MessageDeliveryStatus.id).label("total_attempts"),
                func.sum(
                    case((MessageDeliveryStatus.status == DeliveryStatus.DELIVERED.value, 1), else_=0)
                ).label("successful_attempts"),
                func.avg(
                    case(
                        (
                            MessageDeliveryStatus.status == DeliveryStatus.DELIVERED.value,
                            MessageDeliveryStatus.response_time_ms,
                        ),
                        else_=None,
                    )
                ).label("avg_response_time"),
            )
            .filter(MessageDeliveryStatus.created_at >= cutoff_date)
            .group_by(MessageDeliveryStatus.channel)
        )

        if channel:
            channel_stats = channel_stats.filter(MessageDeliveryStatus.channel == channel)

        results = {}
        for row in channel_stats.all():
            success_rate = row.successful_attempts / row.total_attempts if row.total_attempts > 0 else 0.0

            results[row.channel] = {
                "total_attempts": row.total_attempts,
                "successful_attempts": row.successful_attempts,
                "failed_attempts": row.total_attempts - row.successful_attempts,
                "success_rate": success_rate,
                "avg_response_time_ms": float(row.avg_response_time) if row.avg_response_time else None,
            }

        return results

    def get_user_delivery_rates(self, user_id: str, cutoff_date: datetime) -> Dict[str, Any]:
        """
        Get delivery rates for a specific user.

        Args:
            user_id: User ID to analyze
            cutoff_date: Only include deliveries after this date

        Returns:
            Dictionary with user delivery statistics. Deliveries are the per-channel delivery rows of the
            user's messages (matched on ``Message.recipient_id``); ``success_rate`` is delivered rows over all
            rows, the same definition as ``get_delivery_rates``. Pending/sent rows count in neither
            ``successful_deliveries`` nor ``failed_deliveries``.
        """
        from sqlalchemy import case, func

        delivered = MessageDeliveryStatus.status == DeliveryStatus.DELIVERED.value
        failed = MessageDeliveryStatus.status.in_([DeliveryStatus.FAILED.value, DeliveryStatus.BOUNCED.value])

        row = (
            self.session.query(
                func.count(func.distinct(Message.id)).label("total_messages"),
                func.count(MessageDeliveryStatus.id).label("total_attempts"),
                func.sum(case((delivered, 1), else_=0)).label("successful"),
                func.sum(case((failed, 1), else_=0)).label("failed"),
                func.avg(case((delivered, MessageDeliveryStatus.response_time_ms), else_=None)).label("avg_response_time"),
            )
            .join(Message, Message.id == MessageDeliveryStatus.message_id)
            .filter(Message.recipient_id == user_id, MessageDeliveryStatus.created_at >= cutoff_date)
            .one()
        )

        total_attempts = int(row.total_attempts or 0)
        successful = int(row.successful or 0)
        return {
            "user_id": user_id,
            "total_messages": int(row.total_messages or 0),
            "total_attempts": total_attempts,
            "successful_deliveries": successful,
            "failed_deliveries": int(row.failed or 0),
            "success_rate": successful / total_attempts if total_attempts else 0.0,
            "avg_response_time_ms": float(row.avg_response_time) if row.avg_response_time is not None else None,
        }

    def get_response_time_data(self, cutoff_date: datetime, channel: str | None = None) -> List[int]:
        """
        Get response time data for analysis.

        Args:
            cutoff_date: Only include deliveries after this date
            channel: Filter by specific channel

        Returns:
            List of response times in milliseconds
        """
        query = self.session.query(MessageDeliveryStatus.response_time_ms).filter(
            and_(
                MessageDeliveryStatus.created_at >= cutoff_date,
                MessageDeliveryStatus.status == DeliveryStatus.DELIVERED.value,
                MessageDeliveryStatus.response_time_ms.isnot(None),
            )
        )

        if channel:
            query = query.filter(MessageDeliveryStatus.channel == channel)

        response_times = [row.response_time_ms for row in query.all()]
        return response_times

    def get_time_series_data(
        self, cutoff_date: datetime, granularity: str = "daily", channel: str | None = None
    ) -> List[Dict[str, Any]]:
        """
        Get time series data for trend analysis.

        Args:
            cutoff_date: Only include deliveries after this date
            granularity: Time granularity (hourly, daily, weekly, monthly)
            channel: Filter by specific channel

        Returns:
            List of time series data points
        """
        from sqlalchemy import case, func

        # Determine date truncation based on granularity
        if granularity == "hourly":
            date_trunc = func.date_trunc("hour", MessageDeliveryStatus.created_at)
        elif granularity == "daily":
            date_trunc = func.date_trunc("day", MessageDeliveryStatus.created_at)
        elif granularity == "weekly":
            date_trunc = func.date_trunc("week", MessageDeliveryStatus.created_at)
        else:  # monthly
            date_trunc = func.date_trunc("month", MessageDeliveryStatus.created_at)

        query = (
            self.session.query(
                date_trunc.label("time_period"),
                func.count(MessageDeliveryStatus.id).label("total_attempts"),
                func.sum(
                    case((MessageDeliveryStatus.status == DeliveryStatus.DELIVERED.value, 1), else_=0)
                ).label("successful_attempts"),
                func.avg(
                    case(
                        (
                            MessageDeliveryStatus.status == DeliveryStatus.DELIVERED.value,
                            MessageDeliveryStatus.response_time_ms,
                        ),
                        else_=None,
                    )
                ).label("avg_response_time"),
            )
            .filter(MessageDeliveryStatus.created_at >= cutoff_date)
            .group_by(date_trunc)
            .order_by(date_trunc)
        )

        if channel:
            query = query.filter(MessageDeliveryStatus.channel == channel)

        results = []
        for row in query.all():
            success_rate = row.successful_attempts / row.total_attempts if row.total_attempts > 0 else 0.0

            results.append(
                {
                    "timestamp": row.time_period.isoformat(),
                    "total_attempts": row.total_attempts,
                    "successful_attempts": row.successful_attempts,
                    "success_rate": success_rate,
                    "avg_response_time_ms": float(row.avg_response_time) if row.avg_response_time else None,
                }
            )

        return results

    def get_active_channels(self, cutoff_date: datetime) -> List[str]:
        """
        Get list of active channels.

        Args:
            cutoff_date: Only include channels active after this date

        Returns:
            List of channel names
        """
        channels = (
            self.session.query(MessageDeliveryStatus.channel)
            .filter(MessageDeliveryStatus.created_at >= cutoff_date)
            .distinct()
            .all()
        )

        return [row.channel for row in channels]


class RateLimitRepository:
    """Repository for rate limit operations."""

    def __init__(self, session: Session):
        """
        Initialize the repository with a database session.

        Args:
            session: SQLAlchemy database session
        """
        self.session = session

    def create_or_update_rate_limit(self, rate_limit_data: Dict[str, Any]) -> RateLimit:
        """
        Create or update rate limit.

        Args:
            rate_limit_data: Dictionary with rate limit data

        Returns:
            RateLimit object
        """
        user_id = rate_limit_data.get("user_id")
        channel = rate_limit_data.get("channel")

        if not user_id or not channel:
            raise ValueError("User ID and channel are required")

        # Try to get existing rate limit
        rate_limit = (
            self.session.query(RateLimit)
            .filter(and_(RateLimit.user_id == user_id, RateLimit.channel == channel))
            .first()
        )

        try:
            if rate_limit:
                # Update existing record
                for key, value in rate_limit_data.items():
                    if hasattr(rate_limit, key):
                        setattr(rate_limit, key, value)
            else:
                # Create new record
                rate_limit = RateLimit(**rate_limit_data)
                self.session.add(rate_limit)

            self.session.flush()
            _logger.info("Updated rate limit for user %s, channel %s", user_id, channel)
            return rate_limit
        except Exception as e:
            _logger.error("Failed to update rate limit for user %s, channel %s: %s", user_id, channel, e)
            raise

    def get_rate_limit(self, user_id: str, channel: str) -> RateLimit | None:
        """
        Get rate limit for user and channel.

        Args:
            user_id: User ID
            channel: Channel name

        Returns:
            RateLimit object or None if not found
        """
        return (
            self.session.query(RateLimit)
            .filter(and_(RateLimit.user_id == user_id, RateLimit.channel == channel))
            .first()
        )

    def check_and_consume_token(self, user_id: str, channel: str, default_config: Dict[str, Any]) -> bool:
        """
        Check if user has tokens available and consume one if available.

        Args:
            user_id: User ID
            channel: Channel name
            default_config: Default rate limit configuration

        Returns:
            True if token was consumed, False if rate limited
        """
        current_time = datetime.now(UTC)

        # Get or create rate limit
        rate_limit = self.get_rate_limit(user_id, channel)
        if not rate_limit:
            rate_limit = self.create_or_update_rate_limit(
                {
                    "user_id": user_id,
                    "channel": channel,
                    "tokens": default_config.get("max_tokens", 60),
                    "max_tokens": default_config.get("max_tokens", 60),
                    "refill_rate": default_config.get("refill_rate", 60),
                    "last_refill": current_time,
                }
            )

        # Refill tokens based on time elapsed
        rate_limit.refill_tokens(current_time)

        # Try to consume a token
        if rate_limit.consume_token():
            self.session.flush()
            return True

        return False


class ChannelConfigRepository:
    """Repository for channel configuration operations."""

    def __init__(self, session: Session):
        """
        Initialize the repository with a database session.

        Args:
            session: SQLAlchemy database session
        """
        self.session = session

    def create_channel_config(self, config_data: Dict[str, Any]) -> ChannelConfig:
        """
        Create a new channel configuration.

        Args:
            config_data: Dictionary with channel config data

        Returns:
            Created ChannelConfig object
        """
        try:
            config = ChannelConfig(**config_data)
            self.session.add(config)
            self.session.flush()
            _logger.info("Created channel config for %s", config.channel)
            return config
        except IntegrityError:
            _logger.exception("Failed to create channel config:")
            raise

    def get_channel_config(self, channel: str) -> ChannelConfig | None:
        """
        Get channel configuration by channel name.

        Args:
            channel: Channel name

        Returns:
            ChannelConfig object or None if not found
        """
        return self.session.query(ChannelConfig).filter(ChannelConfig.channel == channel).first()

    def list_channel_configs(self, enabled_only: bool = False) -> List[ChannelConfig]:
        """
        List channel configurations.

        Args:
            enabled_only: Only return enabled channels

        Returns:
            List of ChannelConfig objects
        """
        query = self.session.query(ChannelConfig)

        if enabled_only:
            query = query.filter(ChannelConfig.enabled)

        return query.order_by(ChannelConfig.channel.asc()).all()

    def update_channel_config(self, channel: str, update_data: Dict[str, Any]) -> ChannelConfig | None:
        """
        Update channel configuration.

        Args:
            channel: Channel name
            update_data: Dictionary with fields to update

        Returns:
            Updated ChannelConfig object or None if not found
        """
        config = self.get_channel_config(channel)
        if not config:
            return None

        try:
            for key, value in update_data.items():
                if hasattr(config, key):
                    setattr(config, key, value)

            self.session.flush()
            _logger.info("Updated channel config for %s", channel)
            return config
        except Exception as e:
            _logger.error("Failed to update channel config for %s: %s", channel, e)
            raise

    def delete_channel_config(self, channel: str) -> bool:
        """
        Delete channel configuration.

        Args:
            channel: Channel name

        Returns:
            True if deleted, False if not found
        """
        config = self.get_channel_config(channel)
        if not config:
            return False

        try:
            self.session.delete(config)
            _logger.info("Deleted channel config for %s", channel)
            return True
        except Exception as e:
            _logger.error("Failed to delete channel config for %s: %s", channel, e)
            raise

    def get_enabled_channels(self) -> List[str]:
        """
        Get list of enabled channel names.

        Returns:
            List of enabled channel names
        """
        channels = self.session.query(ChannelConfig.channel).filter(ChannelConfig.enabled).all()

        return [channel[0] for channel in channels]


class NotificationRepository:
    """Unified repository for all notification service operations."""

    def __init__(self, session: Session, use_optimized: bool = True):
        """
        Initialize the unified repository with a database session.

        Args:
            session: SQLAlchemy database session
            use_optimized: Whether to use optimized repository implementations
        """
        self.session = session

        self.messages: MessageRepository
        self.delivery_status: DeliveryStatusRepository
        self.rate_limits: RateLimitRepository
        if use_optimized:
            # Deferred import: database_optimization subclasses the repositories defined in this module.
            from src.notification.service.database_optimization import (
                OptimizedDeliveryStatusRepository,
                OptimizedMessageRepository,
                OptimizedRateLimitRepository,
            )

            # Use optimized implementations for better performance
            self.messages = OptimizedMessageRepository(session)
            self.delivery_status = OptimizedDeliveryStatusRepository(session)
            self.rate_limits = OptimizedRateLimitRepository(session)
            # Keep standard implementations for these
            self.channel_configs = ChannelConfigRepository(session)
        else:
            # Use standard implementations
            self.messages = MessageRepository(session)
            self.delivery_status = DeliveryStatusRepository(session)
            self.rate_limits = RateLimitRepository(session)
            self.channel_configs = ChannelConfigRepository(session)

        # Always include system health for channel health monitoring
        self.system_health = SystemHealthRepository(session)

    # ---------- Message Delegation ----------
    def create_message(self, message_data: Dict[str, Any]) -> Message:
        return self.messages.create_message(message_data)

    def get_message(self, message_id: int) -> Message | None:
        return self.messages.get_message(message_id)

    def list_messages(self, **kwargs) -> List[Message]:
        return self.messages.list_messages(**kwargs)

    def update_message(self, message_id: int, update_data: Dict[str, Any]) -> Message | None:
        return self.messages.update_message(message_id, update_data)

    def get_pending_messages(self, current_time: datetime, **kwargs) -> List[Message]:
        return self.messages.get_pending_messages(current_time, **kwargs)

    def get_failed_messages_for_retry(self, current_time: datetime, **kwargs) -> List[Message]:
        return self.messages.get_failed_messages_for_retry(current_time, **kwargs)

    def cleanup_old_messages(self, days_to_keep: int = 30) -> int:
        return self.messages.cleanup_old_messages(days_to_keep)

    def release_message_lock(self, message_id: int, lock_instance_id: str) -> bool:
        return self.messages.release_message_lock(message_id, lock_instance_id)

    def cleanup_stale_locks(self, stale_threshold_minutes: int = 5) -> int:
        return self.messages.cleanup_stale_locks(stale_threshold_minutes)

    def get_pending_messages_with_lock(self, **kwargs) -> List[Message]:
        return self.messages.get_pending_messages_with_lock(**kwargs)

    # ---------- Delivery Status Delegation ----------
    def create_delivery_status(self, status_data: Dict[str, Any]) -> MessageDeliveryStatus:
        return self.delivery_status.create_delivery_status(status_data)

    def ensure_pending_deliveries(self, message_id: int, channels: List[str]) -> List[MessageDeliveryStatus]:
        return self.delivery_status.ensure_pending_deliveries(message_id, channels)

    def claim_pending_deliveries(self, channels: List[str], **kwargs) -> List[Dict[str, Any]]:
        return self.delivery_status.claim_pending_deliveries(channels, **kwargs)

    def record_delivery_result(self, delivery_status_id: int, status: str, **kwargs) -> Message | None:
        return self.delivery_status.record_delivery_result(delivery_status_id, status, **kwargs)

    def record_delivery_success(self, delivery_status_id: int, **kwargs) -> Message | None:
        return self.delivery_status.record_delivery_success(delivery_status_id, **kwargs)

    def record_delivery_failure(self, delivery_status_id: int, error_message: str, **kwargs) -> Message | None:
        return self.delivery_status.record_delivery_failure(delivery_status_id, error_message, **kwargs)

    def get_delivery_statuses_by_message(self, message_id: int) -> List[MessageDeliveryStatus]:
        return self.delivery_status.get_delivery_statuses_by_message(message_id)

    def update_delivery_status(self, status_id: int, update_data: Dict[str, Any]) -> MessageDeliveryStatus | None:
        return self.delivery_status.update_delivery_status(status_id, update_data)

    def get_delivery_statistics(self, **kwargs) -> Dict[str, Any]:
        return self.delivery_status.get_delivery_statistics(**kwargs)

    # ---------- Rate Limit Delegation ----------
    def check_and_consume_token(self, user_id: str, channel: str, default_config: Dict[str, Any]) -> bool:
        return self.rate_limits.check_and_consume_token(user_id, channel, default_config)

    # ---------- Channel Health (System Health Delegation) ----------
    def list_channel_health(self) -> List[ChannelHealth]:
        """Get health status for all notification channels."""
        system_health_records = self.system_health.get_notification_channels_health()

        # Convert SystemHealth model to ChannelHealth dataclass
        results = []
        for record in system_health_records:
            results.append(
                ChannelHealth(
                    status=ChannelHealthStatus(record.status),
                    last_check=record.checked_at,
                    response_time_ms=record.avg_response_time_ms,
                    error_message=record.error_message,
                    failure_count=record.failure_count,
                    metadata=json.loads(record.system_metadata) if record.system_metadata else None,
                )
            )
        return results

    def create_or_update_channel_health(self, health_data: Dict[str, Any]) -> ChannelHealth:
        """Update notification channel health in system health repository."""
        from src.data.db.models.model_system_health import SystemHealthStatus as DBHealthStatus

        # Map incoming status string to SystemHealthStatus enum
        status_value = health_data.get("status", "UNKNOWN").upper()
        try:
            db_status = DBHealthStatus(status_value)
        except ValueError:
            db_status = DBHealthStatus.UNKNOWN

        record = self.system_health.update_system_status(
            system="notification",
            component=health_data.get("channel"),
            status=db_status,
            response_time_ms=health_data.get("response_time_ms"),
            error_message=health_data.get("error_message"),
            metadata=json.dumps(health_data.get("metadata")) if health_data.get("metadata") else None,
        )

        return ChannelHealth(
            status=ChannelHealthStatus(record.status),
            last_check=record.checked_at,
            response_time_ms=record.avg_response_time_ms,
            error_message=record.error_message,
            failure_count=record.failure_count,
            metadata=json.loads(record.system_metadata) if record.system_metadata else None,
        )

    def commit(self):
        """Commit the current transaction."""
        self.session.commit()

    def rollback(self):
        """Rollback the current transaction."""
        self.session.rollback()

    def close(self):
        """Close the session."""
        self.session.close()
