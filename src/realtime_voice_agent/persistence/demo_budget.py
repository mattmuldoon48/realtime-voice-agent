"""Atomic rolling demo admissions, separate from call-session persistence."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

import boto3  # type: ignore[import-untyped]
from botocore.config import Config  # type: ignore[import-untyped]
from botocore.exceptions import BotoCoreError, ClientError  # type: ignore[import-untyped]

from realtime_voice_agent.config import DemoRuntimeConfig, PersistenceRuntimeConfig


class DemoBudgetError(RuntimeError):
    """The durable budget cannot safely authorize an admission."""


class BudgetAvailability(StrEnum):
    AVAILABLE = "AVAILABLE"
    ADMITTED = "ADMITTED"
    FULL = "FULL"
    CALLER_FULL = "CALLER_FULL"


@dataclass(frozen=True, slots=True)
class _Admission:
    timestamp: float
    caller_key: str | None

    def to_attribute(self) -> dict[str, object]:
        timestamp: dict[str, object] = {"N": str(self.timestamp)}
        if self.caller_key is None:
            # Preserve legacy global-only charges until they age out.
            return timestamp
        return {"M": {"at": timestamp, "caller": {"S": self.caller_key}}}


def _availability(
    config: DemoRuntimeConfig,
    entries: dict[str, _Admission],
    call_key: str,
    caller_key: str,
) -> BudgetAvailability:
    if call_key in entries:
        if entries[call_key].caller_key not in (None, caller_key):
            raise DemoBudgetError("DEMO_BUDGET_CALLER_MISMATCH")
        return BudgetAvailability.ADMITTED
    if len(entries) >= config.budget_max_calls:
        return BudgetAvailability.FULL
    caller_count = sum(entry.caller_key == caller_key for entry in entries.values())
    if caller_count >= config.budget_max_calls_per_caller:
        return BudgetAvailability.CALLER_FULL
    return BudgetAvailability.AVAILABLE


class DemoBudgetStore(Protocol):
    """Synchronous boundary; callers must execute these methods off the event loop."""

    def global_full(self) -> bool:
        """Read the rolling global cap without charging or identifying a caller."""
        ...

    def check(self, call_key: str, *, caller_key: str) -> BudgetAvailability:
        """Read availability without consuming an admission."""
        ...

    def admit(self, call_key: str, *, caller_key: str) -> bool:
        """Atomically consume one admission; repeated keys consume nothing extra."""
        ...


class DynamoDemoBudgetStore:
    """One bounded ledger item, using consistent reads and optimistic atomic writes.

    The reserved session_id has no call_sid, so it never enters CallSidIndex.
    Only HMAC identifiers and admission timestamps are persisted. A rolling window
    holds at most 1000 entries, comfortably below DynamoDB's 400 KiB item limit.
    """

    def __init__(
        self,
        persistence: PersistenceRuntimeConfig,
        demo: DemoRuntimeConfig,
        *,
        environment: str,
        client: Any | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not 1 <= demo.budget_max_calls <= 1000:
            raise ValueError("Demo budget must hold between 1 and 1000 admissions")
        self._table = persistence.sessions_table
        self._key = {"session_id": {"S": f"demo-budget#{environment}"}}
        self._config = demo
        self._window = demo.budget_window_seconds
        self._attempts = persistence.max_attempts
        self._retry_delay = persistence.retry_base_delay_seconds
        self._clock = clock
        if client is None:
            try:
                client = boto3.Session(
                    profile_name=persistence.profile,
                    region_name=persistence.region,
                ).client(
                    "dynamodb",
                    config=Config(
                        connect_timeout=2,
                        read_timeout=2,
                        retries={"total_max_attempts": 1},
                    ),
                )
            except BotoCoreError as error:
                raise DemoBudgetError("DEMO_BUDGET_CLIENT_FAILED") from error
        self._client: Any = client

    def global_full(self) -> bool:
        _, entries = self._read()
        return len(entries) >= self._config.budget_max_calls

    def check(self, call_key: str, *, caller_key: str) -> BudgetAvailability:
        self._validate_key(call_key)
        self._validate_key(caller_key)
        _, entries = self._read()
        return _availability(self._config, entries, call_key, caller_key)

    def admit(self, call_key: str, *, caller_key: str) -> bool:
        self._validate_key(call_key)
        self._validate_key(caller_key)
        for attempt in range(self._attempts):
            revision, entries = self._read()
            # Recheck both caps after every conflict against the same revision.
            availability = _availability(self._config, entries, call_key, caller_key)
            if availability is BudgetAvailability.ADMITTED:
                return True
            if availability is not BudgetAvailability.AVAILABLE:
                return False
            entries[call_key] = _Admission(self._clock(), caller_key)
            expires_at = max(entry.timestamp for entry in entries.values()) + self._window
            values: dict[str, object] = {
                ":entries": {"M": {key: entry.to_attribute() for key, entry in entries.items()}},
                ":next": {"N": str((revision or 0) + 1)},
                ":ttl": {"N": str(math.ceil(expires_at))},
            }
            condition = "attribute_not_exists(#revision)"
            if revision is not None:
                condition = "#revision = :expected"
                values[":expected"] = {"N": str(revision)}
            try:
                self._client.update_item(
                    TableName=self._table,
                    Key=self._key,
                    UpdateExpression="SET #entries = :entries, #revision = :next, #ttl = :ttl",
                    ConditionExpression=condition,
                    ExpressionAttributeNames={
                        "#entries": "admissions",
                        "#revision": "revision",
                        "#ttl": "expires_at",
                    },
                    ExpressionAttributeValues=values,
                )
                return True
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") != "ConditionalCheckFailedException":
                    raise DemoBudgetError("DEMO_BUDGET_WRITE_FAILED") from error
                if attempt + 1 < self._attempts:
                    time.sleep(min(self._retry_delay * (2**attempt), 1.0))
            except BotoCoreError as error:
                # An ambiguous write is never refunded. A later read will see its key.
                raise DemoBudgetError("DEMO_BUDGET_WRITE_FAILED") from error
        raise DemoBudgetError("DEMO_BUDGET_CONTENTION")

    def _read(self) -> tuple[int | None, dict[str, _Admission]]:
        try:
            item = self._client.get_item(
                TableName=self._table,
                Key=self._key,
                ConsistentRead=True,
            ).get("Item")
            if item is None:
                return None, {}
            revision = int(item["revision"]["N"])
            raw_entries = item["admissions"]["M"]
            if revision < 1 or len(raw_entries) > 1000:
                raise ValueError("Invalid ledger")
            cutoff = self._clock() - self._window
            entries: dict[str, _Admission] = {}
            for key, raw in raw_entries.items():
                self._validate_key(key)
                if "M" in raw:
                    caller_key = raw["M"]["caller"]["S"]
                    self._validate_key(caller_key)
                    timestamp = float(raw["M"]["at"]["N"])
                else:
                    # Older ledgers stored only the timestamp.
                    caller_key = None
                    timestamp = float(raw["N"])
                if not math.isfinite(timestamp):
                    raise ValueError("Invalid admission timestamp")
                if timestamp > cutoff:
                    entries[key] = _Admission(timestamp, caller_key)
            return revision, entries
        except (BotoCoreError, ClientError, KeyError, TypeError, ValueError) as error:
            raise DemoBudgetError("DEMO_BUDGET_READ_FAILED") from error

    @staticmethod
    def _validate_key(call_key: str) -> None:
        if re.fullmatch(r"[0-9a-f]{64}", call_key) is None:
            raise DemoBudgetError("DEMO_BUDGET_IDENTIFIER_INVALID")


class InMemoryDemoBudgetStore:
    """Explicit deterministic local/test substitute; never a runtime fallback."""

    def __init__(
        self,
        config: DemoRuntimeConfig,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._window = config.budget_window_seconds
        self._clock = clock
        self._entries: dict[str, _Admission] = {}
        self._lock = threading.Lock()

    def global_full(self) -> bool:
        with self._lock:
            cutoff = self._clock() - self._window
            count = sum(entry.timestamp > cutoff for entry in self._entries.values())
            return count >= self._config.budget_max_calls

    def check(self, call_key: str, *, caller_key: str) -> BudgetAvailability:
        with self._lock:
            self._prune()
            return _availability(self._config, self._entries, call_key, caller_key)

    def admit(self, call_key: str, *, caller_key: str) -> bool:
        with self._lock:
            self._prune()
            availability = _availability(self._config, self._entries, call_key, caller_key)
            if availability is BudgetAvailability.ADMITTED:
                return True
            if availability is not BudgetAvailability.AVAILABLE:
                return False
            self._entries[call_key] = _Admission(self._clock(), caller_key)
            return True

    def _prune(self) -> None:
        cutoff = self._clock() - self._window
        self._entries = {
            key: entry for key, entry in self._entries.items() if entry.timestamp > cutoff
        }
