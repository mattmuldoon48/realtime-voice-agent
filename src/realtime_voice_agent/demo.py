"""Single-task demo capacity and deadlines backed by durable rolling admissions."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import secrets
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from realtime_voice_agent.config import DemoRuntimeConfig
from realtime_voice_agent.persistence.demo_budget import (
    BudgetAvailability,
    DemoBudgetError,
    DemoBudgetStore,
)
from realtime_voice_agent.persistence.errors import PersistenceError
from realtime_voice_agent.persistence.models import Persona
from realtime_voice_agent.persistence.ports import PersonaRepository

type MenuOptions = tuple[tuple[str, str], ...]
type Clock = Callable[[], float]
type TokenFactory = Callable[[], str]


async def load_demo_persona(store: PersonaRepository, persona_id: str) -> Persona:
    """Verify the requested identity at menu, selection and media startup."""
    persona = await asyncio.to_thread(store.get_persona, persona_id)
    if persona is None or persona.persona_id != persona_id:
        raise PersistenceError("DEMO_PERSONA_UNAVAILABLE")
    return persona


async def load_demo_menu(config: DemoRuntimeConfig, store: PersonaRepository) -> MenuOptions:
    """Resolve every configured digit before offering a menu or reporting readiness."""
    options: list[tuple[str, str]] = []
    for choice in config.persona_choices:
        persona = await load_demo_persona(store, choice.persona_id)
        options.append((choice.digit, persona.name))
    return tuple(options)


class DemoRejectionReason(StrEnum):
    """Bounded public reasons that never expose internal capacity details."""

    RATE_LIMIT = "RATE_LIMIT"
    CAPACITY = "CAPACITY"
    BUDGET = "BUDGET"
    INVALID_ENTRY = "INVALID_ENTRY"


@dataclass(frozen=True, slots=True)
class DemoReservation:
    """Short-lived authorization passed to Twilio as an opaque parameter."""

    token: str
    persona_id: str
    persona_version: int


@dataclass(frozen=True, slots=True)
class DemoCallLease:
    """One global slot, with the deadline inherited from the original /voice entry."""

    token: str
    persona_id: str
    persona_version: int
    deadline: float


@dataclass(slots=True)
class _Entry:
    caller_key: str
    deadline: float
    menu_deadline: float
    forget_at: float
    options: MenuOptions = ()
    attempts: int = 0
    failed: bool = False
    reservation: str | None = None


@dataclass(frozen=True, slots=True)
class _PendingReservation:
    call_key: str
    persona_id: str
    persona_version: int
    expires_at: float
    deadline: float


class DemoAdmissionController:
    """Serialize local capacity while charging the shared ledger without refunds.

    Menus and active leases intentionally remain local: deployment must retain one
    process/task. Previously charged calls cannot reopen after a process restart.
    """

    def __init__(
        self,
        config: DemoRuntimeConfig,
        *,
        budget_store: DemoBudgetStore,
        clock: Clock | None = None,
        token_factory: TokenFactory | None = None,
    ) -> None:
        self._config = config
        self._budget = budget_store
        self._clock = clock or time.monotonic
        self._token_factory = token_factory or (lambda: secrets.token_urlsafe(24))
        # Only retries for the same call wait for an in-flight menu lookup.
        self._preparing: dict[str, asyncio.Event] = {}
        self._lock = asyncio.Lock()
        self._budget_epoch = 0
        self._caller_attempts: dict[str, deque[float]] = {}
        self._entries: dict[str, _Entry] = {}
        self._pending: dict[str, _PendingReservation] = {}
        self._active: dict[str, DemoCallLease] = {}

    def busy(self) -> bool:
        """Read local capacity on the event loop without pruning or claiming slots."""
        return self._at_capacity(self._clock())

    async def check_ledger(self) -> None:
        """Read and validate the ledger even when all media slots are in use."""
        await asyncio.to_thread(self._budget.global_full)

    async def availability(self) -> Literal["available", "busy", "daily_limit"]:
        """Snapshot public capacity without taking a slot or checking a caller."""
        # Never hold the admission lock during a public ledger read. If a menu
        # charged the budget concurrently, retry once instead of using stale data.
        for _ in range(2):
            async with self._lock:
                if self.busy():
                    return "busy"
                epoch = self._budget_epoch
            full = await asyncio.to_thread(self._budget.global_full)
            async with self._lock:
                if self.busy():
                    return "busy"
                if epoch == self._budget_epoch:
                    return "daily_limit" if full else "available"
        raise DemoBudgetError("DEMO_BUDGET_CONTENTION")

    async def admit_entry(
        self,
        *,
        caller_key: str,
        call_key: str,
        load_menu: Callable[[], Awaitable[MenuOptions]] | None = None,
    ) -> DemoRejectionReason | None:
        """Check eligibility, prepare the menu, then charge once under the original deadline."""
        entered_at = self._clock()
        while (pending := self._preparing.get(call_key)) is not None:
            await pending.wait()
        self._preparing[call_key] = asyncio.Event()
        try:
            now = self._clock()
            self._cleanup(now)
            existing = self._entries.get(call_key)
            if existing is not None:
                if existing.caller_key == caller_key and self.menu_remaining(call_key) > 0:
                    return None
                return DemoRejectionReason.INVALID_ENTRY
            attempts = self._caller_attempts.setdefault(caller_key, deque())
            if len(attempts) >= self._config.rate_limit_max_calls:
                return DemoRejectionReason.RATE_LIMIT
            attempts.append(now)
            if self._at_capacity(now):
                return DemoRejectionReason.CAPACITY
            entry = _Entry(
                caller_key=caller_key,
                deadline=entered_at + self._config.max_call_duration_seconds,
                menu_deadline=entered_at
                + min(self._config.menu_timeout_seconds, self._config.max_call_duration_seconds),
                forget_at=entered_at
                + max(self._config.budget_window_seconds, self._config.max_call_duration_seconds),
            )
            # Do not expose this entry to selection callbacks until the write succeeds.
            remaining = entry.menu_deadline - now
            if remaining <= 0:
                return DemoRejectionReason.INVALID_ENTRY
            try:
                async with asyncio.timeout(remaining):
                    availability = await asyncio.to_thread(
                        self._budget.check, call_key, caller_key=caller_key
                    )
                    if availability is BudgetAvailability.ADMITTED:
                        return DemoRejectionReason.INVALID_ENTRY
                    if availability is BudgetAvailability.CALLER_FULL:
                        return DemoRejectionReason.RATE_LIMIT
                    if availability is not BudgetAvailability.AVAILABLE:
                        return DemoRejectionReason.BUDGET
                    if load_menu is not None:
                        entry.options = await load_menu()
                        if not entry.options:
                            raise PersistenceError("DEMO_PERSONA_UNAVAILABLE")
                    async with self._lock:
                        # An existing selection may have taken the last slot during setup.
                        now = self._clock()
                        if now >= entry.menu_deadline:
                            raise TimeoutError
                        if self._at_capacity(now):
                            return DemoRejectionReason.CAPACITY
                        self._budget_epoch += 1
                        admitted = await asyncio.to_thread(
                            self._budget.admit, call_key, caller_key=caller_key
                        )
                if not admitted:
                    return DemoRejectionReason.BUDGET
            except (Exception, asyncio.CancelledError) as error:
                # A cancelled thread may still commit. Never reopen a failed setup.
                entry.failed = True
                self._entries[call_key] = entry
                if isinstance(error, (asyncio.CancelledError, PersistenceError)):
                    raise
                return DemoRejectionReason.BUDGET
            self._entries[call_key] = entry
            if self.menu_remaining(call_key) <= 0:
                entry.failed = True
                return DemoRejectionReason.INVALID_ENTRY
            return None
        finally:
            self._preparing.pop(call_key).set()

    def menu_options(self, call_key: str) -> MenuOptions:
        """Webhook retries reuse the original labels, without another read or charge."""
        if self.menu_remaining(call_key) <= 0:
            raise TimeoutError
        return self._entries[call_key].options

    def menu_remaining(self, call_key: str) -> float:
        """Read remaining menu time without changing admission or retry counts."""
        entry = self._entries.get(call_key)
        if entry is None or entry.failed or entry.reservation is not None:
            return 0.0
        return max(0.0, entry.menu_deadline - self._clock())

    def selection_allowed(self, call_key: str, *, valid: bool) -> bool:
        """Authorize callbacks before any persona access; consume invalid attempts."""
        entry = self._entries.get(call_key)
        if entry is None or entry.failed:
            return False
        if entry.reservation is not None:
            pending = self._pending.get(entry.reservation)
            return valid and pending is not None and pending.expires_at > self._clock()
        if self.menu_remaining(call_key) <= 0:
            entry.failed = True
            return False
        if not valid:
            entry.attempts += 1
            if entry.attempts >= self._config.menu_max_attempts:
                entry.failed = True
                return False
        return True

    def reject_selection(self, call_key: str) -> None:
        """A late failing callback must not revoke a concurrent successful selection."""
        entry = self._entries.get(call_key)
        if entry is not None and entry.reservation is None:
            entry.failed = True

    def selection_remaining(self, call_key: str) -> float:
        entry = self._entries.get(call_key)
        if entry is None or entry.failed:
            return 0.0
        if entry.reservation is None:
            return self.menu_remaining(call_key)
        pending = self._pending.get(entry.reservation)
        return max(0.0, pending.expires_at - self._clock()) if pending is not None else 0.0

    def remaining_duration(self, lease: DemoCallLease) -> float:
        return max(0.0, lease.deadline - self._clock())

    async def reserve(
        self,
        *,
        call_key: str,
        persona_id: str,
        persona_version: int,
    ) -> DemoReservation | DemoRejectionReason:
        """Reserve local capacity for an already charged, authorized selection."""
        async with self._lock:
            now = self._clock()
            self._cleanup(now)
            entry = self._entries.get(call_key)
            if entry is None or entry.failed:
                return DemoRejectionReason.INVALID_ENTRY
            if entry.reservation is not None:
                existing = self._pending.get(entry.reservation)
                if (
                    existing is not None
                    and existing.persona_id == persona_id
                    and existing.persona_version == persona_version
                ):
                    return DemoReservation(entry.reservation, persona_id, persona_version)
                return DemoRejectionReason.INVALID_ENTRY
            if self.menu_remaining(call_key) <= 0:
                entry.failed = True
                return DemoRejectionReason.INVALID_ENTRY
            if self._at_capacity(now):
                entry.failed = True
                return DemoRejectionReason.CAPACITY
            token = self._new_unique_token()
            self._pending[token] = _PendingReservation(
                call_key=call_key,
                persona_id=persona_id,
                persona_version=persona_version,
                expires_at=min(now + self._config.reservation_ttl_seconds, entry.deadline),
                deadline=entry.deadline,
            )
            entry.reservation = token
            return DemoReservation(token, persona_id, persona_version)

    async def claim(self, token: str, *, call_key: str) -> DemoCallLease | None:
        """Bind a one-shot media lease to the exact admitted HMAC call identifier."""
        async with self._lock:
            self._cleanup(self._clock())
            pending = self._pending.get(token)
            if pending is None or pending.call_key != call_key:
                return None
            self._pending.pop(token)
            self._entries[pending.call_key].failed = True
            lease = DemoCallLease(
                token=token,
                persona_id=pending.persona_id,
                persona_version=pending.persona_version,
                deadline=pending.deadline,
            )
            self._active[token] = lease
            return lease

    async def release(self, lease: DemoCallLease) -> None:
        """Release capacity, never refund a charged admission."""
        async with self._lock:
            self._active.pop(lease.token, None)

    def _at_capacity(self, now: float) -> bool:
        # A claimed lease occupies its slot through teardown, until release().
        pending = sum(reservation.expires_at > now for reservation in self._pending.values())
        return pending + len(self._active) >= self._config.global_concurrency_limit

    def _cleanup(self, now: float) -> None:
        rate_cutoff = now - self._config.rate_limit_window_seconds
        for caller_key, attempts in tuple(self._caller_attempts.items()):
            while attempts and attempts[0] <= rate_cutoff:
                attempts.popleft()
            if not attempts:
                self._caller_attempts.pop(caller_key)
        for token, reservation in tuple(self._pending.items()):
            if reservation.expires_at <= now:
                self._pending.pop(token)
                self._entries[reservation.call_key].failed = True
        for call_key, entry in tuple(self._entries.items()):
            if entry.forget_at <= now:
                self._entries.pop(call_key)

    def _new_unique_token(self) -> str:
        for _ in range(3):
            token = self._token_factory()
            if token and token not in self._pending and token not in self._active:
                return token
        raise RuntimeError("Unable to allocate a unique demo reservation")


def keyed_demo_identifier(*, value: str | None, secret: str, domain: str) -> str:
    """Create a keyed correlation identifier without retaining a caller identifier."""
    normalized = value.strip() if value and value.strip() else "anonymous"
    message = f"{domain}:{normalized}".encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()
