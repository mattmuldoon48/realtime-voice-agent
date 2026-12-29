"""Behavioral tests for public-demo admission and privacy safeguards."""

from __future__ import annotations

import asyncio
import threading
from dataclasses import replace

import pytest

from realtime_voice_agent.config import DemoRuntimeConfig
from realtime_voice_agent.demo import (
    DemoAdmissionController,
    DemoRejectionReason,
    DemoReservation,
    keyed_demo_identifier,
)
from realtime_voice_agent.persistence.demo_budget import (
    BudgetAvailability,
    DemoBudgetError,
    InMemoryDemoBudgetStore,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _config(**overrides: object) -> DemoRuntimeConfig:
    config = DemoRuntimeConfig(
        enabled=True,
        persona_choices=(),
        max_call_duration_seconds=300.0,
        rate_limit_max_calls=2,
        rate_limit_window_seconds=60.0,
        global_concurrency_limit=2,
        budget_max_calls=10,
        budget_window_seconds=3_600.0,
        reservation_ttl_seconds=10.0,
        persist_transcripts=False,
    )
    return replace(config, **overrides)


@pytest.mark.asyncio
async def test_per_caller_rate_limit_uses_a_rolling_window() -> None:
    clock = FakeClock()
    controller = DemoAdmissionController(
        _config(), clock=clock, budget_store=InMemoryDemoBudgetStore(_config(), clock=clock)
    )

    assert await controller.admit_entry(caller_key="caller", call_key="call-1") is None
    assert await controller.admit_entry(caller_key="caller", call_key="call-2") is None
    assert (
        await controller.admit_entry(caller_key="caller", call_key="call-3")
        is DemoRejectionReason.RATE_LIMIT
    )

    clock.advance(61)

    assert await controller.admit_entry(caller_key="caller", call_key="call-3") is None


@pytest.mark.asyncio
async def test_public_status_ignores_caller_caps_and_tracks_media_capacity() -> None:
    clock = FakeClock()
    config = _config(global_concurrency_limit=1, budget_max_calls_per_caller=1)
    ledger = InMemoryDemoBudgetStore(config, clock=clock)
    controller = DemoAdmissionController(config, budget_store=ledger, clock=clock)

    assert await controller.availability() == "available"
    assert await controller.admit_entry(caller_key="one", call_key="menu") is None
    assert await controller.availability() == "available"
    first = await controller.reserve(call_key="menu", persona_id="travel", persona_version=1)
    assert isinstance(first, DemoReservation)
    assert controller.busy()
    assert await controller.availability() == "busy"
    clock.advance(config.reservation_ttl_seconds)
    assert not controller.busy()
    assert await controller.availability() == "available"
    assert await controller.claim(first.token, call_key="menu") is None

    assert await controller.admit_entry(caller_key="two", call_key="call") is None
    second = await controller.reserve(call_key="call", persona_id="travel", persona_version=1)
    assert isinstance(second, DemoReservation)
    lease = await controller.claim(second.token, call_key="call")
    assert lease is not None
    assert await controller.availability() == "busy"
    clock.advance(config.max_call_duration_seconds)
    assert controller.busy()
    await controller.release(lease)
    assert await controller.availability() == "available"


@pytest.mark.parametrize("reserve", [False, True])
@pytest.mark.asyncio
async def test_public_read_yields_to_admission_and_rechecks_capacity(reserve: bool) -> None:
    started = threading.Event()
    release = threading.Event()
    loop_thread = threading.get_ident()

    class SlowSnapshot(InMemoryDemoBudgetStore):
        def global_full(self) -> bool:
            assert threading.get_ident() != loop_thread
            result = super().global_full()
            started.set()
            assert release.wait(timeout=3)
            return result

    config = _config(global_concurrency_limit=1, budget_max_calls=1)
    controller = DemoAdmissionController(config, budget_store=SlowSnapshot(config))
    read = asyncio.create_task(controller.availability())
    try:
        assert await asyncio.to_thread(started.wait, 1)
        async with asyncio.timeout(1):
            assert await controller.admit_entry(caller_key="one", call_key="menu") is None
            if reserve:
                slot = await controller.reserve(call_key="menu", persona_id="a", persona_version=1)
                assert isinstance(slot, DemoReservation)
    finally:
        release.set()
    assert await read == ("busy" if reserve else "daily_limit")


@pytest.mark.asyncio
async def test_pending_reservation_enforces_capacity_and_expires() -> None:
    clock = FakeClock()
    controller = DemoAdmissionController(
        _config(global_concurrency_limit=1),
        budget_store=InMemoryDemoBudgetStore(_config(), clock=clock),
        clock=clock,
        token_factory=lambda: "reservation-1",
    )
    assert await controller.admit_entry(caller_key="caller-1", call_key="call-1") is None
    reservation = await controller.reserve(
        call_key="call-1",
        persona_id="travel-concierge",
        persona_version=3,
    )
    assert isinstance(reservation, DemoReservation)
    assert (
        await controller.admit_entry(caller_key="caller-2", call_key="call-2")
        is DemoRejectionReason.CAPACITY
    )

    clock.advance(11)

    assert await controller.admit_entry(caller_key="caller-2", call_key="call-2") is None


@pytest.mark.asyncio
async def test_active_lease_releases_capacity_but_not_rolling_budget() -> None:
    clock = FakeClock()
    tokens = iter(("reservation-1", "reservation-2"))
    controller = DemoAdmissionController(
        _config(global_concurrency_limit=1, budget_max_calls=1, budget_window_seconds=30.0),
        budget_store=InMemoryDemoBudgetStore(
            _config(budget_max_calls=1, budget_window_seconds=30.0), clock=clock
        ),
        clock=clock,
        token_factory=lambda: next(tokens),
    )
    assert await controller.admit_entry(caller_key="caller-1", call_key="call-1") is None
    reservation = await controller.reserve(
        call_key="call-1",
        persona_id="care-coordinator",
        persona_version=1,
    )
    assert isinstance(reservation, DemoReservation)
    lease = await controller.claim(reservation.token, call_key="call-1")
    assert lease is not None
    await controller.release(lease)

    assert (
        await controller.admit_entry(caller_key="caller-2", call_key="call-2")
        is DemoRejectionReason.BUDGET
    )

    clock.advance(31)

    assert await controller.admit_entry(caller_key="caller-2", call_key="call-2") is None


@pytest.mark.asyncio
async def test_reservation_is_authorized_idempotent_and_single_use() -> None:
    controller = DemoAdmissionController(
        _config(),
        token_factory=lambda: "reservation",
        budget_store=InMemoryDemoBudgetStore(_config()),
    )
    assert (
        await controller.reserve(
            call_key="unknown-call",
            persona_id="history-guide",
            persona_version=4,
        )
        is DemoRejectionReason.INVALID_ENTRY
    )
    assert await controller.admit_entry(caller_key="caller", call_key="call") is None

    first = await controller.reserve(
        call_key="call",
        persona_id="history-guide",
        persona_version=4,
    )
    second = await controller.reserve(
        call_key="call",
        persona_id="history-guide",
        persona_version=4,
    )

    assert isinstance(first, DemoReservation)
    assert second == first
    assert await controller.claim(first.token, call_key="another-call") is None
    lease = await controller.claim(first.token, call_key="call")
    assert lease is not None
    assert lease.persona_id == "history-guide"
    assert lease.persona_version == 4
    assert await controller.claim(first.token, call_key="call") is None
    await controller.release(lease)
    await controller.release(lease)
    assert (
        await controller.admit_entry(caller_key="caller", call_key="call")
        is DemoRejectionReason.INVALID_ENTRY
    )


def test_caller_keys_are_keyed_domain_separated_and_do_not_retain_phone_number() -> None:
    phone_number = "+15555550100"
    caller_key = keyed_demo_identifier(
        value=phone_number,
        secret="safe-test-secret",
        domain="caller",
    )

    assert phone_number not in caller_key
    assert caller_key == keyed_demo_identifier(
        value=phone_number,
        secret="safe-test-secret",
        domain="caller",
    )
    assert caller_key != keyed_demo_identifier(
        value=phone_number,
        secret="safe-test-secret",
        domain="call",
    )


@pytest.mark.asyncio
async def test_shared_budget_survives_controller_restart_and_rejects_replay() -> None:
    config = _config(budget_max_calls=1)
    ledger = InMemoryDemoBudgetStore(config)
    first = DemoAdmissionController(config, budget_store=ledger)
    assert await first.admit_entry(caller_key="caller", call_key="original") is None
    restarted = DemoAdmissionController(config, budget_store=ledger)
    assert (
        await restarted.admit_entry(caller_key="other", call_key="new")
        is DemoRejectionReason.BUDGET
    )
    assert (
        await restarted.admit_entry(caller_key="caller", call_key="original")
        is DemoRejectionReason.INVALID_ENTRY
    )


@pytest.mark.asyncio
async def test_ledger_errors_fail_closed_and_run_off_event_loop() -> None:
    loop_thread = threading.get_ident()

    class FailedLedger:
        def global_full(self) -> bool:
            raise DemoBudgetError("unavailable")

        def check(self, call_key: str, *, caller_key: str) -> BudgetAvailability:
            assert threading.get_ident() != loop_thread
            raise DemoBudgetError("unavailable")

        def admit(self, call_key: str, *, caller_key: str) -> bool:
            pytest.fail("Failed read must not authorize admission")

    controller = DemoAdmissionController(_config(), budget_store=FailedLedger())
    assert (
        await controller.admit_entry(caller_key="caller", call_key="call")
        is DemoRejectionReason.BUDGET
    )
    assert not controller.selection_allowed("call", valid=True)
    assert (
        await controller.reserve(call_key="call", persona_id="history-guide", persona_version=1)
        is DemoRejectionReason.INVALID_ENTRY
    )


@pytest.mark.asyncio
async def test_read_only_checks_do_not_consume_budget() -> None:
    ledger = InMemoryDemoBudgetStore(_config(budget_max_calls=1))
    for _ in range(5):
        assert (
            await asyncio.to_thread(ledger.check, "call", caller_key="caller")
            is BudgetAvailability.AVAILABLE
        )
    assert await asyncio.to_thread(ledger.admit, "call", caller_key="caller")
    assert await asyncio.to_thread(ledger.admit, "call", caller_key="caller")
    assert (
        await asyncio.to_thread(ledger.check, "other", caller_key="caller")
        is BudgetAvailability.FULL
    )


@pytest.mark.asyncio
async def test_menu_retry_bound_cannot_be_reset_by_voice_retry() -> None:
    clock = FakeClock()
    config = _config()
    controller = DemoAdmissionController(
        config, clock=clock, budget_store=InMemoryDemoBudgetStore(config, clock=clock)
    )
    assert not controller.selection_allowed("unknown", valid=False)
    assert await controller.admit_entry(caller_key="caller", call_key="call") is None
    assert controller.selection_allowed("call", valid=False)
    clock.advance(10)
    assert await controller.admit_entry(caller_key="caller", call_key="call") is None
    assert controller.selection_allowed("call", valid=False)
    assert not controller.selection_allowed("call", valid=False)
    assert not controller.selection_allowed("call", valid=True)
    assert (
        await controller.admit_entry(caller_key="caller", call_key="call")
        is DemoRejectionReason.INVALID_ENTRY
    )


@pytest.mark.asyncio
async def test_original_menu_and_total_deadlines_are_not_reset() -> None:
    clock = FakeClock()
    config = _config(max_call_duration_seconds=50, menu_timeout_seconds=45)
    controller = DemoAdmissionController(
        config, clock=clock, budget_store=InMemoryDemoBudgetStore(config, clock=clock)
    )
    assert await controller.admit_entry(caller_key="caller", call_key="call") is None
    clock.advance(40)
    assert await controller.admit_entry(caller_key="caller", call_key="call") is None
    assert controller.menu_remaining("call") == 5
    reservation = await controller.reserve(
        call_key="call", persona_id="history-guide", persona_version=1
    )
    assert isinstance(reservation, DemoReservation)
    clock.advance(4)
    lease = await controller.claim(reservation.token, call_key="call")
    assert lease is not None
    assert controller.remaining_duration(lease) == 6
    clock.advance(6)
    assert controller.remaining_duration(lease) == 0


@pytest.mark.asyncio
async def test_expired_menu_and_reservation_cannot_reopen() -> None:
    clock = FakeClock()
    config = _config()
    controller = DemoAdmissionController(
        config, clock=clock, budget_store=InMemoryDemoBudgetStore(config, clock=clock)
    )
    assert await controller.admit_entry(caller_key="first", call_key="menu") is None
    assert await controller.admit_entry(caller_key="second", call_key="reserved") is None
    reservation = await controller.reserve(
        call_key="reserved", persona_id="history-guide", persona_version=1
    )
    assert isinstance(reservation, DemoReservation)
    clock.advance(46)
    assert not controller.selection_allowed("menu", valid=True)
    assert await controller.claim(reservation.token, call_key="reserved") is None
    for call_key in ("menu", "reserved"):
        assert (
            await controller.admit_entry(caller_key="retry", call_key=call_key)
            is DemoRejectionReason.INVALID_ENTRY
        )


@pytest.mark.asyncio
async def test_stalled_ledger_does_not_extend_original_menu_deadline() -> None:
    release = threading.Event()

    class BlockedLedger:
        def global_full(self) -> bool:
            pytest.fail("Webhook admission must use the caller-specific check")

        def check(self, call_key: str, *, caller_key: str) -> BudgetAvailability:
            release.wait(timeout=2)
            return BudgetAvailability.AVAILABLE

        def admit(self, call_key: str, *, caller_key: str) -> bool:
            pytest.fail("Expired entry must not proceed to admission")

    controller = DemoAdmissionController(
        _config(menu_timeout_seconds=0.02), budget_store=BlockedLedger()
    )
    try:
        rejection = await asyncio.wait_for(
            controller.admit_entry(caller_key="caller", call_key="call"), timeout=1
        )
        assert rejection is DemoRejectionReason.BUDGET
        assert not controller.selection_allowed("call", valid=True)
    finally:
        release.set()


async def test_slow_menu_allows_prior_reservation_and_rechecks_capacity_before_charge() -> None:
    config = _config(global_concurrency_limit=1, budget_max_calls=2)
    ledger = InMemoryDemoBudgetStore(config)
    controller = DemoAdmissionController(config, budget_store=ledger)
    assert await controller.admit_entry(caller_key="a", call_key="first") is None
    started, release = asyncio.Event(), asyncio.Event()

    async def prepare() -> tuple[tuple[str, str], ...]:
        started.set()
        await release.wait()
        return (("1", "Guide"),)

    second = asyncio.create_task(
        controller.admit_entry(caller_key="b", call_key="second", load_menu=prepare)
    )
    try:
        async with asyncio.timeout(1):
            await started.wait()
            assert not controller.selection_allowed("second", valid=True)
            slot = await controller.reserve(call_key="first", persona_id="a", persona_version=1)
            assert isinstance(slot, DemoReservation)
    finally:
        release.set()
    assert await second is DemoRejectionReason.CAPACITY
    assert not ledger.global_full()
    assert not controller.selection_allowed("second", valid=True)


async def test_menu_setup_cannot_extend_the_deadline_or_charge_after_expiry() -> None:
    clock = FakeClock()
    config = _config(budget_max_calls=1)
    ledger = InMemoryDemoBudgetStore(config, clock=clock)
    controller = DemoAdmissionController(config, budget_store=ledger, clock=clock)

    async def prepare() -> tuple[tuple[str, str], ...]:
        clock.advance(config.menu_timeout_seconds)
        return (("1", "Guide"),)

    assert await controller.admit_entry(caller_key="a", call_key="call", load_menu=prepare)
    assert not ledger.global_full()
    assert not controller.selection_allowed("call", valid=True)


async def test_duplicate_entries_wait_only_for_the_same_call_and_share_the_charge() -> None:
    config = _config(rate_limit_max_calls=1, budget_max_calls=3)
    ledger = InMemoryDemoBudgetStore(config)
    controller = DemoAdmissionController(config, budget_store=ledger)
    started, release = asyncio.Event(), asyncio.Event()
    loads = 0

    async def prepare() -> tuple[tuple[str, str], ...]:
        nonlocal loads
        loads += 1
        started.set()
        await release.wait()
        return (("1", "Guide"),)

    async def admit() -> DemoRejectionReason | None:
        return await controller.admit_entry(caller_key="a", call_key="one", load_menu=prepare)

    first = asyncio.create_task(admit())
    try:
        async with asyncio.timeout(1):
            await started.wait()
            duplicate = asyncio.create_task(admit())
            assert await controller.admit_entry(caller_key="b", call_key="two") is None
            assert await controller.admit_entry(caller_key="b", call_key="two") is None
            assert not duplicate.done()
    finally:
        release.set()
    async with asyncio.timeout(1):
        assert await asyncio.gather(first, duplicate) == [None, None]
    assert controller.menu_options("one") == (("1", "Guide"),)
    assert loads == 1
    assert not ledger.global_full()


async def test_late_selection_failure_does_not_cancel_a_concurrent_reservation() -> None:
    config = _config(global_concurrency_limit=1)
    controller = DemoAdmissionController(config, budget_store=InMemoryDemoBudgetStore(config))
    assert await controller.admit_entry(caller_key="one", call_key="menu") is None
    assert controller.selection_allowed("menu", valid=True)
    assert controller.selection_allowed("menu", valid=True)
    slot = await controller.reserve(call_key="menu", persona_id="guide", persona_version=1)
    assert isinstance(slot, DemoReservation)
    controller.reject_selection("menu")
    assert controller.busy()
    lease = await controller.claim(slot.token, call_key="menu")
    assert lease is not None
    assert await controller.claim(slot.token, call_key="menu") is None
    await controller.release(lease)
    assert not controller.busy()
