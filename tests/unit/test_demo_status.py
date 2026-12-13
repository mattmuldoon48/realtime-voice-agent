"""Public demo statistics and coalesced capacity checks."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, create_autospec

from realtime_voice_agent.demo import DemoAdmissionController
from realtime_voice_agent.demo_status import ConversationSample, DemoStatus
from realtime_voice_agent.persistence.demo_budget import DemoBudgetError


def test_timings_and_interruptions_require_five_completed_conversations() -> None:
    status = DemoStatus()
    for timing in (900, 1200, 700, 800):
        status.record(ConversationSample(first_audio_ms=timing, clears_sent=1))
    assert status.metrics() == {
        "completed": 4,
        "sample_size": 4,
        "minimum_samples": 5,
        "median_first_audio_ms": None,
        "playback_clears": None,
    }
    status.record(ConversationSample(first_audio_ms=8000, clears_sent=2))
    assert status.metrics() == {
        "completed": 5,
        "sample_size": 5,
        "minimum_samples": 5,
        "median_first_audio_ms": 900,
        "playback_clears": 6,
    }


def test_last_hundred_samples_are_distinct_from_total_completed() -> None:
    status = DemoStatus()
    status.record(ConversationSample(first_audio_ms=9999, clears_sent=20))
    for i in range(100):
        status.record(ConversationSample(first_audio_ms=10 * i, clears_sent=1))
    assert status.metrics() == {
        "completed": 101,
        "sample_size": 100,
        "minimum_samples": 5,
        "median_first_audio_ms": 495,
        "playback_clears": 100,
    }
    assert DemoStatus().metrics()["completed"] == 0


async def test_concurrent_polls_share_refresh_and_cache_ledger_failures() -> None:
    status = DemoStatus()
    admission = create_autospec(DemoAdmissionController, instance=True)
    admission.busy.return_value = False
    admission.availability.return_value = "available"

    async def ready() -> bool:
        await asyncio.sleep(0)  # Let the other polls arrive before this one finishes.
        return True

    check = AsyncMock(side_effect=ready)
    results = await asyncio.gather(*(status.capacity(admission, check) for _ in range(10)))
    assert results == ["available"] * 10
    admission.availability.assert_awaited_once()
    check.assert_awaited_once()

    status.invalidate()
    admission.availability.side_effect = DemoBudgetError("ledger unavailable")
    for _ in range(2):
        assert await status.capacity(admission, check) == "unknown"
    assert admission.availability.await_count == 2
    check.assert_awaited_once()


async def test_menu_charge_during_readiness_invalidates_in_flight_result() -> None:
    status = DemoStatus()
    admission = create_autospec(DemoAdmissionController, instance=True)
    admission.busy.return_value = False
    admission.availability.side_effect = ["available", "daily_limit"]

    async def ready() -> bool:
        status.invalidate()  # A signed webhook spent the last slot after the ledger read.
        return True

    assert await status.capacity(admission, ready) == "unknown"
    assert await status.capacity(admission, ready) == "daily_limit"
