"""Observed Nova usage, deduplicated across completions and stream rotations."""

from __future__ import annotations

from realtime_voice_agent.nova.events import TokenUsage, UsageEvent, UsageUnavailable


class NovaUsageAccumulator:
    """Sum per-stream cumulative high-water marks; never add deltas to totals.

    Completion IDs do not reset the session-level counters. Separate transport
    generations do, including any billed replay into replacement streams.
    OBSERVED only describes telemetry coverage, not final billing completeness.
    """

    def __init__(self) -> None:
        self._streams: dict[tuple[int, str], TokenUsage] = {}
        self._expected_generations: set[int] = set()
        self._observed_generations: set[int] = set()
        self._incomplete = False

    def expect_generation(self, generation: int) -> None:
        self._expected_generations.add(generation)

    def mark_incomplete(self) -> None:
        self._incomplete = True

    def observe(self, event: UsageEvent | UsageUnavailable) -> None:
        self.expect_generation(event.generation)
        if isinstance(event, UsageUnavailable):
            self.mark_incomplete()
            return
        self._observed_generations.add(event.generation)
        key = (event.generation, event.session_id)
        previous = self._streams.get(key, TokenUsage())
        total = event.total
        self._streams[key] = TokenUsage(
            input_speech_tokens=max(previous.input_speech_tokens, total.input_speech_tokens),
            input_text_tokens=max(previous.input_text_tokens, total.input_text_tokens),
            output_speech_tokens=max(previous.output_speech_tokens, total.output_speech_tokens),
            output_text_tokens=max(previous.output_text_tokens, total.output_text_tokens),
        )

    @property
    def totals(self) -> TokenUsage:
        return TokenUsage(
            input_speech_tokens=sum(value.input_speech_tokens for value in self._streams.values()),
            input_text_tokens=sum(value.input_text_tokens for value in self._streams.values()),
            output_speech_tokens=sum(
                value.output_speech_tokens for value in self._streams.values()
            ),
            output_text_tokens=sum(value.output_text_tokens for value in self._streams.values()),
        )

    @property
    def status(self) -> str:
        if not self._streams:
            return "MISSING"
        if self._incomplete or self._expected_generations - self._observed_generations:
            return "PARTIAL"
        return "OBSERVED"

    @property
    def observed_streams(self) -> int:
        return len(self._observed_generations)

    @property
    def expected_streams(self) -> int:
        return len(self._expected_generations)
