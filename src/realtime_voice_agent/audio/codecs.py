"""Raw Twilio G.711 mu-law conversion helpers."""

from __future__ import annotations

import audioop
import base64
import binascii
import math
import struct
from typing import Final

TWILIO_SAMPLE_RATE: Final = 8_000
TWILIO_CHANNELS: Final = 1
TWILIO_ENCODING: Final = "audio/x-mulaw"
PCM16_SAMPLE_WIDTH_BYTES: Final = 2
type _RatecvState = tuple[int, tuple[tuple[int, int], ...]]


def _phone_filter() -> tuple[float, ...]:
    """Unity-gain, 3.7 kHz low-pass between 3.4 kHz speech and 4 kHz Nyquist."""
    # A symmetric, Hann-windowed sinc has a delay of 60 samples at 24 kHz (2.5 ms).
    radius = 60
    cutoff = 3_700 / 24_000
    taps = []
    for offset in range(-radius, radius + 1):
        angle = math.pi * offset
        sinc = math.sin(2 * cutoff * angle) / angle if offset else 2 * cutoff
        taps.append(sinc * (0.5 + 0.5 * math.cos(angle / radius)))
    gain = math.fsum(taps)
    return tuple(tap / gain for tap in taps)


_PHONE_TAPS: Final = _phone_filter()


class Pcm16MonoResampler:
    """Stateful raw PCM16 mono sample-rate converter for one audio stream."""

    def __init__(self, *, source_rate_hz: int, target_rate_hz: int) -> None:
        if source_rate_hz <= 0 or target_rate_hz <= 0:
            raise ValueError("sample rates must be positive")
        self._source_rate_hz = source_rate_hz
        self._target_rate_hz = target_rate_hz
        self.reset()

    def reset(self) -> None:
        """Discard prior audio and phase when an utterance ends or is interrupted."""
        self._state: _RatecvState | None = None
        self._history = (0,) * (len(_PHONE_TAPS) - 1)
        self._phase = 0

    def convert(self, pcm16: bytes) -> bytes:
        """Convert one aligned chunk while preserving state between calls."""
        if len(pcm16) % PCM16_SAMPLE_WIDTH_BYTES != 0:
            raise AudioCodecError("ODD_LENGTH_PCM16_PAYLOAD")
        if not pcm16:
            raise AudioCodecError("EMPTY_PCM16_PAYLOAD")
        if self._source_rate_hz == 24_000 and self._target_rate_hz == TWILIO_SAMPLE_RATE:
            return self._decimate_phone(pcm16)
        converted, self._state = audioop.ratecv(
            pcm16,
            PCM16_SAMPLE_WIDTH_BYTES,
            TWILIO_CHANNELS,
            self._source_rate_hz,
            self._target_rate_hz,
            self._state,
        )
        return converted

    def _decimate_phone(self, pcm16: bytes) -> bytes:
        """Filter only retained samples. Carry the FIR history and 3:1 phase across chunks."""
        count = len(pcm16) // PCM16_SAMPLE_WIDTH_BYTES
        samples = self._history + struct.unpack(f"<{count}h", pcm16)
        output = []
        for start in range(self._phase, count, 3):
            value = math.sumprod(_PHONE_TAPS, samples[start : start + len(_PHONE_TAPS)])
            output.append(min(32_767, max(-32_768, round(value))))
        self._history = samples[count:]
        self._phase = (self._phase - count) % 3
        return struct.pack(f"<{len(output)}h", *output)


class AudioCodecError(ValueError):
    """Raised when a media payload cannot be safely converted."""


def decode_twilio_mulaw_payload(payload: str) -> bytes:
    """Decode one Twilio base64 raw mu-law payload into PCM16 mono 8 kHz bytes."""
    try:
        raw_mulaw = base64.b64decode(payload.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise AudioCodecError("INVALID_BASE64_MEDIA_PAYLOAD") from exc
    if not raw_mulaw:
        raise AudioCodecError("EMPTY_MEDIA_PAYLOAD")
    return audioop.ulaw2lin(raw_mulaw, PCM16_SAMPLE_WIDTH_BYTES)


def encode_twilio_mulaw_payload(pcm16_8khz: bytes) -> str:
    """Encode PCM16 mono 8 kHz bytes into one Twilio base64 raw mu-law payload."""
    if len(pcm16_8khz) % PCM16_SAMPLE_WIDTH_BYTES != 0:
        raise AudioCodecError("ODD_LENGTH_PCM16_PAYLOAD")
    if not pcm16_8khz:
        raise AudioCodecError("EMPTY_PCM16_PAYLOAD")
    raw_mulaw = audioop.lin2ulaw(pcm16_8khz, PCM16_SAMPLE_WIDTH_BYTES)
    return base64.b64encode(raw_mulaw).decode("ascii")
