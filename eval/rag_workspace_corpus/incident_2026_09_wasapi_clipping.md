# Incident Postmortem: INC-2026-0914 — Silent Meeting Copilot Loopback Audio

- **Date**: 2026-09-14
- **Severity**: SEV-2 (Meeting Copilot transcription returned empty transcripts on Windows 11 24H2)
- **Component**: `Kairo.Platform/WasapiLoopbackService.cs`

## Root Cause

Windows 11 WASAPI loopback endpoints report audio frames using `WAVE_FORMAT_EXTENSIBLE` (`wFormatTag = 0xFFFE`) with `SubFormat = MEDIASUBTYPE_IEEE_FLOAT` (`00000003-0000-0010-8000-00aa00389b71`) rather than legacy `WaveFormatEncoding.IeeeFloat`.

The original sample decoder only checked `WaveFormat.Encoding == WaveFormatEncoding.IeeeFloat`, causing it to misinterpret 32-bit IEEE float buffers as 16-bit PCM integers and feed near-silent garbage to Whisper.net.

## Remediation

1. Added `WasapiLoopbackService.IsIeeeFloatFormat(WaveFormat)` inspecting both `WaveFormatEncoding.IeeeFloat` and `WaveFormatExtensible.SubFormat == MEDIASUBTYPE_IEEE_FLOAT`.
2. Added unit regression test constructing a real 48 kHz stereo `WAVE_FORMAT_EXTENSIBLE` IEEE-float struct via `Marshal.AllocHGlobal`.
3. Verified non-zero RMS speech energy across Zoom, Teams, and browser loopback streams.
