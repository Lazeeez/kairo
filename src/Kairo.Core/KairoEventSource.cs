using System.Diagnostics.Tracing;

namespace Kairo.Core;

/// <summary>
/// Native Windows ETW (Event Tracing for Windows) provider for Kairo.
/// Allows performance engineers to capture and correlate Kairo inference latency,
/// VRAM pressure downgrades, session evictions, and privacy blocks in PerfView / WPA.
/// </summary>
[EventSource(Name = "Kairo-OnDeviceAI-Runtime")]
public sealed class KairoEventSource : EventSource
{
    public static readonly KairoEventSource Log = new();

    private KairoEventSource() { }

    [Event(1, Level = EventLevel.Informational, Message = "Inference started: req={0}, modality={1}")]
    public void InferenceStarted(string requestId, string modality)
    {
        if (IsEnabled()) WriteEvent(1, requestId, modality);
    }

    [Event(2, Level = EventLevel.Informational, Message = "Inference completed: req={0}, model={1}, provider={2}, ttftMs={3}, tokPerSec={4}")]
    public void InferenceCompleted(string requestId, string modelId, string provider, double ttftMs, double tokPerSec)
    {
        if (IsEnabled()) WriteEvent(2, requestId, modelId, provider, ttftMs, tokPerSec);
    }

    [Event(3, Level = EventLevel.Informational, Message = "Model loaded: id={0}, provider={1}, loadMs={2}")]
    public void ModelLoaded(string modelId, string provider, double loadMs)
    {
        if (IsEnabled()) WriteEvent(3, modelId, provider, loadMs);
    }

    [Event(4, Level = EventLevel.Warning, Message = "VRAM pressure downgrade: freeVramMb={0}, action={1}")]
    public void VramPressureDowngrade(double freeVramMb, string action)
    {
        if (IsEnabled()) WriteEvent(4, freeVramMb, action);
    }

    [Event(5, Level = EventLevel.Warning, Message = "LRU sessions evicted: count={0}, availRamMb={1}")]
    public void SessionsEvicted(int count, double availRamMb)
    {
        if (IsEnabled()) WriteEvent(5, count, availRamMb);
    }

    [Event(6, Level = EventLevel.Warning, Message = "Privacy boundary enforced: req={0}, tier={1}, patterns={2}")]
    public void PrivacyBlocked(string requestId, string tier, string patterns)
    {
        if (IsEnabled()) WriteEvent(6, requestId, tier, patterns);
    }

    [Event(7, Level = EventLevel.Informational, Message = "Manifest ECDSA signature check: valid={0}, detail={1}")]
    public void ManifestSignatureChecked(bool valid, string detail)
    {
        if (IsEnabled()) WriteEvent(7, valid, detail);
    }

    [Event(8, Level = EventLevel.Warning, Message = "Thermal throttle downgrade: gpuTempC={0}, powerW={1}, action={2}")]
    public void ThermalThrottleDowngrade(double gpuTempC, double powerW, string action)
    {
        if (IsEnabled()) WriteEvent(8, gpuTempC, powerW, action);
    }

    [Event(9, Level = EventLevel.Warning, Message = "VRAM reclaimed: model={0}, reason={1}, freeVramMb={2}")]
    public void VramReclaimed(string modelId, string reason, double freeVramMb)
    {
        if (IsEnabled()) WriteEvent(9, modelId, reason, freeVramMb);
    }
}
