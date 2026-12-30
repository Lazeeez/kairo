namespace Kairo.Core;

/// <summary>
/// Deterministic, explainable hybrid router that selects between local DirectML GPU,
/// local CPU INT8/FP32, and optional cloud escalation based on privacy, battery/power,
/// RAM headroom, GPU availability, network state, and prompt complexity.
/// </summary>
public sealed class HybridRouter
{
    private const double MinKvHeadroomMb = 400.0;

    public static double EstimateResidentVramMb(string? modelId)
    {
        if (string.IsNullOrWhiteSpace(modelId)) return 0;
        if (modelId.Equals("phi-4-mini-int4-dml", StringComparison.OrdinalIgnoreCase)) return 3500;
        if (modelId.Equals("qwen3-4b-int4-dml", StringComparison.OrdinalIgnoreCase)) return 3100;
        if (modelId.Equals("qwen2.5-1.5b-int4-dml", StringComparison.OrdinalIgnoreCase)) return 1400;
        return 0;
    }

    public RoutingReceipt Decide(
        KairoRequest request,
        HardwareSnapshot hardware,
        PrivacyReport privacy,
        double complexityScore,
        string? intent = null)
    {
        var opt = request.Options ?? new RoutingOptions();

        // Apply optional simulated overrides for testing / policy preview
        bool onAc = opt.SimulatedOnAc ?? hardware.IsOnAcPower;
        int battery = opt.SimulatedBatteryPercent ?? hardware.BatteryPercent;
        bool online = opt.SimulatedOffline.HasValue ? !opt.SimulatedOffline.Value : hardware.NetworkOnline;
        double availRamMb = opt.SimulatedAvailableRamMb ?? hardware.AvailableRamMb;
        bool dmlOk = opt.SimulateGpuUnavailable == true ? false : hardware.DirectMlAvailable;
        double liveFreeVramMb = opt.SimulatedAvailableVramMb
            ?? (hardware.AvailableVramMb > 0 ? hardware.AvailableVramMb : hardware.DedicatedVramMb);
        double liveGpuTempC = opt.SimulatedGpuTempCelsius ?? hardware.GpuTempCelsius;

        PowerProfile powerMode = (hardware.BatterySaverEnabled || (!onAc && battery <= 20))
            ? PowerProfile.BatterySaver
            : (onAc ? PowerProfile.AcPerformance : PowerProfile.BatteryBalanced);

        var reasons = new List<string>();
        var fallbackChain = new List<string>();

        if (!online) reasons.Add("Device is offline — enforcing local-only execution.");
        if (privacy.Tier == SensitivityTier.SensitivePii) reasons.Add("Sensitive/PII content detected — cloud escalation hard-blocked.");

        // Thermal protection hysteresis: >= 88°C steps off GPU entirely; >= 82°C caps to compact Fast tier
        bool thermalSevere = liveGpuTempC >= 88.0;
        bool thermalWarm = liveGpuTempC >= 82.0;

        // Pick Fast (Qwen2.5-1.5B) vs Smart (Qwen3-4B) local SLM tier with live DXGI VRAM + thermal + sticky hysteresis
        string localSlmId = SelectLocalSlmTier(
            request, opt, powerMode, liveFreeVramMb, liveGpuTempC, complexityScore, IsTranslation(request, intent),
            out string tierReason, out bool vramDowngraded, out bool thermalDowngraded);
        reasons.Add(tierReason);
        if (vramDowngraded)
            KairoEventSource.Log.VramPressureDowngrade(liveFreeVramMb, $"Downgraded to {localSlmId}");
        if (thermalDowngraded || thermalSevere)
            KairoEventSource.Log.ThermalThrottleDowngrade(liveGpuTempC, hardware.GpuPowerWatts, thermalSevere ? "CPU fallback" : $"Capped to {localSlmId}");

        // 1. Explicit developer/user EP override
        if (!string.Equals(opt.PreferredProvider, "Auto", StringComparison.OrdinalIgnoreCase))
        {
            if (string.Equals(opt.PreferredProvider, "DirectML", StringComparison.OrdinalIgnoreCase))
            {
                if (dmlOk)
                {
                    reasons.Add("Manual override: DirectML GPU selected.");
                    return new RoutingReceipt(
                        ExecutionTarget.LocalDirectMlGpu, "DmlExecutionProvider", "INT4",
                        localSlmId, ["DmlExecutionProvider", "CPUExecutionProvider"],
                        reasons, powerMode, false, null);
                }
                reasons.Add("Manual DirectML override requested, but GPU unavailable — falling back to CPU INT8.");
                return new RoutingReceipt(
                    ExecutionTarget.LocalCpuInt8, "CPUExecutionProvider", "INT8",
                    "qwen2.5-1.5b-int4-dml", ["DmlExecutionProvider (unavailable)", "CPUExecutionProvider"],
                    reasons, powerMode, true, "DirectML GPU unavailable");
            }

            if (string.Equals(opt.PreferredProvider, "CPU_FP32", StringComparison.OrdinalIgnoreCase))
            {
                reasons.Add("Manual override: CPU FP32 selected.");
                return new RoutingReceipt(
                    ExecutionTarget.LocalCpuFp32, "CPUExecutionProvider", "FP32",
                    localSlmId, ["CPUExecutionProvider"], reasons, powerMode, false, null);
            }

            reasons.Add("Manual override: CPU INT8 selected.");
            return new RoutingReceipt(
                ExecutionTarget.LocalCpuInt8, "CPUExecutionProvider", "INT8",
                "qwen2.5-1.5b-int4-dml", ["CPUExecutionProvider"], reasons, powerMode, false, null);
        }

        // 2. Optional Hybrid Cloud Escalation (only when explicitly enabled, online, public, & high complexity)
        bool cloudConfigured = opt.AllowCloudEscalation && !opt.StrictLocalOnly &&
                               !string.IsNullOrWhiteSpace(opt.CloudEndpointUrl) &&
                               !string.IsNullOrWhiteSpace(opt.CloudApiKey);

        if (cloudConfigured && online && privacy.CloudPermitted && complexityScore >= 0.72)
        {
            reasons.Add($"High reasoning complexity ({complexityScore:F2}) on public input with cloud escalation enabled.");
            fallbackChain.AddRange(["HybridCloudAPI", dmlOk ? "DmlExecutionProvider" : "CPUExecutionProvider", "CPUExecutionProvider"]);
            return new RoutingReceipt(
                ExecutionTarget.HybridCloud,
                "CloudHTTPS",
                "Cloud",
                opt.CloudModelName ?? "cloud-llm",
                fallbackChain,
                reasons,
                powerMode,
                false,
                null);
        }

        // 3. Constrained Memory or Battery Saver -> Prefer low-footprint compact model on CPU
        if (availRamMb < 2048)
        {
            reasons.Add($"Low available RAM ({availRamMb:F0} MB < 2048 MB) — avoiding GPU allocation and using compact Fast tier on CPU.");
            fallbackChain.AddRange(["CPUExecutionProvider (Fast INT4/INT8)", "OfflineFallback"]);
            return new RoutingReceipt(
                ExecutionTarget.LocalCpuInt8,
                "CPUExecutionProvider",
                "INT4/INT8",
                "qwen2.5-1.5b-int4-dml",
                fallbackChain,
                reasons,
                powerMode,
                true,
                "RAM pressure triggered low-footprint CPU path");
        }

        if (powerMode == PowerProfile.BatterySaver)
        {
            reasons.Add($"Battery saver active ({battery}% battery, on AC={onAc}) — conserving power on CPU instead of waking discrete GPU.");
            fallbackChain.AddRange(["CPUExecutionProvider (Fast INT4/INT8)", "OfflineFallback"]);
            return new RoutingReceipt(
                ExecutionTarget.LocalCpuInt8,
                "CPUExecutionProvider",
                "INT4/INT8",
                "qwen2.5-1.5b-int4-dml",
                fallbackChain,
                reasons,
                powerMode,
                false,
                null);
        }

        // 3b. Severe Thermal Protection (>= 88°C) -> Step off GPU to prevent sustained fan/thermal throttling
        if (thermalSevere)
        {
            reasons.Add($"GPU temperature elevated ({liveGpuTempC:F0}°C >= 88°C) — stepping down to CPU execution for thermal protection.");
            fallbackChain.AddRange(["DmlExecutionProvider (thermal throttle)", "CPUExecutionProvider (qwen2.5-1.5b)", "OfflineFallback"]);
            return new RoutingReceipt(
                ExecutionTarget.LocalCpuInt8,
                "CPUExecutionProvider",
                "INT4/INT8",
                "qwen2.5-1.5b-int4-dml",
                fallbackChain,
                reasons,
                powerMode,
                true,
                $"Thermal protection triggered at {liveGpuTempC:F0}°C");
        }

        // 4. DirectML GPU Available (RTX 4050 / iGPU) -> Check live free VRAM before DirectML allocation
        // Credit back Kairo's own resident model VRAM when evaluating a switch, and require KV headroom when keeping it.
        bool keepingLoadedModel = !string.IsNullOrWhiteSpace(opt.CurrentlyLoadedModelId) &&
                                  string.Equals(localSlmId, opt.CurrentlyLoadedModelId, StringComparison.OrdinalIgnoreCase);
        double residentVramMb = EstimateResidentVramMb(opt.CurrentlyLoadedModelId);
        double effectiveFreeForSwitchMb = liveFreeVramMb > 0 ? liveFreeVramMb + residentVramMb : 0;
        bool vramCriticallyLow = keepingLoadedModel
            ? (liveFreeVramMb > 0 && liveFreeVramMb < MinKvHeadroomMb)
            : (effectiveFreeForSwitchMb < 1600);

        if (dmlOk && vramCriticallyLow)
        {
            reasons.Add(keepingLoadedModel
                ? $"Live free VRAM critically low for KV-cache headroom ({liveFreeVramMb:F0} MB < {MinKvHeadroomMb:F0} MB) — proactively falling back to CPU to avoid DirectML OOM."
                : $"Live free VRAM critically low ({effectiveFreeForSwitchMb:F0} MB < 1600 MB) — proactively falling back to CPU to avoid DirectML OOM.");
            KairoEventSource.Log.VramPressureDowngrade(liveFreeVramMb, "Proactive CPU fallback");
            fallbackChain.AddRange(["DmlExecutionProvider (VRAM contended)", "CPUExecutionProvider (qwen2.5-1.5b)", "OfflineFallback"]);
            return new RoutingReceipt(
                ExecutionTarget.LocalCpuInt8,
                "CPUExecutionProvider",
                "INT4/INT8",
                "qwen2.5-1.5b-int4-dml",
                fallbackChain,
                reasons,
                powerMode,
                true,
                $"Proactive CPU fallback: free VRAM {liveFreeVramMb:F0} MB");
        }

        if (dmlOk)
        {
            string tempStr = liveGpuTempC > 0 ? $", {liveGpuTempC:F0}°C" : "";
            reasons.Add($"DirectML GPU available ({hardware.GpuName}, {liveFreeVramMb:F0} MB free VRAM{tempStr}) under {powerMode} — routing {localSlmId} to DirectML.");
            fallbackChain.AddRange([$"DmlExecutionProvider ({localSlmId})", "CPUExecutionProvider (qwen2.5-1.5b)", "OfflineFallback"]);
            bool anyFallback = vramDowngraded || thermalDowngraded;
            string? note = thermalDowngraded
                ? $"GPU thermal cap ({liveGpuTempC:F0}°C >= 82°C); routed to Fast tier"
                : (vramDowngraded ? $"Live free VRAM ({liveFreeVramMb:F0} MB) below Smart-tier threshold; routed to Fast tier" : null);
            return new RoutingReceipt(
                ExecutionTarget.LocalDirectMlGpu,
                "DmlExecutionProvider",
                "INT4",
                localSlmId,
                fallbackChain,
                reasons,
                powerMode,
                anyFallback,
                note);
        }

        // 5. Fallback to CPU when no DirectML GPU is available
        reasons.Add("No DirectML-capable GPU detected — falling back cleanly to CPU execution.");
        fallbackChain.AddRange(["CPUExecutionProvider (qwen2.5-1.5b)", "OfflineFallback"]);
        return new RoutingReceipt(
            ExecutionTarget.LocalCpuInt8,
            "CPUExecutionProvider",
            "INT4/INT8",
            "qwen2.5-1.5b-int4-dml",
            fallbackChain,
            reasons,
            powerMode,
            true,
            "No DirectML GPU adapter available");
    }

    private static bool IsTranslation(KairoRequest request, string? intent) =>
        intent == "translate_en_ja" ||
        string.Equals(request.ActionPreset, "EN ↔ JA", StringComparison.OrdinalIgnoreCase) ||
        string.Equals(request.ActionPreset, "/en", StringComparison.OrdinalIgnoreCase) ||
        string.Equals(request.ActionPreset, "/jp", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// What the user should know when the Fast model answered what looks like a translation. It takes the model
    /// that really answered: the Smart model may be missing, or too big for the memory left.
    /// </summary>
    public static string? ModelWarning(KairoRequest request, string? intent, string modelId, RoutingReceipt routing)
    {
        if (modelId != "qwen2.5-1.5b-int4-dml" || !IsTranslation(request, intent)) return null;
        string why = routing.FallbackNote is { Length: > 0 } note ? $" ({note})"
            : routing.PowerMode != PowerProfile.AcPerformance ? " (on battery)" : "";
        return $"The Fast model answered this{why}. It is unreliable at translation and may reply in the wrong language: check any translation, or choose the Smart model.";
    }

    private static string SelectLocalSlmTier(
        KairoRequest request, RoutingOptions opt, PowerProfile power, double freeVramMb, double gpuTempC, double complexity, bool translation,
        out string reason, out bool vramDowngraded, out bool thermalDowngraded)
    {
        vramDowngraded = false;
        thermalDowngraded = false;

        double residentVramMb = EstimateResidentVramMb(opt.CurrentlyLoadedModelId);
        double effectiveFreeForSwitchMb = freeVramMb > 0 ? freeVramMb + residentVramMb : 0;

        bool IsAlreadyLoaded(string id) =>
            !string.IsNullOrWhiteSpace(opt.CurrentlyLoadedModelId) &&
            string.Equals(opt.CurrentlyLoadedModelId, id, StringComparison.OrdinalIgnoreCase);

        bool HasVramForModel(string id, double coldThresholdMb)
        {
            if (freeVramMb <= 0) return true;
            return IsAlreadyLoaded(id)
                ? freeVramMb >= MinKvHeadroomMb
                : effectiveFreeForSwitchMb >= coldThresholdMb;
        }

        if (string.Equals(opt.ModelTier, "Fast", StringComparison.OrdinalIgnoreCase))
        {
            reason = "Tier: Fast (Qwen2.5-1.5B INT4) manually selected.";
            return "qwen2.5-1.5b-int4-dml";
        }
        if (string.Equals(opt.ModelTier, "Phi4", StringComparison.OrdinalIgnoreCase))
        {
            if (gpuTempC >= 82.0)
            {
                thermalDowngraded = true;
                reason = $"Phi-4-mini requested, but GPU is warm ({gpuTempC:F0}°C >= 82°C) — capped to Fast (Qwen2.5-1.5B).";
                return "qwen2.5-1.5b-int4-dml";
            }
            if (!HasVramForModel("phi-4-mini-int4-dml", 3700))
            {
                vramDowngraded = true;
                reason = $"Phi-4-mini requested, but live free VRAM ({freeVramMb:F0} MB) is insufficient — downgraded to Fast (Qwen2.5-1.5B).";
                return "qwen2.5-1.5b-int4-dml";
            }
            reason = "Tier: Phi-4-mini 3.8B INT4 manually selected.";
            return "phi-4-mini-int4-dml";
        }
        if (string.Equals(opt.ModelTier, "Smart", StringComparison.OrdinalIgnoreCase))
        {
            if (gpuTempC >= 82.0)
            {
                thermalDowngraded = true;
                reason = $"Smart tier requested, but GPU is warm ({gpuTempC:F0}°C >= 82°C) — capped to Fast (Qwen2.5-1.5B).";
                return "qwen2.5-1.5b-int4-dml";
            }
            if (!HasVramForModel("qwen3-4b-int4-dml", 3300))
            {
                vramDowngraded = true;
                reason = $"Smart tier (Qwen3-4B) requested, but live free VRAM ({freeVramMb:F0} MB) is insufficient — safely downgraded to Fast (Qwen2.5-1.5B).";
                return "qwen2.5-1.5b-int4-dml";
            }
            reason = "Tier: Smart (Qwen3-4B INT4) manually selected.";
            return "qwen3-4b-int4-dml";
        }

        // Sticky-tier hysteresis: if a Smart model (Qwen3-4B or Phi-4-mini) is already warm in VRAM and hardware is healthy
        // with sufficient KV headroom, keep using it instead of paying a ~2s SSD-to-VRAM swap penalty.
        bool smartLoaded = IsAlreadyLoaded("qwen3-4b-int4-dml") || IsAlreadyLoaded("phi-4-mini-int4-dml");
        if (smartLoaded &&
            power == PowerProfile.AcPerformance && gpuTempC < 82.0 && (freeVramMb <= 0 || freeVramMb >= MinKvHeadroomMb))
        {
            reason = $"Sticky-tier hysteresis: {opt.CurrentlyLoadedModelId} is already warm in VRAM ({freeVramMb:F0} MB KV headroom) — avoiding unnecessary 2s swap reload.";
            return opt.CurrentlyLoadedModelId!;
        }

        bool heavyTask = complexity >= 0.62 ||
                         string.Equals(request.ActionPreset, "Explain Code", StringComparison.OrdinalIgnoreCase) ||
                         translation ||
                         (request.Prompt?.Length ?? 0) > 220;

        if (heavyTask && gpuTempC >= 82.0)
        {
            thermalDowngraded = true;
            reason = $"Auto tier capped to Fast (Qwen2.5-1.5B) due to GPU temperature ({gpuTempC:F0}°C >= 82°C).";
            return "qwen2.5-1.5b-int4-dml";
        }

        bool smartFitsAuto = IsAlreadyLoaded("qwen3-4b-int4-dml")
            ? freeVramMb >= MinKvHeadroomMb
            : effectiveFreeForSwitchMb >= 3300;

        if (heavyTask && power == PowerProfile.AcPerformance && smartFitsAuto)
        {
            reason = translation
                ? $"Auto tier selected Smart (Qwen3-4B) for translation on AC power ({freeVramMb:F0} MB free VRAM)."
                : $"Auto tier selected Smart (Qwen3-4B) for higher complexity ({complexity:F2}) on AC power ({freeVramMb:F0} MB free VRAM).";
            return "qwen3-4b-int4-dml";
        }

        if (heavyTask && freeVramMb > 0 && !smartFitsAuto)
        {
            vramDowngraded = true;
            reason = $"Auto tier downgraded to Fast (Qwen2.5-1.5B) because available VRAM is {freeVramMb:F0} MB (< 3300 MB needed for Qwen3-4B).";
            return "qwen2.5-1.5b-int4-dml";
        }

        reason = $"Auto tier selected Fast (Qwen2.5-1.5B) for lowest latency and VRAM efficiency (complexity {complexity:F2}).";
        return "qwen2.5-1.5b-int4-dml";
    }
}
