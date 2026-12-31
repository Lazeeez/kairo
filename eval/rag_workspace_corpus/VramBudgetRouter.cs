using System;

namespace Kairo.Core.Routing;

/// <summary>
/// DirectML VRAM admission and thermal step-down policy for 6 GB commercial Windows laptops.
/// Prevents GPU thrashing between Qwen3-4B (Smart) and Qwen2.5-1.5B (Fast) across consecutive turns.
/// </summary>
public sealed class VramBudgetRouter
{
    public const string ErrorCodeDmlOom = "ERR_DML_OOM_4096";
    public const double KvCacheHeadroomMb = 400.0;
    public const double SmartModelThresholdMb = 3100.0;
    public const double Phi4ModelThresholdMb = 3700.0;
    public const double FastModelThresholdMb = 1600.0;
    public const double ThermalCapCelsius = 82.0;
    public const double ThermalCpuFallbackCelsius = 88.0;

    public static double ComputeCreditedFreeVramMb(double liveFreeVramMb, string? residentModelId)
    {
        double residentCreditMb = residentModelId switch
        {
            "qwen3-4b-int4-dml" => 3100.0,
            "phi-4-mini-int4-dml" => 3500.0,
            "qwen2.5-1.5b-int4-dml" => 1400.0,
            _ => 0.0
        };
        return liveFreeVramMb + residentCreditMb;
    }

    public static string SelectModelOrThrow(double liveFreeVramMb, double gpuTempC, string? residentModelId, bool wantsSmart)
    {
        if (gpuTempC >= ThermalCpuFallbackCelsius)
            return "cpu-int8-fallback";

        if (gpuTempC >= ThermalCapCelsius)
            return "qwen2.5-1.5b-int4-dml";

        if (wantsSmart && residentModelId == "qwen3-4b-int4-dml" && liveFreeVramMb >= KvCacheHeadroomMb)
            return "qwen3-4b-int4-dml";

        double credited = ComputeCreditedFreeVramMb(liveFreeVramMb, residentModelId);
        if (wantsSmart && credited >= SmartModelThresholdMb)
            return "qwen3-4b-int4-dml";

        if (credited >= FastModelThresholdMb)
            return "qwen2.5-1.5b-int4-dml";

        throw new InvalidOperationException($"{ErrorCodeDmlOom}: free VRAM {liveFreeVramMb:0} MB below DirectML floor.");
    }
}
