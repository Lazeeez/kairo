using System.Runtime.InteropServices;
using Kairo.Core;
using Microsoft.ML.OnnxRuntime;

namespace Kairo.Inference;

public interface IExecutionProviderFactory
{
    string ProviderName { get; }
    string ArchTag { get; }
    int Priority { get; } // Higher = preferred
    bool IsSupported(HardwareSnapshot hardware);
    bool TryConfigure(SessionOptions options);
}

public sealed class QnnNpuProviderFactory : IExecutionProviderFactory
{
    public string ProviderName => "QnnExecutionProvider";
    public string ArchTag => "arm64-qnn";
    public int Priority => 400;

    public bool IsSupported(HardwareSnapshot hw) =>
        hw.NpuAvailable && RuntimeInformation.ProcessArchitecture == Architecture.Arm64;

    public bool TryConfigure(SessionOptions options)
    {
        try
        {
            options.AppendExecutionProvider("QNN", new Dictionary<string, string> { ["backend_path"] = "QnnHtp.dll" });
            return true;
        }
        catch { return false; }
    }
}

public sealed class OpenVinoNpuProviderFactory : IExecutionProviderFactory
{
    public string ProviderName => "OpenVINOExecutionProvider";
    public string ArchTag => "x64-openvino";
    public int Priority => 350;

    public bool IsSupported(HardwareSnapshot hw) =>
        hw.NpuAvailable && RuntimeInformation.ProcessArchitecture == Architecture.X64;

    public bool TryConfigure(SessionOptions options)
    {
        try
        {
            options.AppendExecutionProvider("OpenVINO", new Dictionary<string, string> { ["device_type"] = "NPU_FP16" });
            return true;
        }
        catch { return false; }
    }
}

public sealed class DirectMlGpuProviderFactory : IExecutionProviderFactory
{
    public string ProviderName => "DmlExecutionProvider";
    public string ArchTag => "x64-dml";
    public int Priority => 300;

    public bool IsSupported(HardwareSnapshot hw) => hw.DirectMlAvailable;

    public bool TryConfigure(SessionOptions options)
    {
        try
        {
            options.EnableMemoryPattern = false;
            options.ExecutionMode = ExecutionMode.ORT_SEQUENTIAL;
            options.AppendExecutionProvider_DML(0);
            return true;
        }
        catch { return false; }
    }
}

public sealed class CpuFallbackProviderFactory : IExecutionProviderFactory
{
    public string ProviderName => "CPUExecutionProvider";
    public string ArchTag => "x64-cpu";
    public int Priority => 100;

    public bool IsSupported(HardwareSnapshot hw) => true;

    public bool TryConfigure(SessionOptions options)
    {
        options.IntraOpNumThreads = Math.Clamp(Environment.ProcessorCount / 2, 2, 8);
        options.InterOpNumThreads = 1;
        return true;
    }
}

/// <summary>
/// Multi-silicon Execution Provider plugin router (QNN NPU -> OpenVINO NPU -> DirectML GPU -> CPU)
/// matching hardware capabilities against manifest target_arch tags.
/// NOT IN USE: no session is created through this class, and the project ships only the DirectML build
/// of ONNX Runtime, so the NPU providers cannot load. Models run on DirectML or the CPU.
/// </summary>
public sealed class SiliconEpRouter
{
    private readonly IReadOnlyList<IExecutionProviderFactory> _factories =
    [
        new QnnNpuProviderFactory(),
        new OpenVinoNpuProviderFactory(),
        new DirectMlGpuProviderFactory(),
        new CpuFallbackProviderFactory()
    ];

    public IReadOnlyList<string> GetOrderedCandidateProviders(HardwareSnapshot hardware, ModelEntry? model = null)
    {
        var tags = model?.TargetArch;
        return _factories
            .Where(f => f.IsSupported(hardware))
            .Where(f => tags == null || tags.Count == 0 || tags.Contains(f.ArchTag, StringComparer.OrdinalIgnoreCase) || f.Priority == 100)
            .OrderByDescending(f => f.Priority)
            .Select(f => f.ProviderName)
            .ToList();
    }

    public (SessionOptions Options, string SelectedProvider) CreateBestSessionOptions(HardwareSnapshot hardware, ModelEntry model)
    {
        var candidates = _factories
            .Where(f => f.IsSupported(hardware))
            .Where(f => model.TargetArch == null || model.TargetArch.Count == 0 ||
                        model.TargetArch.Contains(f.ArchTag, StringComparer.OrdinalIgnoreCase) || f.Priority == 100)
            .OrderByDescending(f => f.Priority);

        foreach (var factory in candidates)
        {
            var opts = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
            if (factory.TryConfigure(opts))
                return (opts, factory.ProviderName);
            opts.Dispose();
        }

        var fallback = new SessionOptions { GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL };
        return (fallback, "CPUExecutionProvider");
    }
}
