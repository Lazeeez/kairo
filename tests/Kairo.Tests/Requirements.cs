using System.Diagnostics;
using Kairo.Inference;
using Xunit;

namespace Kairo.Tests;

/// <summary>Reports the test as skipped, not passed, when model files are not installed.</summary>
public sealed class RequiresModelsFactAttribute : FactAttribute
{
    public RequiresModelsFactAttribute(params string[] files)
    {
        string root = ModelCatalog.ResolveModelsRoot();
        var missing = files.Where(f => !File.Exists(Path.Combine(root, f))).ToList();
        if (missing.Count > 0)
            Skip = $"Model files not installed: {string.Join(", ", missing)}. Run Setup-Kairo.ps1 to include this test.";
    }
}

/// <summary>Reports the test as skipped, not passed, when Python cannot import epzero.</summary>
public sealed class RequiresEpzeroFactAttribute : FactAttribute
{
    private static readonly bool Available = Probe();

    public RequiresEpzeroFactAttribute()
    {
        if (!Available) Skip = "Python with the epzero package is not available (pip install epzero).";
    }

    private static bool Probe()
    {
        try
        {
            string python = Environment.GetEnvironmentVariable("KAIRO_PYTHON") is { Length: > 0 } p ? p : "python";
            using var proc = Process.Start(new ProcessStartInfo(python, "-c \"import epzero\"")
            {
                UseShellExecute = false, CreateNoWindow = true, RedirectStandardError = true
            })!;
            _ = proc.StandardError.ReadToEndAsync();
            return proc.WaitForExit(30000) && proc.ExitCode == 0;
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or InvalidOperationException)
        {
            return false;
        }
    }
}
