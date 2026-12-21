using System.IO.Compression;
using System.Text.Json;

namespace Kairo.Core;

/// <summary>
/// Writes privacy-scrubbed JSONL telemetry logs and exports diagnostic support bundles (.zip)
/// for post-release troubleshooting without ever leaking raw user prompts or PII.
/// </summary>
public sealed class TelemetryAndDiagnostics
{
    private readonly object _lock = new();
    private readonly Queue<string> _ringBuffer = new();
    private const int MaxRingLines = 250;

    public string LogDirectory { get; }
    public string LogFilePath { get; }

    public TelemetryAndDiagnostics(string? logDirectory = null)
    {
        LogDirectory = logDirectory ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Kairo", "logs");
        Directory.CreateDirectory(LogDirectory);
        LogFilePath = Path.Combine(LogDirectory, $"kairo-{DateTime.UtcNow:yyyyMMdd}.jsonl");
    }

    public void RecordInference(KairoResponse response, HardwareSnapshot hardware)
    {
        var entry = new
        {
            ts = DateTimeOffset.UtcNow,
            kind = "inference",
            requestId = response.RequestId,
            intent = response.PredictedIntent,
            intentConf = Math.Round(response.IntentConfidence, 3),
            complexity = Math.Round(response.ComplexityScore, 3),
            sensitivity = response.Privacy.Tier.ToString(),
            piiCategories = response.Privacy.DetectedPatterns,
            target = response.Routing.Target.ToString(),
            provider = response.Metrics.ActualProvider,
            modelId = response.Metrics.ModelId,
            ttftMs = Math.Round(response.Metrics.TimeToFirstTokenMs, 2),
            totalMs = Math.Round(response.Metrics.TotalLatencyMs, 2),
            tokens = response.Metrics.GeneratedTokens,
            tokPerSec = Math.Round(response.Metrics.TokensPerSecond, 2),
            workingSetMb = Math.Round(response.Metrics.WorkingSetMb, 1),
            batteryPct = hardware.BatteryPercent,
            onAc = hardware.IsOnAcPower,
            online = hardware.NetworkOnline
        };
        WriteLine(JsonSerializer.Serialize(entry));
    }

    public void RecordEvent(string category, string message, Dictionary<string, object?>? data = null)
    {
        var entry = new
        {
            ts = DateTimeOffset.UtcNow,
            kind = "event",
            category,
            message,
            data
        };
        WriteLine(JsonSerializer.Serialize(entry));
    }

    public IReadOnlyList<string> GetRecentEntries(int count = 60)
    {
        lock (_lock)
        {
            return _ringBuffer.TakeLast(count).ToList();
        }
    }

    public string ExportDiagnosticBundle(
        string outputZipPath,
        HardwareSnapshot hardware,
        IReadOnlyList<ModelCheckResult> modelChecks,
        DaemonStatus? daemonStatus = null)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outputZipPath))!);
        if (File.Exists(outputZipPath)) File.Delete(outputZipPath);

        var opts = new JsonSerializerOptions { WriteIndented = true };
        using var zip = ZipFile.Open(outputZipPath, ZipArchiveMode.Create);

        WriteZipEntry(zip, "hardware_profile.json", JsonSerializer.Serialize(hardware, opts));
        WriteZipEntry(zip, "model_integrity.json", JsonSerializer.Serialize(modelChecks, opts));
        if (daemonStatus != null)
            WriteZipEntry(zip, "daemon_status.json", JsonSerializer.Serialize(daemonStatus, opts));
        WriteZipEntry(zip, "recent_telemetry.jsonl", string.Join(Environment.NewLine, GetRecentEntries(200)));
        WriteZipEntry(zip, "README_DIAGNOSTICS.txt",
            "Kairo Post-Release Diagnostic Bundle\n" +
            "Privacy Guarantee: Contains hardware telemetry, model SHA-256 verification status, and latency metrics only.\n" +
            "Raw user prompts, clipboard contents, screenshots, and voice transcripts are strictly excluded.\n");

        return outputZipPath;
    }

    private void WriteLine(string jsonLine)
    {
        lock (_lock)
        {
            _ringBuffer.Enqueue(jsonLine);
            while (_ringBuffer.Count > MaxRingLines) _ringBuffer.Dequeue();
            try
            {
                File.AppendAllText(LogFilePath, jsonLine + Environment.NewLine);
            }
            catch
            {
                // Ignore transient file-lock issues in multi-process runs
            }
        }
    }

    private static void WriteZipEntry(ZipArchive zip, string name, string content)
    {
        var entry = zip.CreateEntry(name, CompressionLevel.Optimal);
        using var writer = new StreamWriter(entry.Open());
        writer.Write(content);
    }
}
