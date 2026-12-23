using System.Diagnostics;
using System.Text;
using Whisper.net;

namespace Kairo.Inference;

/// <summary>
/// Real 100% local offline speech-to-text using Whisper.net (ggml-base.bin).
/// Supports English, Japanese, and automatic language detection with zero cloud calls.
/// </summary>
public sealed class WhisperAsrEngine : IDisposable
{
    private readonly string _modelPath;
    private readonly Action _ensureTrusted;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private WhisperFactory? _factory;

    public bool ModelExists => File.Exists(_modelPath);
    public bool IsLoaded => _factory != null;

    /// <param name="modelPath">Path of the GGML model file.</param>
    /// <param name="ensureTrusted">Called before the file is loaded; throws to refuse.</param>
    public WhisperAsrEngine(string modelPath, Action ensureTrusted)
    {
        _ensureTrusted = ensureTrusted;
        _modelPath = modelPath;
    }

    public async Task<(string Transcript, string DetectedLanguage, double LatencyMs)> TranscribeAsync(
        float[] pcm16kMono,
        string language = "auto",
        CancellationToken ct = default)
    {
        if (pcm16kMono.Length == 0 || !ModelExists)
            return (string.Empty, "none", 0);

        await _gate.WaitAsync(ct);
        try
        {
            var sw = Stopwatch.StartNew();
            if (_factory == null)
            {
                _ensureTrusted();
                _factory = WhisperFactory.FromPath(_modelPath);
            }

            using var processor = _factory.CreateBuilder()
                .WithLanguage(language)
                .WithThreads(Math.Clamp(Environment.ProcessorCount / 2, 2, 6))
                .Build();

            var sb = new StringBuilder();
            string detectedLang = language;

            await foreach (var segment in processor.ProcessAsync(pcm16kMono, ct))
            {
                if (!string.IsNullOrWhiteSpace(segment.Text))
                {
                    sb.Append(segment.Text.Trim()).Append(' ');
                }
                if (!string.IsNullOrWhiteSpace(segment.Language))
                    detectedLang = segment.Language;
            }

            sw.Stop();
            return (sb.ToString().Trim(), detectedLang, Math.Round(sw.Elapsed.TotalMilliseconds, 1));
        }
        finally
        {
            _gate.Release();
        }
    }

    public void Dispose()
    {
        try { _factory?.Dispose(); } catch { }
        _factory = null;
        _gate.Dispose();
    }
}
