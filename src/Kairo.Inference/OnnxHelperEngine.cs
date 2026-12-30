using System.Diagnostics;
using System.Text.Json;
using System.Text.RegularExpressions;
using Kairo.Core;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Kairo.Inference;

/// <summary>
/// Runs fast auxiliary ONNX models (Intent/Privacy Router, Ink Gesture CNN, Audio VAD CNN,
/// Pretrained ResNet-18 Vision) on DirectML GPU or CPU, plus hardware benchmarking.
/// </summary>
public sealed class OnnxHelperEngine
{
    private static readonly Regex TokenizerRegex = new(@"[a-z0-9_@#\$%\.-]+|[\u3040-\u30ff\u4e00-\u9fff]+", RegexOptions.Compiled);

    private readonly ModelCatalog _catalog;
    private readonly Dictionary<string, int> _vocab;
    private readonly string[] _intents;
    private readonly string[] _inkLabels;
    private readonly string[] _audioLabels;
    private readonly int _maxSeqLen;

    public OnnxHelperEngine(ModelCatalog catalog)
    {
        _catalog = catalog;
        string vocabPath = catalog.ResolveFilePath(catalog.Manifest.VocabFile);
        string labelsPath = catalog.ResolveFilePath(catalog.Manifest.LabelsFile);

        _vocab = JsonSerializer.Deserialize<Dictionary<string, int>>(File.ReadAllText(vocabPath))
                 ?? new Dictionary<string, int> { ["<pad>"] = 0, ["<unk>"] = 1 };

        using var doc = JsonDocument.Parse(File.ReadAllText(labelsPath));
        _intents = doc.RootElement.GetProperty("intents").EnumerateArray().Select(e => e.GetString()!).ToArray();
        _inkLabels = doc.RootElement.GetProperty("ink_gestures").EnumerateArray().Select(e => e.GetString()!).ToArray();
        _audioLabels = doc.RootElement.GetProperty("audio_classes").EnumerateArray().Select(e => e.GetString()!).ToArray();
        _maxSeqLen = doc.RootElement.GetProperty("max_seq_len").GetInt32();
    }

    public long[] EncodeText(string text)
    {
        var ids = new long[_maxSeqLen];
        var matches = TokenizerRegex.Matches((text ?? string.Empty).ToLowerInvariant());
        int count = Math.Min(matches.Count, _maxSeqLen);
        for (int i = 0; i < count; i++)
        {
            ids[i] = _vocab.TryGetValue(matches[i].Value, out int id) ? id : 1;
        }
        return ids;
    }

    public (string Intent, double Confidence, SensitivityTier Sensitivity, double Complexity, double LatencyMs, string Provider)
        ClassifyIntentAndSensitivity(string text, bool preferDirectMl = false)
    {
        string modelId = preferDirectMl ? "intent-router-fp32" : "intent-router-int8";
        using var lease = _catalog.AcquireSession(modelId, preferDirectMl);
        var session = lease.Session;
        string ep = lease.ActualEp;

        var ids = EncodeText(text);
        var tensor = new DenseTensor<long>(ids, [1, _maxSeqLen]);
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("input_ids", tensor) };

        var sw = Stopwatch.StartNew();
        using var outputs = session.Run(inputs);
        sw.Stop();

        var intentLogits = outputs[0].AsEnumerable<float>().ToArray();
        var sensLogits = outputs[1].AsEnumerable<float>().ToArray();
        float complexity = outputs[2].AsEnumerable<float>().First();

        var (iIdx, iProb) = ArgMaxSoftmax(intentLogits);
        var (sIdx, _) = ArgMaxSoftmax(sensLogits);

        return (
            _intents[Math.Clamp(iIdx, 0, _intents.Length - 1)],
            iProb,
            (SensitivityTier)Math.Clamp(sIdx, 0, 2),
            Math.Clamp(complexity, 0.0, 1.0),
            sw.Elapsed.TotalMilliseconds,
            ep);
    }

    public (string Gesture, double Confidence, double LatencyMs, string Provider)
        ClassifyInkGesture(float[] gray64x64, bool preferDirectMl = false)
    {
        string modelId = preferDirectMl ? "ink-gesture-fp32" : "ink-gesture-int8";
        using var lease = _catalog.AcquireSession(modelId, preferDirectMl);
        var session = lease.Session;
        string ep = lease.ActualEp;

        var tensor = new DenseTensor<float>(gray64x64, [1, 1, 64, 64]);
        var sw = Stopwatch.StartNew();
        using var outputs = session.Run([NamedOnnxValue.CreateFromTensor("ink_image", tensor)]);
        sw.Stop();

        var (idx, prob) = ArgMaxSoftmax(outputs[0].AsEnumerable<float>().ToArray());
        return (_inkLabels[Math.Clamp(idx, 0, _inkLabels.Length - 1)], prob, sw.Elapsed.TotalMilliseconds, ep);
    }

    public (string AudioClass, double VadProbability, double LatencyMs, string Provider)
        ClassifyAudioVad(float[] mel40x48, bool preferDirectMl = false)
    {
        string modelId = preferDirectMl ? "audio-vad-fp32" : "audio-vad-int8";
        using var lease = _catalog.AcquireSession(modelId, preferDirectMl);
        var session = lease.Session;
        string ep = lease.ActualEp;

        var tensor = new DenseTensor<float>(mel40x48, [1, 1, 40, 48]);
        var sw = Stopwatch.StartNew();
        using var outputs = session.Run([NamedOnnxValue.CreateFromTensor("mel_spectrogram", tensor)]);
        sw.Stop();

        var (idx, _) = ArgMaxSoftmax(outputs[0].AsEnumerable<float>().ToArray());
        float vad = outputs[1].AsEnumerable<float>().First();
        return (_audioLabels[Math.Clamp(idx, 0, _audioLabels.Length - 1)], vad, sw.Elapsed.TotalMilliseconds, ep);
    }

    private static readonly float[] ImageNetMean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] ImageNetStd = [0.229f, 0.224f, 0.225f];

    public (string SceneTag, double Confidence, double LatencyMs, string Provider)
        ClassifyVisionScene(float[] rgb224x224, bool preferDirectMl = true)
    {
        string modelId = preferDirectMl ? "vision-resnet18-fp32" : "vision-resnet18-int8";
        using var lease = _catalog.AcquireSession(modelId, preferDirectMl);
        var session = lease.Session;
        string ep = lease.ActualEp;

        float[] normalized = VisionNormalization.NormalizeIfUnitRange(rgb224x224, ImageNetMean, ImageNetStd);
        var tensor = new DenseTensor<float>(normalized, [1, 3, 224, 224]);
        var sw = Stopwatch.StartNew();
        using var outputs = session.Run([NamedOnnxValue.CreateFromTensor("rgb_image", tensor)]);
        sw.Stop();

        var logits = outputs[0].AsEnumerable<float>().ToArray();
        var (idx, prob) = ArgMaxSoftmax(logits);
        return (MapImageNetIndexToWorkspaceTag(idx), prob, sw.Elapsed.TotalMilliseconds, ep);
    }

    public BenchmarkRow BenchmarkModel(string modelId, bool preferDirectMl, int warmup = 5, int iterations = 30)
    {
        var entry = _catalog.GetEntry(modelId);
        using var lease = _catalog.AcquireSession(modelId, preferDirectMl);
        var session = lease.Session;
        string actualEp = lease.ActualEp;

        List<NamedOnnxValue> inputs = entry.Family switch
        {
            "intent_router" => [NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(EncodeText("explain directml fallback latency and memory profile"), [1, _maxSeqLen]))],
            "ink_gesture" => [NamedOnnxValue.CreateFromTensor("ink_image", new DenseTensor<float>(new float[64 * 64], [1, 1, 64, 64]))],
            "audio_vad" => [NamedOnnxValue.CreateFromTensor("mel_spectrogram", new DenseTensor<float>(new float[40 * 48], [1, 1, 40, 48]))],
            "vision_scene" => [NamedOnnxValue.CreateFromTensor("rgb_image", new DenseTensor<float>(new float[3 * 224 * 224], [1, 3, 224, 224]))],
            _ => throw new NotSupportedException($"Unsupported benchmark family: {entry.Family}")
        };

        for (int i = 0; i < warmup; i++)
        {
            using var _ = session.Run(inputs);
        }

        var times = new List<double>(iterations);
        for (int i = 0; i < iterations; i++)
        {
            var sw = Stopwatch.StartNew();
            using var _ = session.Run(inputs);
            sw.Stop();
            times.Add(sw.Elapsed.TotalMilliseconds);
        }

        times.Sort();
        double p50 = Percentile(times, 0.50);
        double p95 = Percentile(times, 0.95);
        double mean = times.Average();
        double wsMb = Math.Round(Process.GetCurrentProcess().WorkingSet64 / (1024.0 * 1024.0), 1);

        return new BenchmarkRow(
            modelId, entry.Family, entry.Precision, actualEp,
            Math.Round(entry.SizeBytes / (1024.0 * 1024.0), 2),
            Math.Round(mean, 2), Math.Round(p50, 2), Math.Round(p95, 2),
            wsMb, entry.SloP95LatencyMs, p95 <= entry.SloP95LatencyMs);
    }

    private static (int Index, double Probability) ArgMaxSoftmax(float[] logits)
    {
        float max = logits.Max();
        double sum = 0;
        int bestIdx = 0;
        float bestVal = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                bestIdx = i;
            }
            sum += Math.Exp(logits[i] - max);
        }
        double prob = Math.Exp(bestVal - max) / Math.Max(sum, 1e-9);
        return (bestIdx, prob);
    }

    private static double Percentile(List<double> sorted, double p)
    {
        if (sorted.Count == 0) return 0;
        int idx = (int)Math.Clamp(Math.Ceiling(p * sorted.Count) - 1, 0, sorted.Count - 1);
        return sorted[idx];
    }

    private static string MapImageNetIndexToWorkspaceTag(int idx) => idx switch
    {
        916 => "web_page_or_ui",
        620 or 681 => "laptop_workstation",
        664 or 782 or 527 => "monitor_screen_content",
        508 => "keyboard_or_code_view",
        921 or 917 => "document_or_book_page",
        922 => "menu_or_table_layout",
        748 => "diagram_or_whiteboard",
        _ => $"visual_scene_cls_{idx}"
    };
}

public sealed record BenchmarkRow(
    string ModelId,
    string Family,
    string Precision,
    string ExecutionProvider,
    double SizeMb,
    double MeanMs,
    double P50Ms,
    double P95Ms,
    double WorkingSetMb,
    double SloP95Ms,
    bool SloPassed);
