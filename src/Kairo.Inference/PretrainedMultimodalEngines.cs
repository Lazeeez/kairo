using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Kairo.Inference;

internal static class VisionNormalization
{
    /// <summary>
    /// Applies per-channel (x - mean) / std normalization when the input tensor is in raw [0, 1] RGB NCHW range.
    /// Pre-normalized tensors outside [0, 1] are returned untouched so existing callers never double-normalize.
    /// </summary>
    public static float[] NormalizeIfUnitRange(float[] rgbNchw, float[] mean, float[] std)
    {
        if (rgbNchw.Length == 0 || rgbNchw.Length % 3 != 0)
            return rgbNchw;

        for (int i = 0; i < rgbNchw.Length; i++)
        {
            float v = rgbNchw[i];
            if (v < -1e-4f || v > 1.0001f)
                return rgbNchw;
        }

        int plane = rgbNchw.Length / 3;
        var output = new float[rgbNchw.Length];
        for (int c = 0; c < 3; c++)
        {
            float m = mean[c];
            float invStd = 1f / std[c];
            int offset = c * plane;
            for (int i = 0; i < plane; i++)
                output[offset + i] = (rgbNchw[offset + i] - m) * invStd;
        }
        return output;
    }
}

/// <summary>
/// Runs the real pretrained Silero VAD v5 ONNX model (16 kHz, 512-sample windows)
/// for accurate speech activity detection and hands-free voice end-pointing.
/// </summary>
public sealed class SileroVadEngine
{
    private readonly ModelCatalog _catalog;

    public bool IsAvailable => _catalog.Manifest.Models.Any(m => m.Id == "silero-vad-v5") &&
                               File.Exists(_catalog.ResolveFilePath("onnx/silero_vad_v5.onnx"));

    public SileroVadEngine(ModelCatalog catalog)
    {
        _catalog = catalog;
    }

    public (double PeakSpeechProb, double MeanSpeechProb, double LatencyMs) AnalyzeAudio(float[] pcm16k)
    {
        if (!IsAvailable || pcm16k.Length < 512)
            return (0, 0, 0);

        using var lease = _catalog.AcquireSession("silero-vad-v5", preferDirectMl: false);
        var session = lease.Session;
        var state = new float[2 * 1 * 128];
        var srTensor = new DenseTensor<long>(new long[] { 16000 }, ReadOnlySpan<int>.Empty);

        int windows = Math.Min(pcm16k.Length / 512, 80); // Analyze up to ~2.5s of frames cleanly
        double maxP = 0, sumP = 0;
        var sw = Stopwatch.StartNew();

        for (int w = 0; w < windows; w++)
        {
            var chunk = new float[512];
            Array.Copy(pcm16k, w * 512, chunk, 0, 512);

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(chunk, [1, 512])),
                NamedOnnxValue.CreateFromTensor("state", new DenseTensor<float>(state, [2, 1, 128])),
                NamedOnnxValue.CreateFromTensor("sr", srTensor)
            };

            using var outputs = session.Run(inputs);
            float prob = outputs[0].AsEnumerable<float>().First();
            state = outputs[1].AsEnumerable<float>().ToArray();

            if (prob > maxP) maxP = prob;
            sumP += prob;
        }

        sw.Stop();
        return (Math.Round(maxP, 4), Math.Round(sumP / Math.Max(1, windows), 4), Math.Round(sw.Elapsed.TotalMilliseconds, 2));
    }

    public double EvaluateSingleWindow512(float[] chunk512)
    {
        if (!IsAvailable || chunk512.Length < 512) return 0;
        try
        {
            using var lease = _catalog.AcquireSession("silero-vad-v5", preferDirectMl: false);
            var session = lease.Session;
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input", new DenseTensor<float>(chunk512, [1, 512])),
                NamedOnnxValue.CreateFromTensor("state", new DenseTensor<float>(new float[2 * 1 * 128], [2, 1, 128])),
                NamedOnnxValue.CreateFromTensor("sr", new DenseTensor<long>(new long[] { 16000 }, ReadOnlySpan<int>.Empty))
            };
            using var outputs = session.Run(inputs);
            return outputs[0].AsEnumerable<float>().First();
        }
        catch { return 0; }
    }
}

/// <summary>
/// Zero-shot visual semantic understanding using pretrained CLIP ViT-B/32 Vision INT8 ONNX
/// matched against 22 precomputed CLIP text concept embeddings (charts, code IDEs, UI dialogs,
/// architecture diagrams, tables, Japanese pages, and hand-drawn sketches).
/// </summary>
public sealed class ClipVisionEngine
{
    private sealed class ConceptFile
    {
        [JsonPropertyName("concepts")] public List<ConceptItem> Concepts { get; set; } = [];
    }

    private sealed class ConceptItem
    {
        [JsonPropertyName("id")] public string Id { get; set; } = "";
        [JsonPropertyName("description")] public string Description { get; set; } = "";
        [JsonPropertyName("embedding")] public float[] Embedding { get; set; } = [];
    }

    private readonly ModelCatalog _catalog;
    private readonly List<ConceptItem> _concepts = [];

    public bool IsAvailable => _concepts.Count > 0 &&
                               _catalog.Manifest.Models.Any(m => m.Id == "clip-vit-b32-vision-int8") &&
                               File.Exists(_catalog.ResolveFilePath("onnx/clip_vit_b32_vision_int8.onnx"));

    public ClipVisionEngine(ModelCatalog catalog)
    {
        _catalog = catalog;
        string conceptsPath = _catalog.ResolveFilePath("onnx/clip_visual_concepts.json");
        if (File.Exists(conceptsPath))
        {
            try
            {
                var data = JsonSerializer.Deserialize<ConceptFile>(File.ReadAllText(conceptsPath));
                if (data?.Concepts != null) _concepts.AddRange(data.Concepts);
            }
            catch { }
        }
    }

    private static readonly float[] ClipMean = [0.48145466f, 0.4578275f, 0.40821073f];
    private static readonly float[] ClipStd = [0.26862954f, 0.26130258f, 0.27577711f];

    public (IReadOnlyList<(string Id, string Description, double Score)> TopMatches, double LatencyMs, string Provider)
        AnalyzeImage(float[] rgb224x224Nchw, int topK = 3)
    {
        if (!IsAvailable || rgb224x224Nchw.Length != 3 * 224 * 224)
            return ([], 0, "none");

        using var lease = _catalog.AcquireSession("clip-vit-b32-vision-int8", preferDirectMl: false);
        var session = lease.Session;
        string ep = lease.ActualEp;
        float[] normalized = VisionNormalization.NormalizeIfUnitRange(rgb224x224Nchw, ClipMean, ClipStd);
        var tensor = new DenseTensor<float>(normalized, [1, 3, 224, 224]);

        var sw = Stopwatch.StartNew();
        using var outputs = session.Run([NamedOnnxValue.CreateFromTensor("pixel_values", tensor)]);
        sw.Stop();

        var emb = outputs[0].AsEnumerable<float>().ToArray();
        double norm = Math.Sqrt(emb.Sum(x => (double)x * x)) + 1e-8;
        for (int i = 0; i < emb.Length; i++) emb[i] = (float)(emb[i] / norm);

        // Compute temperature-scaled cosine similarity & softmax probabilities over all concepts
        var rawDots = new double[_concepts.Count];
        double maxLogit = double.NegativeInfinity;
        for (int c = 0; c < _concepts.Count; c++)
        {
            var ce = _concepts[c].Embedding;
            double dot = 0;
            int len = Math.Min(emb.Length, ce.Length);
            for (int i = 0; i < len; i++) dot += emb[i] * ce[i];
            rawDots[c] = dot * 15.0; // CLIP logit temperature scaling
            if (rawDots[c] > maxLogit) maxLogit = rawDots[c];
        }

        double expSum = rawDots.Sum(v => Math.Exp(v - maxLogit));
        var ranked = _concepts
            .Select((c, idx) => (c.Id, c.Description, Score: Math.Round(Math.Exp(rawDots[idx] - maxLogit) / Math.Max(expSum, 1e-9), 4)))
            .OrderByDescending(x => x.Score)
            .Take(topK)
            .ToList();

        return (ranked, Math.Round(sw.Elapsed.TotalMilliseconds, 2), ep);
    }
}
