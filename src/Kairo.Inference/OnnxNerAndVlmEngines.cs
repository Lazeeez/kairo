using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace Kairo.Inference;

public interface IVisionLanguageEngine
{
    bool IsAvailable { get; }
    (string Caption, double LatencyMs, string Provider) GenerateCaption(float[] rgb224x224Nchw, int maxTokens = 20);
}

/// <summary>
/// Pretrained multilingual BERT NER (QUInt8 ONNX) detecting unstructured PII entities
/// (PER: person names, LOC: addresses/locations, ORG: organizations) across English & Japanese.
/// </summary>
public sealed class OnnxNerPiiEngine
{
    private static readonly Regex BasicTokRegex = new(@"[A-Za-z0-9]+|[\u3040-\u30ff\u4e00-\u9fff]|[^\sA-Za-z0-9\u3040-\u30ff\u4e00-\u9fff]", RegexOptions.Compiled);

    private readonly ModelCatalog _catalog;
    private readonly Dictionary<string, int> _vocab = new(StringComparer.Ordinal);
    private readonly Dictionary<int, string> _id2Label = new();
    private readonly int _clsId = 101;
    private readonly int _sepId = 102;
    private readonly int _unkId = 100;

    public bool IsAvailable => _vocab.Count > 1000 &&
                               _catalog.Manifest.Models.Any(m => m.Id == "mbert-ner-uint8") &&
                               File.Exists(_catalog.ResolveFilePath("onnx/mbert_ner_uint8.onnx"));

    public OnnxNerPiiEngine(ModelCatalog catalog)
    {
        _catalog = catalog;
        string vocabPath = _catalog.ResolveFilePath("onnx/mbert_ner_vocab.txt");
        string cfgPath = _catalog.ResolveFilePath("onnx/mbert_ner_config.json");

        if (File.Exists(vocabPath))
        {
            int idx = 0;
            foreach (string line in File.ReadLines(vocabPath, Encoding.UTF8))
            {
                _vocab.TryAdd(line.TrimEnd('\r', '\n'), idx++);
            }
            if (_vocab.TryGetValue("[CLS]", out int c)) _clsId = c;
            if (_vocab.TryGetValue("[SEP]", out int s)) _sepId = s;
            if (_vocab.TryGetValue("[UNK]", out int u)) _unkId = u;
        }

        if (File.Exists(cfgPath))
        {
            try
            {
                using var doc = JsonDocument.Parse(File.ReadAllText(cfgPath));
                if (doc.RootElement.TryGetProperty("id2label", out var map))
                {
                    foreach (var prop in map.EnumerateObject())
                    {
                        if (int.TryParse(prop.Name, out int id))
                            _id2Label[id] = prop.Value.GetString() ?? "O";
                    }
                }
            }
            catch { }
        }
    }

    public (IReadOnlyList<string> Entities, double LatencyMs) DetectEntities(string text, int maxSeqLen = 96)
    {
        if (!IsAvailable || string.IsNullOrWhiteSpace(text))
            return ([], 0);

        var (allIds, allTokens) = WordPieceEncodeAll(text);
        if (allIds.Count == 0)
            return ([], 0);

        int contentLimit = Math.Max(16, maxSeqLen - 2);
        int overlap = Math.Min(16, contentLimit / 4);
        int stride = Math.Max(1, contentLimit - overlap);

        using var lease = _catalog.AcquireSession("mbert-ner-uint8", preferDirectMl: false);
        var session = lease.Session;

        var entities = new List<string>();
        var sw = Stopwatch.StartNew();

        const int maxWindows = 64;
        int windowCount = 0;
        for (int start = 0; start < allIds.Count && windowCount < maxWindows; start += stride, windowCount++)
        {
            int count = Math.Min(contentLimit, allIds.Count - start);
            int len = count + 2;
            var ids = new long[len];
            var tokens = new string[len];
            ids[0] = _clsId;
            tokens[0] = "[CLS]";
            for (int j = 0; j < count; j++)
            {
                ids[j + 1] = allIds[start + j];
                tokens[j + 1] = allTokens[start + j];
            }
            ids[len - 1] = _sepId;
            tokens[len - 1] = "[SEP]";

            var mask = Enumerable.Repeat(1L, len).ToArray();
            var typeIds = new long[len];

            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(ids, [1, len])),
                NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(mask, [1, len])),
                NamedOnnxValue.CreateFromTensor("token_type_ids", new DenseTensor<long>(typeIds, [1, len]))
            };

            using var outputs = session.Run(inputs);
            var logits = outputs[0].AsEnumerable<float>().ToArray();
            int numClasses = Math.Max(1, logits.Length / len);

            string? curType = null;
            var curText = new StringBuilder();

            for (int i = 1; i < len - 1; i++) // skip [CLS] and [SEP]
            {
                int bestCls = 0;
                float bestVal = float.NegativeInfinity;
                int offset = i * numClasses;
                for (int c = 0; c < numClasses; c++)
                {
                    if (logits[offset + c] > bestVal) { bestVal = logits[offset + c]; bestCls = c; }
                }

                string label = _id2Label.TryGetValue(bestCls, out var lbl) ? lbl : "O";
                if (label == "O")
                {
                    FlushEntity(entities, ref curType, curText);
                    continue;
                }

                string entityType = label.Length > 2 && label[1] == '-' ? label[2..] : label;
                bool isStart = label.StartsWith("B-", StringComparison.Ordinal) || curType != entityType;
                if (isStart)
                {
                    FlushEntity(entities, ref curType, curText);
                    curType = entityType;
                }

                string tok = tokens[i];
                if (tok.StartsWith("##", StringComparison.Ordinal))
                    curText.Append(tok[2..]);
                else
                {
                    if (curText.Length > 0 && IsAscii(tok[0])) curText.Append(' ');
                    curText.Append(tok);
                }
            }
            FlushEntity(entities, ref curType, curText);

            if (start + count >= allIds.Count)
                break;
        }

        sw.Stop();
        return (entities.Distinct(StringComparer.OrdinalIgnoreCase).ToList(), Math.Round(sw.Elapsed.TotalMilliseconds, 2));
    }

    private (List<long> Ids, List<string> Tokens) WordPieceEncodeAll(string text)
    {
        var ids = new List<long>();
        var toks = new List<string>();

        foreach (Match m in BasicTokRegex.Matches(text))
        {
            string word = m.Value;
            if (_vocab.TryGetValue(word, out int exact))
            {
                ids.Add(exact); toks.Add(word);
                continue;
            }

            // Greedy longest-prefix WordPiece split
            int start = 0;
            while (start < word.Length)
            {
                int end = word.Length;
                int matchedId = -1;
                string matchedStr = string.Empty;
                while (end > start)
                {
                    string sub = start == 0 ? word[start..end] : "##" + word[start..end];
                    if (_vocab.TryGetValue(sub, out int id))
                    {
                        matchedId = id; matchedStr = sub;
                        break;
                    }
                    end--;
                }
                if (matchedId == -1)
                {
                    ids.Add(_unkId); toks.Add("[UNK]");
                    break;
                }
                ids.Add(matchedId); toks.Add(matchedStr);
                start = end;
            }
        }

        return (ids, toks);
    }

    private static void FlushEntity(List<string> list, ref string? curType, StringBuilder sb)
    {
        if (curType != null && sb.Length >= 2)
            list.Add($"{curType}:{sb.ToString().Trim()}");
        curType = null;
        sb.Clear();
    }

    private static bool IsAscii(char c) => c < 128;
}

/// <summary>
/// Real generative Vision-Language image captioner using pretrained ViT-GPT2 (QUInt8 ONNX).
/// Generates natural-language English visual captions for non-text screenshots, charts, diagrams, and photos.
/// </summary>
public sealed class ViTGpt2VlmEngine : IVisionLanguageEngine
{
    private const long BosEosId = 50256;

    private readonly ModelCatalog _catalog;
    private readonly Dictionary<int, string> _idToToken = new();

    public bool IsAvailable => _idToToken.Count > 1000 &&
                               _catalog.Manifest.Models.Any(m => m.Id == "vit-gpt2-encoder-q8") &&
                               _catalog.Manifest.Models.Any(m => m.Id == "vit-gpt2-decoder-q8") &&
                               File.Exists(_catalog.ResolveFilePath("onnx/vit_gpt2_encoder_q8.onnx")) &&
                               File.Exists(_catalog.ResolveFilePath("onnx/vit_gpt2_decoder_q8.onnx"));

    public ViTGpt2VlmEngine(ModelCatalog catalog)
    {
        _catalog = catalog;
        string vocabPath = _catalog.ResolveFilePath("onnx/vit_gpt2_vocab.json");
        if (File.Exists(vocabPath))
        {
            try
            {
                var map = JsonSerializer.Deserialize<Dictionary<string, int>>(File.ReadAllText(vocabPath));
                if (map != null)
                {
                    foreach (var kv in map) _idToToken[kv.Value] = kv.Key;
                }
            }
            catch { }
        }
    }

    private static readonly float[] VitMean = [0.5f, 0.5f, 0.5f];
    private static readonly float[] VitStd = [0.5f, 0.5f, 0.5f];

    public (string Caption, double LatencyMs, string Provider) GenerateCaption(float[] rgb224x224Nchw, int maxTokens = 20)
    {
        if (!IsAvailable || rgb224x224Nchw.Length != 3 * 224 * 224)
            return (string.Empty, 0, "none");

        using var encLease = _catalog.AcquireSession("vit-gpt2-encoder-q8", preferDirectMl: false);
        using var decLease = _catalog.AcquireSession("vit-gpt2-decoder-q8", preferDirectMl: false);
        var encSession = encLease.Session;
        var decSession = decLease.Session;
        string ep = encLease.ActualEp;

        var sw = Stopwatch.StartNew();

        // 1. Encode image [1, 3, 224, 224] -> [1, 197, 768] using ViT-GPT2 normalization (mean=0.5, std=0.5)
        float[] normalized = VisionNormalization.NormalizeIfUnitRange(rgb224x224Nchw, VitMean, VitStd);
        var imgTensor = new DenseTensor<float>(normalized, [1, 3, 224, 224]);
        using var encOut = encSession.Run([NamedOnnxValue.CreateFromTensor("pixel_values", imgTensor)]);
        var hiddenTensor = encOut[0].AsTensor<float>().Clone();

        // 2. Autoregressive greedy decoding with GPT-2 decoder
        var tokenIds = new List<long> { BosEosId };
        int steps = Math.Clamp(maxTokens, 4, 28);
        for (int step = 0; step < steps; step++)
        {
            var idTensor = new DenseTensor<long>(tokenIds.ToArray(), [1, tokenIds.Count]);
            var decInputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("input_ids", idTensor),
                NamedOnnxValue.CreateFromTensor("encoder_hidden_states", hiddenTensor)
            };

            using var decOut = decSession.Run(decInputs);
            var logits = decOut[0].AsEnumerable<float>().ToArray();
            int vocabSize = logits.Length / tokenIds.Count;
            int lastOffset = (tokenIds.Count - 1) * vocabSize;

            int bestId = 0;
            float bestVal = float.NegativeInfinity;
            for (int v = 0; v < vocabSize; v++)
            {
                if (logits[lastOffset + v] > bestVal) { bestVal = logits[lastOffset + v]; bestId = v; }
            }

            if (bestId == BosEosId) break;
            tokenIds.Add(bestId);
        }

        sw.Stop();
        string caption = DecodeGpt2Tokens(tokenIds.Skip(1));
        return (caption, Math.Round(sw.Elapsed.TotalMilliseconds, 2), ep);
    }

    private string DecodeGpt2Tokens(IEnumerable<long> ids)
    {
        var sb = new StringBuilder();
        foreach (long id in ids)
        {
            if (_idToToken.TryGetValue((int)id, out string? tok))
                sb.Append(tok);
        }
        // Clean standard GPT-2 byte-BPE whitespace markers
        return sb.ToString()
            .Replace("Ġ", " ")
            .Replace("Ċ", " ")
            .Trim();
    }
}
