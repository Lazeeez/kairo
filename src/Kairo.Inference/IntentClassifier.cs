using System.Diagnostics;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Kairo.Inference;

/// <param name="Method">"preset", "rule", "examples" or "small-model".</param>
public sealed record IntentResult(string Intent, double Confidence, string Method, double LatencyMs);

/// <summary>
/// Works out what a request asks for: from the chosen preset, then from words that settle it
/// ("translate", "this screenshot"), then by comparing it with hand-written examples
/// (intent_examples.json) using the multilingual E5 model that also searches local documents.
/// Returns null when none of these can tell; the caller then uses the small trained classifier.
/// </summary>
public sealed class IntentClassifier(OnnxEmbeddingEngine embedder)
{
    private const int Neighbours = 5;

    private static readonly Dictionary<string, string> Presets = new(StringComparer.OrdinalIgnoreCase)
    {
        ["Summarize"] = "summarize", ["Rewrite"] = "rewrite_polish", ["Explain Code"] = "explain_code",
        ["EN ↔ JA"] = "translate_en_ja", ["Tasks"] = "extract_tasks"
    };

    // Only wording that rarely means anything else. Checked in this order: "translate the text in this
    // screenshot" is a translation.
    private static readonly (string Intent, Regex Pattern)[] Rules =
    [
        ("translate_en_ja", Rule(@"\btranslat(e|es|ing|ion)\b|\b(in|into|to) (\w+ )?(japanese|english|keigo)\b|\b(japanese|english) version\b|翻訳|英訳|和訳|(日本語|英語)に(訳|直|して|変)|英語(で|では)(何|なん|どう)")),
        ("visual_qa", Rule(@"\b(this|the|that) (\w+ )?(image|picture|photo|screenshot|snip|diagram|chart|graph)\b|画像|写真|スクリーンショット|スクショ")),
        ("explain_code", Rule(@"```|\b(null ?reference|stack ?trace|regex|compiler?|recursive|this (code|function|method|class|snippet|script|query|loop))\b|スタックトレース|コンパイル|この(コード|関数)"))
    ];

    private readonly object _lock = new();
    private (string Intent, float[] Vector)[]? _examples;

    public IntentResult? Classify(string? prompt, string? preset)
    {
        var sw = Stopwatch.StartNew();
        if (preset != null && Presets.TryGetValue(preset, out string? chosen))
            return new IntentResult(chosen, 1.0, "preset", 0);
        string text = Instruction(prompt);
        if (text.Length == 0) return null;

        foreach (var (intent, pattern) in Rules)
            if (pattern.IsMatch(text)) return new IntentResult(intent, 0.95, "rule", sw.Elapsed.TotalMilliseconds);

        var examples = Examples();
        if (examples.Length == 0) return null;
        var (query, _) = embedder.Embed(text, isQuery: true, maxTokens: 96);
        if (query.Length == 0) return null;
        // E5 puts all texts close together, so what counts is how far a neighbour stands out from the average.
        var scored = examples.Select(e => (e.Intent, Score: Dot(query, e.Vector))).ToArray();
        double average = scored.Average(s => s.Score);
        var votes = scored.OrderByDescending(s => s.Score).Take(Neighbours)
            .GroupBy(s => s.Intent, s => Math.Max(0, s.Score - average))
            .Select(g => (Intent: g.Key, Weight: g.Sum())).OrderByDescending(g => g.Weight).ToArray();
        double total = votes.Sum(v => v.Weight);
        return total <= 0 ? null : new IntentResult(votes[0].Intent, votes[0].Weight / total, "examples", sw.Elapsed.TotalMilliseconds);
    }

    // A request states what it wants at the start or the end; pasted text in between would mislead the rules.
    private static string Instruction(string? prompt)
    {
        string text = (prompt ?? "").Trim();
        return text.Length <= 300 ? text : text[..200] + " … " + text[^100..];
    }

    private (string Intent, float[] Vector)[] Examples()
    {
        lock (_lock)
        {
            if (_examples != null) return _examples;
            if (!embedder.IsAvailable) return [];
            return _examples = LoadExamples()
                .SelectMany(e => e.Value.Select(text => (e.Key, embedder.Embed(text, isQuery: true, maxTokens: 96).Embedding)))
                .ToArray();
        }
    }

    public static IReadOnlyDictionary<string, string[]> LoadExamples()
    {
        using var stream = typeof(IntentClassifier).Assembly.GetManifestResourceStream("intent_examples.json")!;
        return JsonSerializer.Deserialize<Dictionary<string, string[]>>(stream)!;
    }

    internal static double Dot(float[] a, float[] b)
    {
        int n = Math.Min(a.Length, b.Length);
        double sum = 0;
        for (int i = 0; i < n; i++) sum += a[i] * b[i];
        return sum;
    }

    private static Regex Rule(string pattern) =>
        new(pattern, RegexOptions.Compiled | RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);
}
