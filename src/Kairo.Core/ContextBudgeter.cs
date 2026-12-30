using System.Text;

namespace Kairo.Core;

public sealed record ContextSection(string Header, string Content, int Priority, int MaxTokenCap);

public sealed record BudgetedContextResult(
    string AssembledPrompt,
    int EstimatedTokens,
    int BudgetTokens,
    int DroppedSections);

/// <summary>
/// Deterministic CJK-aware Token Context Budgeter for 4K-context local SLMs.
/// Allocates prompt tokens by priority (User Prompt > System/RAG > VLM/CLIP > OCR/Selection > Clipboard)
/// and trims on clean line/sentence boundaries instead of naive fixed character slicing.
/// </summary>
public static class ContextBudgeter
{
    private static double CharTokenWeight(char c) =>
        ((c >= '\u3040' && c <= '\u30FF') || // Hiragana / Katakana
         (c >= '\u4E00' && c <= '\u9FFF') || // CJK Unified Ideographs
         (c >= '\uFF00' && c <= '\uFFEF'))   // Fullwidth forms
            ? 1.05
            : 0.28;

    /// <summary>
    /// Fast, deterministic token count estimator calibrated for Qwen2.5 &amp; Phi-4 (o200k) tokenizers:
    /// ~1.05 tokens per CJK/Kana char, ~0.28 tokens per ASCII/Latin char.
    /// </summary>
    public static int EstimateTokens(string? text)
    {
        if (string.IsNullOrEmpty(text)) return 0;
        double tokens = 0;
        foreach (char c in text)
            tokens += CharTokenWeight(c);
        return Math.Max(1, (int)Math.Ceiling(tokens));
    }

    private static string TakeWithinTokenBudget(string line, int maxTokens)
    {
        if (string.IsNullOrEmpty(line) || maxTokens <= 0) return string.Empty;
        double tokens = 0;
        int len = 0;
        for (int i = 0; i < line.Length; i++)
        {
            double next = tokens + CharTokenWeight(line[i]);
            if ((int)Math.Ceiling(next) > maxTokens)
                break;
            tokens = next;
            len = i + 1;
        }
        return len > 0 ? line[..len] : line[..1];
    }

    public static string TrimToTokenBudget(string text, int maxTokens)
    {
        if (string.IsNullOrEmpty(text) || maxTokens <= 0) return string.Empty;
        if (EstimateTokens(text) <= maxTokens) return text;

        const string trimSuffix = "\n...[trimmed to token budget]";
        int suffixTokens = EstimateTokens(trimSuffix);
        var lines = text.Replace("\r\n", "\n").Split('\n');
        var sb = new StringBuilder();
        int used = 0;
        foreach (string line in lines)
        {
            int lineTok = EstimateTokens(line) + 1;
            if (used + lineTok > maxTokens)
            {
                if (sb.Length == 0)
                {
                    int contentBudget = Math.Max(1, maxTokens - suffixTokens);
                    sb.Append(TakeWithinTokenBudget(line, contentBudget));
                }
                sb.Append(trimSuffix);
                break;
            }
            if (sb.Length > 0) sb.Append('\n');
            sb.Append(line);
            used += lineTok;
        }
        return sb.ToString().Trim();
    }

    public static BudgetedContextResult Assemble(
        IEnumerable<ContextSection> sections,
        string userPrompt,
        int totalTokenBudget = 1600)
    {
        int promptTokens = EstimateTokens(userPrompt);
        int remaining = Math.Max(128, totalTokenBudget - promptTokens - 32);

        var ordered = sections
            .Where(s => !string.IsNullOrWhiteSpace(s.Content))
            .OrderBy(s => s.Priority)
            .ToList();

        var included = new List<(int OriginalOrder, string Block)>();
        int dropped = 0;
        int idx = 0;

        foreach (var sec in ordered)
        {
            if (remaining < 24)
            {
                dropped++;
                continue;
            }
            int cap = Math.Min(sec.MaxTokenCap, remaining);
            int headerTok = EstimateTokens(sec.Header) + 2;
            string body = TrimToTokenBudget(sec.Content, Math.Max(16, cap - headerTok));
            string block = string.IsNullOrEmpty(sec.Header) ? body : $"{sec.Header}\n{body}";
            int used = EstimateTokens(block) + 2;
            remaining = Math.Max(0, remaining - used);
            included.Add((idx++, block));
        }

        var sb = new StringBuilder();
        foreach (var (_, block) in included)
        {
            sb.AppendLine(block);
            sb.AppendLine();
        }
        sb.Append(userPrompt.Trim());

        string finalPrompt = sb.ToString().Trim();
        return new BudgetedContextResult(finalPrompt, EstimateTokens(finalPrompt), totalTokenBudget, dropped);
    }
}
