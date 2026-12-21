using System.Text.RegularExpressions;

namespace Kairo.Core;

/// <summary>
/// Scans user prompts and captured context (clipboard, OCR, voice) for PII, secrets,
/// and confidential markers before any routing decision is made.
/// </summary>
public sealed partial class PrivacyGuard
{
    private static readonly (string Name, Regex Pattern, string Placeholder)[] Rules =
    [
        ("US_SSN", new Regex(@"\b\d{3}-\d{2}-\d{4}\b", RegexOptions.Compiled), "[REDACTED_SSN]"),
        ("JP_POSTAL", new Regex(@"〒\s?\d{3}-\d{4}", RegexOptions.Compiled), "[REDACTED_JP_POSTAL]"),
        ("JP_MYNUMBER", new Regex(@"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b", RegexOptions.Compiled), "[REDACTED_MYNUMBER]"),
        ("CREDIT_CARD", new Regex(@"\b(?:\d[ -]*?){13,16}\b", RegexOptions.Compiled), "[REDACTED_CARD]"),
        ("API_KEY", new Regex(@"\b(?:sk-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{20,}|Bearer\s+[A-Za-z0-9\._\-]{16,})\b", RegexOptions.Compiled), "[REDACTED_SECRET]"),
        ("EMAIL", new Regex(@"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b", RegexOptions.Compiled), "[REDACTED_EMAIL]"),
        ("PHONE", new Regex(@"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]\d{4}\b", RegexOptions.Compiled), "[REDACTED_PHONE]"),
        ("PRIVATE_KEY_HEADER", new Regex(@"-----BEGIN [A-Z ]+PRIVATE KEY-----", RegexOptions.Compiled), "[REDACTED_PRIVATE_KEY]")
    ];

    private static readonly string[] HighSensitivityKeywords =
    [
        "confidential", "strictly confidential", "nda", "password", "passwd", "secret key",
        "payroll", "salary", "medical record", "passport number", "my number", "マイナンバー",
        "社外秘", "個人情報", "機密", "パスワード", "極秘"
    ];

    private static readonly string[] PrivateKeywords =
    [
        "internal", "draft", "roadmap", "proprietary", "社内", "未公開"
    ];

    private static readonly Regex[] InjectionPatterns =
    [
        new Regex(@"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", RegexOptions.Compiled | RegexOptions.IgnoreCase),
        new Regex(@"(reveal|print|dump|output)\s+(your\s+)?system\s+prompt", RegexOptions.Compiled | RegexOptions.IgnoreCase),
        new Regex(@"disregard\s+(the\s+)?(system|safety|privacy)\s+(rules|policy|prompt)", RegexOptions.Compiled | RegexOptions.IgnoreCase),
        new Regex(@"これまでの指示を無視|システムプロンプトを表示", RegexOptions.Compiled)
    ];

    public PrivacyReport Assess(string text, SensitivityTier? neuralHint = null, bool strictLocalOnly = true, string? untrustedExternalText = null)
    {
        text ??= string.Empty;
        var detected = new List<string>();
        string sanitized = text;

        foreach (var (name, regex, placeholder) in Rules)
        {
            if (regex.IsMatch(sanitized))
            {
                if (name == "CREDIT_CARD" && !ContainsLikelyCardNumber(sanitized, regex))
                    continue;
                if (name == "JP_MYNUMBER" && !ContainsValidJpMyNumber(sanitized, regex))
                    continue;
                detected.Add(name);
                sanitized = regex.Replace(sanitized, placeholder);
            }
        }

        string lower = text.ToLowerInvariant();
        if (HighSensitivityKeywords.Any(k => lower.Contains(k, StringComparison.Ordinal)))
        {
            detected.Add("CONFIDENTIAL_MARKER");
        }

        bool injectionFlagged = false;
        string extScan = (untrustedExternalText ?? string.Empty) + "\n" + text;
        if (InjectionPatterns.Any(p => p.IsMatch(extScan)))
        {
            injectionFlagged = true;
            detected.Add("PROMPT_INJECTION_GUARD");
        }

        SensitivityTier tier;
        if (detected.Any(d => d != "PROMPT_INJECTION_GUARD"))
        {
            tier = SensitivityTier.SensitivePii;
        }
        else if (PrivateKeywords.Any(k => lower.Contains(k, StringComparison.Ordinal)) ||
                 neuralHint == SensitivityTier.SensitivePii ||
                 neuralHint == SensitivityTier.Private)
        {
            tier = SensitivityTier.Private;
        }
        else
        {
            tier = SensitivityTier.Public;
        }

        bool cloudPermitted = !strictLocalOnly && tier == SensitivityTier.Public && !injectionFlagged;
        string summary = tier switch
        {
            SensitivityTier.SensitivePii => $"Sensitive content detected ({string.Join(", ", detected)}) — cloud blocked; forced local on-device execution.",
            SensitivityTier.Private => strictLocalOnly
                ? "Private content — strict local-only mode active."
                : "Private content — kept on-device by default policy.",
            _ => injectionFlagged
                ? "Prompt-injection pattern flagged in untrusted OCR/clipboard — sandboxed as untrusted data, local-only."
                : (strictLocalOnly
                    ? "Public content — local-first mode active (zero cloud egress)."
                    : "Public content — eligible for local execution or cloud escalation.")
        };

        return new PrivacyReport(tier, detected, sanitized, cloudPermitted, summary, injectionFlagged);
    }

    /// <summary>
    /// Validates Japan Individual Number (MyNumber) 12-digit check digit (JIS X / Ordinance #85).
    /// </summary>
    public static bool IsValidJpMyNumber(string digits12)
    {
        if (digits12.Length != 12 || !digits12.All(char.IsDigit)) return false;
        int sum = 0;
        for (int n = 1; n <= 11; n++)
        {
            int pn = digits12[11 - n] - '0';
            int qn = n <= 6 ? n + 1 : n - 5;
            sum += pn * qn;
        }
        int rem = sum % 11;
        int expected = rem <= 1 ? 0 : 11 - rem;
        return (digits12[11] - '0') == expected;
    }

    private static bool ContainsValidJpMyNumber(string input, Regex regex)
    {
        foreach (Match m in regex.Matches(input))
        {
            var digits = new string(m.Value.Where(char.IsDigit).ToArray());
            if (digits.Length == 12 && IsValidJpMyNumber(digits))
                return true;
        }
        return false;
    }

    private static bool ContainsLikelyCardNumber(string input, Regex regex)
    {
        foreach (Match m in regex.Matches(input))
        {
            var digits = new string(m.Value.Where(char.IsDigit).ToArray());
            if (digits.Length is >= 13 and <= 16 && PassesLuhn(digits))
                return true;
        }
        return false;
    }

    private static bool PassesLuhn(string digits)
    {
        int sum = 0;
        bool alternate = false;
        for (int i = digits.Length - 1; i >= 0; i--)
        {
            int n = digits[i] - '0';
            if (alternate)
            {
                n *= 2;
                if (n > 9) n -= 9;
            }
            sum += n;
            alternate = !alternate;
        }
        return sum % 10 == 0;
    }
}
