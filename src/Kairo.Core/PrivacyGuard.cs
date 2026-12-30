using System.Text;
using System.Text.RegularExpressions;

namespace Kairo.Core;

/// <summary>
/// Scans user prompts and captured context (clipboard, OCR, voice) for PII, secrets,
/// and confidential markers before any routing decision is made.
/// </summary>
public sealed partial class PrivacyGuard
{
    // .NET's \b treats Japanese characters as word characters, so "番号は123456789018です" has no
    // word boundary around the digits. These two edges only look at ASCII letters and digits.
    private const string Start = "(?<![A-Za-z0-9_])";
    private const string End = "(?![A-Za-z0-9_])";

    private static readonly (string Name, Regex Pattern, string Placeholder)[] Rules =
    [
        ("PRIVATE_KEY_HEADER", Rule(@"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY(?: BLOCK)?-----(?:[\s\S]*?-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY(?: BLOCK)?-----|[\s\S]*)"), "[REDACTED_PRIVATE_KEY]"),
        ("API_KEY", Rule(
            Start + "(?:" +
            @"sk-[A-Za-z0-9_\-]{12,}" +                                    // OpenAI, Anthropic
            @"|[sr]k_(?:live|test)_[A-Za-z0-9]{16,}" +                      // Stripe
            @"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}" +   // GitHub
            @"|glpat-[A-Za-z0-9_\-]{20,}" +                                 // GitLab
            @"|xox[a-z]-[A-Za-z0-9\-]{10,}|xapp-[A-Za-z0-9\-]{10,}" +       // Slack
            @"|(?:AKIA|ASIA)[0-9A-Z]{16}" +                                 // AWS access key ID
            @"|AIza[0-9A-Za-z\-_]{20,}" +                                   // Google
            @"|hf_[A-Za-z0-9]{30,}|npm_[A-Za-z0-9]{30,}" +
            @"|eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]+" + // JSON Web Token
            @"|[Bb]earer\s+[A-Za-z0-9\._\-]{16,})"), "[REDACTED_SECRET]"),
        // An AWS secret key is 40 characters with no prefix, so it is only recognisable by its label.
        ("AWS_SECRET_KEY", Rule(@"(?i:secret[\s_\-]*(?:access)?[\s_\-]*key)[""'\s]*(?:[:=]|is\b|は)?[""'\s]*[A-Za-z0-9/+=]{40}(?![A-Za-z0-9/+=])"), "[REDACTED_SECRET]"),
        ("EMAIL", Rule(@"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}" + End), "[REDACTED_EMAIL]"),
        ("US_SSN", Rule(Start + @"\d{3}-\d{2}-\d{4}" + End), "[REDACTED_SSN]"),
        ("JP_POSTAL", Rule(@"〒\s?\d{3}-?\d{4}"), "[REDACTED_JP_POSTAL]"),
        ("JP_MYNUMBER", Rule(Start + @"\d{4}[\s\-]?\d{4}[\s\-]?\d{4}" + End), "[REDACTED_MYNUMBER]"),
        ("CREDIT_CARD", Rule(Start + @"(?:\d[ -]*?){13,16}" + End), "[REDACTED_CARD]"),
        // Japanese numbers written without separators: 090/080/070 mobiles, landlines, and +81 forms.
        ("PHONE", Rule(@"(?<![\d.])(?:\+81[\s\-]?|0)(?:[5789]0[\s\-]?\d{4}[\s\-]?\d{4}|[1-9]\d{8})(?!\d)"), "[REDACTED_PHONE]"),
        ("PHONE", Rule(@"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]\d{4}" + End), "[REDACTED_PHONE]")
    ];

    // "2019-2023" has the shape of a phone number.
    private static readonly Regex YearRange = Rule(@"^(?:19|20)\d{2}[\s\-](?:19|20)\d{2}$");

    private static Regex Rule(string pattern) =>
        new(pattern, RegexOptions.Compiled | RegexOptions.CultureInvariant);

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
            // Match on a copy with full-width characters (０９０－…) folded to ASCII. Folding keeps
            // every character position, so each match can be cut from the original text.
            string folded = FoldFullWidth(sanitized);
            var matches = regex.Matches(folded).Where(m => name != "PHONE" || !YearRange.IsMatch(m.Value)).ToList();
            if (name == "CREDIT_CARD")
                matches = matches.Where(IsLikelyCardNumberMatch).ToList();
            else if (name == "JP_MYNUMBER")
                matches = matches.Where(IsValidJpMyNumberMatch).ToList();
            if (matches.Count == 0) continue;

            if (!detected.Contains(name)) detected.Add(name);
            var sb = new StringBuilder(sanitized);
            foreach (Match m in Enumerable.Reverse(matches))
                sb.Remove(m.Index, m.Length).Insert(m.Index, placeholder);
            sanitized = sb.ToString();
        }

        string lower = FoldFullWidth(text).ToLowerInvariant();
        if (HighSensitivityKeywords.Any(k => lower.Contains(k, StringComparison.Ordinal)))
        {
            detected.Add("CONFIDENTIAL_MARKER");
        }

        bool injectionFlagged = false;
        string extScan = FoldFullWidth((untrustedExternalText ?? string.Empty) + "\n" + text);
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
    /// Tightens <paramref name="report"/> using text that travels with the prompt but is not part of
    /// it: a custom system prompt (which a cloud model would receive) and earlier turns of the
    /// thread. If either holds PII, secrets or a confidentiality marker, the request stays local.
    /// </summary>
    public PrivacyReport IncludeSurroundingText(PrivacyReport report, IEnumerable<string?> surroundingText)
    {
        var extra = Assess(string.Join("\n", surroundingText.Where(t => !string.IsNullOrWhiteSpace(t))), strictLocalOnly: false);
        if (extra.Tier == SensitivityTier.Public && !extra.PromptInjectionFlagged)
            return report;

        var mergedTier = (SensitivityTier)Math.Max((int)report.Tier, (int)extra.Tier);
        bool mergedInjection = report.PromptInjectionFlagged || extra.PromptInjectionFlagged;
        var mergedPatterns = report.DetectedPatterns.Concat(extra.DetectedPatterns).Distinct().ToList();

        string summary;
        if (extra.Tier == SensitivityTier.SensitivePii)
        {
            var found = extra.DetectedPatterns.Where(p => p != "PROMPT_INJECTION_GUARD").ToList();
            summary = $"Sensitive content in the instructions or earlier messages ({string.Join(", ", found)}) — cloud blocked; forced local on-device execution.";
        }
        else if (extra.PromptInjectionFlagged && extra.Tier == SensitivityTier.Private)
        {
            summary = "Private content and prompt-injection pattern detected in instructions or earlier messages — cloud blocked; kept on-device.";
        }
        else if (extra.Tier == SensitivityTier.Private)
        {
            summary = "Private content in the instructions or earlier messages — cloud blocked; kept on-device.";
        }
        else
        {
            summary = "Prompt-injection pattern detected in instructions or earlier messages — cloud blocked; kept on-device.";
        }

        return report with
        {
            Tier = mergedTier,
            DetectedPatterns = mergedPatterns,
            CloudPermitted = false,
            PromptInjectionFlagged = mergedInjection,
            Summary = summary
        };
    }

    private static string FoldFullWidth(string text) =>
        string.Create(text.Length, text, static (span, source) =>
        {
            for (int i = 0; i < span.Length; i++)
            {
                char c = source[i];
                span[i] = c switch
                {
                    >= '\uFF01' and <= '\uFF5E' => (char)(c - 0xFEE0),
                    '\u3000' => ' ',
                    '\u2010' or '\u2011' or '\u2012' or '\u2013' or '\u2212' => '-',
                    _ => c
                };
            }
        });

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

    private static bool IsValidJpMyNumberMatch(Match m)
    {
        var digits = new string(m.Value.Where(char.IsDigit).ToArray());
        return digits.Length == 12 && IsValidJpMyNumber(digits);
    }

    private static bool IsLikelyCardNumberMatch(Match m)
    {
        var digits = new string(m.Value.Where(char.IsDigit).ToArray());
        return digits.Length is >= 13 and <= 16 && PassesLuhn(digits);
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
