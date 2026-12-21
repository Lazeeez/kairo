using System.Diagnostics;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Media;

namespace Kairo.App;

/// <summary>
/// Rich native WPF Markdown-to-FlowDocument renderer supporting headings, bold, inline code,
/// bullet/numbered lists, clickable hyperlinks, Markdown pipe tables, and token-level
/// syntax-colored code blocks (C#, Python, JSON, PowerShell) with 1-click Copy buttons.
/// </summary>
public static class MarkdownRenderer
{
    private static readonly SolidColorBrush TextBrush = new(System.Windows.Media.Color.FromRgb(241, 245, 249));
    private static readonly SolidColorBrush HeadingBrush = new(System.Windows.Media.Color.FromRgb(165, 180, 252));
    private static readonly SolidColorBrush InlineCodeBg = new(System.Windows.Media.Color.FromRgb(26, 33, 48));
    private static readonly SolidColorBrush InlineCodeFg = new(System.Windows.Media.Color.FromRgb(94, 234, 212));
    private static readonly SolidColorBrush LinkBrush = new(System.Windows.Media.Color.FromRgb(96, 165, 250));
    private static readonly SolidColorBrush CodeCardBg = new(System.Windows.Media.Color.FromRgb(9, 11, 17));
    private static readonly SolidColorBrush CodeCardBorder = new(System.Windows.Media.Color.FromRgb(35, 44, 63));
    private static readonly SolidColorBrush CodeTextFg = new(System.Windows.Media.Color.FromRgb(226, 232, 240));
    private static readonly SolidColorBrush KwBrush = new(System.Windows.Media.Color.FromRgb(192, 132, 252));
    private static readonly SolidColorBrush StrBrush = new(System.Windows.Media.Color.FromRgb(134, 239, 172));
    private static readonly SolidColorBrush NumBrush = new(System.Windows.Media.Color.FromRgb(251, 191, 36));
    private static readonly SolidColorBrush CommentBrush = new(System.Windows.Media.Color.FromRgb(107, 114, 128));
    private static readonly SolidColorBrush TableHeaderBg = new(System.Windows.Media.Color.FromRgb(26, 34, 48));
    private static readonly SolidColorBrush TableRowAltBg = new(System.Windows.Media.Color.FromRgb(17, 22, 31));
    private static readonly SolidColorBrush MutedFg = new(System.Windows.Media.Color.FromRgb(156, 163, 175));

    private static readonly Regex InlineRegex = new(
        @"(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\(https?://[^\s)]+\)|https?://[^\s<>)\]]+)",
        RegexOptions.Compiled);

    private static readonly Regex CodeTokenRegex = new(
        @"(//[^\n]*|#[^\n]*|""(?:\\.|[^""\\])*""|'(?:\\.|[^'\\])*'|\b(?:public|private|protected|internal|static|readonly|sealed|class|record|struct|interface|async|await|return|if|else|for|foreach|while|using|var|new|null|true|false|try|catch|finally|void|string|int|double|bool|float|def|import|from|in|not|and|or|None|True|False|lambda|with|as|pass|yield|param|function)\b|\b\d+(?:\.\d+)?\b)",
        RegexOptions.Compiled);

    public static FlowDocument Render(string markdown)
    {
        var doc = new FlowDocument
        {
            PagePadding = new Thickness(2),
            FontFamily = new System.Windows.Media.FontFamily("Segoe UI Variable Text, Segoe UI"),
            FontSize = 13.8,
            Foreground = TextBrush,
            Background = System.Windows.Media.Brushes.Transparent
        };

        if (string.IsNullOrEmpty(markdown)) return doc;

        string[] lines = markdown.Replace("\r\n", "\n").Split('\n');
        bool inCode = false;
        string codeLang = "";
        var codeLines = new List<string>();

        for (int i = 0; i < lines.Length; i++)
        {
            string rawLine = lines[i];
            string trimmed = rawLine.TrimStart();

            if (trimmed.StartsWith("```"))
            {
                if (!inCode)
                {
                    inCode = true;
                    codeLang = trimmed[3..].Trim();
                    codeLines.Clear();
                }
                else
                {
                    doc.Blocks.Add(BuildCodeBlock(codeLang, string.Join(Environment.NewLine, codeLines)));
                    inCode = false;
                    codeLang = "";
                    codeLines.Clear();
                }
                continue;
            }

            if (inCode)
            {
                codeLines.Add(rawLine);
                continue;
            }

            // Markdown pipe table detection
            if (trimmed.StartsWith('|') && trimmed.EndsWith('|') &&
                i + 1 < lines.Length && lines[i + 1].Trim().StartsWith('|') && lines[i + 1].Contains("---"))
            {
                var tableLines = new List<string> { trimmed };
                i += 2; // Skip separator line
                while (i < lines.Length && lines[i].Trim().StartsWith('|'))
                {
                    tableLines.Add(lines[i].Trim());
                    i++;
                }
                i--; // Compensate for loop increment
                doc.Blocks.Add(BuildTable(tableLines));
                continue;
            }

            if (string.IsNullOrWhiteSpace(rawLine))
                continue;

            var p = new Paragraph { Margin = new Thickness(0, 0, 0, 6), LineHeight = 20 };

            if (trimmed.StartsWith("### "))
            {
                p.FontSize = 14.5; p.FontWeight = FontWeights.SemiBold; p.Foreground = HeadingBrush;
                AppendInlineFormatted(p.Inlines, trimmed[4..]);
            }
            else if (trimmed.StartsWith("## ") || trimmed.StartsWith("# "))
            {
                int skip = trimmed.StartsWith("## ") ? 3 : 2;
                p.FontSize = 15.5; p.FontWeight = FontWeights.Bold; p.Foreground = HeadingBrush;
                AppendInlineFormatted(p.Inlines, trimmed[skip..]);
            }
            else if (trimmed.StartsWith("- ") || trimmed.StartsWith("* "))
            {
                p.Margin = new Thickness(12, 0, 0, 4);
                p.Inlines.Add(new Run("• ") { Foreground = InlineCodeFg, FontWeight = FontWeights.Bold });
                AppendInlineFormatted(p.Inlines, trimmed[2..]);
            }
            else
            {
                AppendInlineFormatted(p.Inlines, rawLine);
            }

            doc.Blocks.Add(p);
        }

        if (inCode && codeLines.Count > 0)
            doc.Blocks.Add(BuildCodeBlock(codeLang, string.Join(Environment.NewLine, codeLines)));

        return doc;
    }

    private static Table BuildTable(List<string> pipeRows)
    {
        var table = new Table
        {
            CellSpacing = 0,
            BorderBrush = CodeCardBorder,
            BorderThickness = new Thickness(1),
            Margin = new Thickness(0, 4, 0, 8),
            FontSize = 12.2
        };

        var group = new TableRowGroup();
        for (int r = 0; r < pipeRows.Count; r++)
        {
            string[] cells = pipeRows[r].Trim('|').Split('|').Select(c => c.Trim()).ToArray();
            var row = new TableRow
            {
                Background = r == 0 ? TableHeaderBg : (r % 2 == 0 ? TableRowAltBg : System.Windows.Media.Brushes.Transparent)
            };
            foreach (string cellText in cells)
            {
                var p = new Paragraph { Margin = new Thickness(0) };
                if (r == 0) p.FontWeight = FontWeights.SemiBold;
                AppendInlineFormatted(p.Inlines, cellText);
                row.Cells.Add(new TableCell(p)
                {
                    Padding = new Thickness(8, 5, 8, 5),
                    BorderBrush = CodeCardBorder,
                    BorderThickness = new Thickness(0, 0, 1, 1)
                });
            }
            group.Rows.Add(row);
        }
        table.RowGroups.Add(group);
        return table;
    }

    private static void AppendInlineFormatted(InlineCollection inlines, string text)
    {
        int pos = 0;
        foreach (Match m in InlineRegex.Matches(text))
        {
            if (m.Index > pos) inlines.Add(new Run(text[pos..m.Index]));
            string tok = m.Value;

            if (tok.StartsWith("**") && tok.EndsWith("**") && tok.Length > 4)
            {
                inlines.Add(new Run(tok[2..^2]) { FontWeight = FontWeights.SemiBold, Foreground = System.Windows.Media.Brushes.White });
            }
            else if (tok.StartsWith("`") && tok.EndsWith("`") && tok.Length > 2)
            {
                inlines.Add(new Run($" {tok[1..^1]} ")
                {
                    FontFamily = new System.Windows.Media.FontFamily("Consolas"),
                    FontSize = 12.2,
                    Background = InlineCodeBg,
                    Foreground = InlineCodeFg
                });
            }
            else if (tok.StartsWith('['))
            {
                int mid = tok.IndexOf("](", StringComparison.Ordinal);
                if (mid > 1)
                {
                    string label = tok[1..mid];
                    string url = tok[(mid + 2)..^1];
                    inlines.Add(MakeHyperlink(label, url));
                }
            }
            else if (tok.StartsWith("http://", StringComparison.OrdinalIgnoreCase) ||
                     tok.StartsWith("https://", StringComparison.OrdinalIgnoreCase))
            {
                inlines.Add(MakeHyperlink(tok, tok));
            }
            else
            {
                inlines.Add(new Run(tok));
            }
            pos = m.Index + m.Length;
        }
        if (pos < text.Length) inlines.Add(new Run(text[pos..]));
    }

    private static Hyperlink MakeHyperlink(string label, string url)
    {
        var link = new Hyperlink(new Run(label)) { Foreground = LinkBrush };
        link.Click += (_, _) =>
        {
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
            catch { }
        };
        return link;
    }

    private static BlockUIContainer BuildCodeBlock(string lang, string code)
    {
        var header = new DockPanel { Margin = new Thickness(0, 0, 0, 6) };
        header.Children.Add(new TextBlock
        {
            Text = string.IsNullOrWhiteSpace(lang) ? "code" : lang.ToLowerInvariant(),
            Foreground = MutedFg,
            FontSize = 11,
            FontFamily = new System.Windows.Media.FontFamily("Consolas"),
            VerticalAlignment = VerticalAlignment.Center
        });

        var copyBtn = new System.Windows.Controls.Button
        {
            Content = "Copy Code",
            FontSize = 10.5,
            Padding = new Thickness(8, 2, 8, 2),
            Background = InlineCodeBg,
            Foreground = InlineCodeFg,
            BorderBrush = CodeCardBorder,
            BorderThickness = new Thickness(1),
            Cursor = System.Windows.Input.Cursors.Hand
        };
        copyBtn.Click += (_, _) =>
        {
            try
            {
                System.Windows.Clipboard.SetText(code);
                copyBtn.Content = "Copied ✓";
            }
            catch { }
        };
        DockPanel.SetDock(copyBtn, Dock.Right);
        header.Children.Add(copyBtn);

        var tb = new TextBlock
        {
            FontFamily = new System.Windows.Media.FontFamily("Consolas"),
            FontSize = 12.2,
            Foreground = CodeTextFg,
            TextWrapping = TextWrapping.NoWrap
        };
        AppendSyntaxColoredCode(tb.Inlines, code);

        var scroll = new ScrollViewer
        {
            HorizontalScrollBarVisibility = ScrollBarVisibility.Auto,
            VerticalScrollBarVisibility = ScrollBarVisibility.Disabled,
            Content = tb
        };

        var stack = new StackPanel();
        stack.Children.Add(header);
        stack.Children.Add(scroll);

        var card = new Border
        {
            Background = CodeCardBg,
            BorderBrush = CodeCardBorder,
            BorderThickness = new Thickness(1),
            CornerRadius = new CornerRadius(8),
            Padding = new Thickness(10, 7, 10, 8),
            Margin = new Thickness(0, 4, 0, 8),
            Child = stack
        };

        return new BlockUIContainer(card);
    }

    private static void AppendSyntaxColoredCode(InlineCollection inlines, string code)
    {
        int pos = 0;
        foreach (Match m in CodeTokenRegex.Matches(code))
        {
            if (m.Index > pos) inlines.Add(new Run(code[pos..m.Index]) { Foreground = CodeTextFg });
            string tok = m.Value;
            SolidColorBrush brush =
                tok.StartsWith("//") || tok.StartsWith('#') ? CommentBrush :
                tok.StartsWith('"') || tok.StartsWith('\'') ? StrBrush :
                char.IsDigit(tok[0]) ? NumBrush : KwBrush;
            inlines.Add(new Run(tok) { Foreground = brush });
            pos = m.Index + m.Length;
        }
        if (pos < code.Length) inlines.Add(new Run(code[pos..]) { Foreground = CodeTextFg });
    }
}
