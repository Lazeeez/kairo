using System.Diagnostics;
using System.Text;
using System.Text.RegularExpressions;

namespace Kairo.Core;

public enum QuickActionKind
{
    SaveCsvTable,
    CreateCalendarIcs,
    SaveMarkdownNote,
    OpenCodeInEditor
}

public sealed record ProposedQuickAction(
    QuickActionKind Kind,
    string Label,
    string PreviewDescription,
    string Payload,
    string SuggestedExtension);

/// <summary>
/// Detects safe, structured local actions from LLM output and executes them ONLY after
/// explicit human-in-the-loop approval (never silently).
/// </summary>
public static class QuickActionEngine
{
    private static readonly Regex CodeBlockRegex = new(@"```([a-zA-Z0-9#\+\-]*)\r?\n(.*?)```", RegexOptions.Compiled | RegexOptions.Singleline);
    private static readonly Regex DateRegex = new(@"\b(20\d{2}-\d{2}-\d{2})\b", RegexOptions.Compiled);
    private static readonly Regex TimeRegex = new(@"\b([01]?\d|2[0-3]):([0-5]\d)\b", RegexOptions.Compiled);

    public static IReadOnlyList<ProposedQuickAction> DetectActions(string answer, string? prompt = null)
    {
        var actions = new List<ProposedQuickAction>();
        if (string.IsNullOrWhiteSpace(answer)) return actions;

        // 1. Markdown Pipe Table -> CSV Export
        string? csv = TryExtractMarkdownTableAsCsv(answer);
        if (!string.IsNullOrEmpty(csv))
        {
            int rows = csv.Split('\n', StringSplitOptions.RemoveEmptyEntries).Length - 1;
            actions.Add(new ProposedQuickAction(
                QuickActionKind.SaveCsvTable,
                $"Export Table to CSV ({rows} rows)",
                "Saves the extracted table as a UTF-8 .csv file on your Desktop.",
                csv, ".csv"));
        }

        // 2. Calendar Invite (.ics)
        string combined = (prompt ?? "") + "\n" + answer;
        if (combined.Contains("StartTime:", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("schedule", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("/ics", StringComparison.OrdinalIgnoreCase) ||
            combined.Contains("calendar invite", StringComparison.OrdinalIgnoreCase))
        {
            string ics = BuildIcsContent(answer);
            actions.Add(new ProposedQuickAction(
                QuickActionKind.CreateCalendarIcs,
                "Create Calendar Invite (.ics)",
                "Creates a standard RFC 5545 .ics calendar file on your Desktop ready to import into Outlook/Calendar.",
                ics, ".ics"));
        }

        // 3. Fenced Code Block -> Open in Editor
        var codeMatch = CodeBlockRegex.Match(answer);
        if (codeMatch.Success)
        {
            string lang = codeMatch.Groups[1].Value.Trim().ToLowerInvariant();
            string ext = lang switch
            {
                "csharp" or "cs" or "c#" => ".cs",
                "python" or "py" => ".py",
                "powershell" or "ps1" => ".ps1",
                "json" => ".json",
                "javascript" or "js" => ".js",
                "typescript" or "ts" => ".ts",
                _ => ".txt"
            };
            actions.Add(new ProposedQuickAction(
                QuickActionKind.OpenCodeInEditor,
                $"Open Code Snippet ({ext})",
                "Writes the code block to a temp file and opens it in your default code editor.",
                codeMatch.Groups[2].Value.Trim(), ext));
        }

        // 4. Always offer Save as Markdown Note for substantial answers
        if (answer.Length >= 80)
        {
            string md = $"# Kairo Note ({DateTime.Now:yyyy-MM-dd HH:mm})\n\n" +
                        (string.IsNullOrWhiteSpace(prompt) ? "" : $"> **Prompt:** {prompt}\n\n") +
                        answer + "\n";
            actions.Add(new ProposedQuickAction(
                QuickActionKind.SaveMarkdownNote,
                "Save Note (.md)",
                "Saves this answer into Documents\\Kairo Notes.",
                md, ".md"));
        }

        return actions;
    }

    public static string ExecuteApprovedAction(ProposedQuickAction action, string? targetDirectory = null, bool launchShell = true)
    {
        string stamp = DateTime.Now.ToString("yyyyMMdd-HHmmss");
        string desktop = targetDirectory ?? Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);

        switch (action.Kind)
        {
            case QuickActionKind.SaveCsvTable:
            {
                Directory.CreateDirectory(desktop);
                string path = Path.Combine(desktop, $"kairo-table-{stamp}.csv");
                File.WriteAllText(path, action.Payload, new UTF8Encoding(true));
                return path;
            }
            case QuickActionKind.CreateCalendarIcs:
            {
                Directory.CreateDirectory(desktop);
                string path = Path.Combine(desktop, $"kairo-invite-{stamp}.ics");
                File.WriteAllText(path, action.Payload, Encoding.UTF8);
                if (launchShell)
                {
                    try { Process.Start(new ProcessStartInfo(path) { UseShellExecute = true }); } catch { }
                }
                return path;
            }
            case QuickActionKind.SaveMarkdownNote:
            {
                string notesDir = targetDirectory ?? Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "Kairo Notes");
                Directory.CreateDirectory(notesDir);
                string path = Path.Combine(notesDir, $"note-{stamp}.md");
                File.WriteAllText(path, action.Payload, Encoding.UTF8);
                return path;
            }
            case QuickActionKind.OpenCodeInEditor:
            {
                string dir = targetDirectory ?? Path.Combine(Path.GetTempPath(), "KairoSnippets");
                Directory.CreateDirectory(dir);
                string path = Path.Combine(dir, $"snippet-{stamp}{action.SuggestedExtension}");
                File.WriteAllText(path, action.Payload, Encoding.UTF8);
                if (launchShell)
                {
                    try { Process.Start(new ProcessStartInfo(path) { UseShellExecute = true }); }
                    catch
                    {
                        try { Process.Start(new ProcessStartInfo("notepad.exe", $"\"{path}\"") { UseShellExecute = true }); } catch { }
                    }
                }
                return path;
            }
            default:
                throw new NotSupportedException($"Unsupported quick action: {action.Kind}");
        }
    }

    public static string? TryExtractMarkdownTableAsCsv(string markdown)
    {
        var lines = markdown.Replace("\r\n", "\n").Split('\n');
        for (int i = 0; i < lines.Length - 1; i++)
        {
            string l1 = lines[i].Trim();
            string l2 = lines[i + 1].Trim();
            if (l1.StartsWith('|') && l1.EndsWith('|') && l2.StartsWith('|') && l2.Contains("---"))
            {
                var csv = new StringBuilder();
                csv.AppendLine(PipeRowToCsv(l1));
                int r = i + 2;
                int dataRows = 0;
                while (r < lines.Length && lines[r].Trim().StartsWith('|'))
                {
                    csv.AppendLine(PipeRowToCsv(lines[r].Trim()));
                    dataRows++;
                    r++;
                }
                if (dataRows > 0) return csv.ToString().TrimEnd();
            }
        }
        return null;
    }

    private static string PipeRowToCsv(string pipeRow)
    {
        var cells = pipeRow.Trim('|').Split('|').Select(c =>
        {
            string v = c.Trim().Replace("\"", "\"\"");
            return v.Contains(',') || v.Contains('"') ? $"\"{v}\"" : v;
        });
        return string.Join(',', cells);
    }

    private static string BuildIcsContent(string text)
    {
        string title = "Kairo Scheduled Meeting";
        foreach (var line in text.Split('\n'))
        {
            if (line.TrimStart().StartsWith("Title:", StringComparison.OrdinalIgnoreCase))
                title = line[(line.IndexOf(':') + 1)..].Trim();
        }

        DateTime dt = DateTime.Now.AddDays(1).Date.AddHours(10);
        var dm = DateRegex.Match(text);
        if (dm.Success && DateTime.TryParse(dm.Groups[1].Value, out var parsedDate))
            dt = parsedDate.Date.AddHours(10);

        var tm = TimeRegex.Match(text);
        if (tm.Success && int.TryParse(tm.Groups[1].Value, out int hh) && int.TryParse(tm.Groups[2].Value, out int mm))
            dt = dt.Date.AddHours(hh).AddMinutes(mm);

        DateTime utcStart = dt.ToUniversalTime();
        DateTime utcEnd = utcStart.AddMinutes(30);
        string desc = Regex.Replace(text.Replace("\r", ""), @"\n+", "\\n");
        if (desc.Length > 400) desc = desc[..400] + "...";

        return string.Join("\r\n",
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//Kairo//Local AI Command Bar//EN",
            "BEGIN:VEVENT",
            $"UID:{Guid.NewGuid():N}@kairo.local",
            $"DTSTAMP:{DateTime.UtcNow:yyyyMMddTHHmmssZ}",
            $"DTSTART:{utcStart:yyyyMMddTHHmmssZ}",
            $"DTEND:{utcEnd:yyyyMMddTHHmmssZ}",
            $"SUMMARY:{title}",
            $"DESCRIPTION:{desc}",
            "END:VEVENT",
            "END:VCALENDAR",
            "");
    }
}
