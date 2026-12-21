using System.Text.Json;

namespace Kairo.Core;

public sealed record SlashCommand(
    string Trigger,        // e.g. "/jp"
    string Title,          // e.g. "Translate to Business Japanese (Keigo)"
    string Description,
    string SystemPrompt,
    string PreferredTier = "Auto", // Auto | Fast | Smart
    string? ActionHint = null);

/// <summary>
/// Manages user-extensible `/` slash commands persisted in %LOCALAPPDATA%\Kairo\commands.json
/// with instant fuzzy autocomplete matching.
/// </summary>
public sealed class SlashCommandRegistry
{
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };
    private readonly string _commandsPath;
    private List<SlashCommand> _commands;

    public IReadOnlyList<SlashCommand> AllCommands => _commands;

    public SlashCommandRegistry(string? rootDir = null)
    {
        string dir = rootDir ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Kairo");
        Directory.CreateDirectory(dir);
        _commandsPath = Path.Combine(dir, "commands.json");
        _commands = LoadOrSeedDefaults();
    }

    public IReadOnlyList<SlashCommand> Search(string prefix)
    {
        if (string.IsNullOrWhiteSpace(prefix) || prefix == "/")
            return _commands;

        string q = prefix.Trim().ToLowerInvariant();
        if (!q.StartsWith('/')) q = "/" + q;
        string bare = q[1..];

        return _commands
            .Where(c => c.Trigger.Contains(q, StringComparison.OrdinalIgnoreCase) ||
                        c.Title.Contains(bare, StringComparison.OrdinalIgnoreCase) ||
                        c.Description.Contains(bare, StringComparison.OrdinalIgnoreCase))
            .OrderByDescending(c => c.Trigger.StartsWith(q, StringComparison.OrdinalIgnoreCase))
            .ToList();
    }

    public (SlashCommand? Command, string RemainingPrompt) Parse(string rawInput)
    {
        if (string.IsNullOrWhiteSpace(rawInput)) return (null, string.Empty);
        string trimmed = rawInput.Trim();
        if (!trimmed.StartsWith('/')) return (null, trimmed);

        int sp = trimmed.IndexOf(' ');
        string trigger = sp > 0 ? trimmed[..sp] : trimmed;
        string rest = sp > 0 ? trimmed[(sp + 1)..].Trim() : string.Empty;

        var match = _commands.FirstOrDefault(c => c.Trigger.Equals(trigger, StringComparison.OrdinalIgnoreCase));
        return match != null ? (match, rest) : (null, trimmed);
    }

    public void AddOrUpdate(SlashCommand command)
    {
        string trigger = command.Trigger.Trim();
        if (!trigger.StartsWith('/')) trigger = "/" + trigger;
        var normalized = command with { Trigger = trigger.ToLowerInvariant() };
        _commands.RemoveAll(c => c.Trigger.Equals(normalized.Trigger, StringComparison.OrdinalIgnoreCase));
        _commands.Add(normalized);
        Save();
    }

    public bool Remove(string trigger)
    {
        int removed = _commands.RemoveAll(c => c.Trigger.Equals(trigger, StringComparison.OrdinalIgnoreCase));
        if (removed > 0) Save();
        return removed > 0;
    }

    public void ResetDefaults()
    {
        try { if (File.Exists(_commandsPath)) File.Delete(_commandsPath); } catch { }
        _commands = LoadOrSeedDefaults();
    }

    private void Save()
    {
        try { File.WriteAllText(_commandsPath, JsonSerializer.Serialize(_commands, JsonOpts)); }
        catch { }
    }

    private List<SlashCommand> LoadOrSeedDefaults()
    {
        try
        {
            if (File.Exists(_commandsPath))
            {
                var loaded = JsonSerializer.Deserialize<List<SlashCommand>>(File.ReadAllText(_commandsPath));
                if (loaded is { Count: > 0 }) return loaded;
            }
        }
        catch { }

        var defaults = new List<SlashCommand>
        {
            new("/jp", "Translate → Business Japanese", "Natural polite Japanese (keigo) using Phi-4-mini",
                "Translate the user's text into natural, polite business Japanese (keigo). Output ONLY the Japanese translation with no romaji or English commentary.", "Smart"),
            new("/en", "Translate → Natural English", "Clear, concise English translation",
                "Translate the user's text into clear, natural, idiomatic English. Output ONLY the English translation.", "Fast"),
            new("/fix", "Debug & Fix Code", "Identify root cause and output clean fixed code",
                "You are a principal software engineer. Identify the bug or root cause concisely and output the corrected code inside a fenced markdown code block.", "Smart"),
            new("/pr", "Code Review / PR Notes", "Architectural review: bugs, edge cases, perf",
                "Review the provided code or diff like a staff engineer. Output concise markdown bullets covering: 1) Bugs/Risks, 2) Performance/Memory, 3) Suggested Fix.", "Smart"),
            new("/email", "Polish Professional Email", "Crisp executive email rewrite",
                "Rewrite the draft into a polished, concise, polite business email ready to send. Preserve all key dates and facts.", "Fast"),
            new("/tldr", "3-Bullet Executive Summary", "High-signal TL;DR summary",
                "Summarize the provided context into exactly 3 crisp, high-signal markdown bullets.", "Fast"),
            new("/tasks", "Extract Action Checklist", "Markdown todos with owners & deadlines",
                "Extract every actionable task as a clean markdown checklist (`- [ ] Task — Owner (Deadline)`).", "Fast"),
            new("/csv", "Extract Structured Table (CSV)", "Outputs markdown table ready for 1-click CSV export",
                "Extract the structured data from the input into a clean markdown pipe table (| Col1 | Col2 |) with accurate headers and rows so it can be exported directly to CSV.", "Fast", "csv"),
            new("/ics", "Draft Calendar Invite", "Extracts meeting title, date, time for .ics export",
                "Extract the meeting details cleanly as:\nTitle: ...\nDate: YYYY-MM-DD\nStartTime: HH:MM\nDurationMinutes: 30\nDescription: ...\nThen add a 1-sentence confirmation.", "Fast", "ics"),
            new("/meeting", "Open Local Meeting Copilot", "Opens private WASAPI Loopback + Mic live transcriber",
                "Open Meeting Copilot window.", "Fast", "open_meeting")
        };

        try { File.WriteAllText(_commandsPath, JsonSerializer.Serialize(defaults, JsonOpts)); } catch { }
        return defaults;
    }
}
