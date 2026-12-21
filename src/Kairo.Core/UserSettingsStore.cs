using System.Text.Json;

namespace Kairo.Core;

public sealed record UserSettings(
    string ModelTier = "Auto",
    string PreferredProvider = "Auto",
    bool StrictLocalOnly = true,
    string CloudEndpointUrl = "",
    string CloudModelName = "gpt-4o-mini",
    bool AutoVoiceEndpointing = true,
    bool StartWithWindows = false,
    string HotkeyPreset = "Ctrl+Shift+Space",
    bool EnableClipboardFallbackSelection = true);

public sealed record HistoryEntry(
    string Id,
    DateTimeOffset TimestampUtc,
    string Prompt,
    string Answer,
    string ModelId,
    string Provider,
    double TokensPerSecond);

/// <summary>
/// Persists non-secret consumer preferences and prompt history under %LOCALAPPDATA%\Kairo.
/// API keys are strictly excluded from disk persistence by design.
/// </summary>
public sealed class UserSettingsStore
{
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };
    private readonly string _settingsPath;
    private readonly string _historyPath;

    public UserSettingsStore(string? rootDirectory = null)
    {
        string dir = rootDirectory ?? Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Kairo");
        Directory.CreateDirectory(dir);
        _settingsPath = Path.Combine(dir, "settings.json");
        _historyPath = Path.Combine(dir, "history.json");
    }

    public UserSettings LoadSettings()
    {
        try
        {
            if (File.Exists(_settingsPath))
                return JsonSerializer.Deserialize<UserSettings>(File.ReadAllText(_settingsPath)) ?? new UserSettings();
        }
        catch { }
        return new UserSettings();
    }

    public void SaveSettings(UserSettings settings)
    {
        try
        {
            File.WriteAllText(_settingsPath, JsonSerializer.Serialize(settings, JsonOpts));
        }
        catch { }
    }

    public List<HistoryEntry> LoadHistory(int maxItems = 40)
    {
        try
        {
            if (File.Exists(_historyPath))
            {
                var items = JsonSerializer.Deserialize<List<HistoryEntry>>(File.ReadAllText(_historyPath)) ?? [];
                return items.Take(maxItems).ToList();
            }
        }
        catch { }
        return [];
    }

    public void AppendHistory(HistoryEntry entry, int maxItems = 40)
    {
        try
        {
            var list = LoadHistory(maxItems);
            list.Insert(0, entry);
            if (list.Count > maxItems) list = list.Take(maxItems).ToList();
            File.WriteAllText(_historyPath, JsonSerializer.Serialize(list, JsonOpts));
        }
        catch { }
    }
}
