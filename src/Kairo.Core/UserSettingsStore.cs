using System.Security.Cryptography;
using System.Text;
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
/// API keys are strictly excluded from disk persistence by design. History is encrypted with Windows
/// DPAPI, so only the same Windows account on this PC can read it.
/// </summary>
public sealed class UserSettingsStore
{
    private static readonly JsonSerializerOptions JsonOpts = new() { WriteIndented = true };
    private readonly string _settingsPath;
    private readonly string _historyPath;
    private readonly string _plainHistoryPath; // written by earlier versions

    public UserSettingsStore(string? rootDirectory = null)
    {
        string dir = rootDirectory ?? KairoPaths.DataDirectory;
        Directory.CreateDirectory(dir);
        _settingsPath = Path.Combine(dir, "settings.json");
        _historyPath = Path.Combine(dir, "history.dat");
        _plainHistoryPath = Path.Combine(dir, "history.json");
        EncryptOldHistory();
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
            if (File.Exists(_historyPath)) return ReadHistory().Take(maxItems).ToList();
        }
        catch { }
        return [];
    }

    public void AppendHistory(HistoryEntry entry, int maxItems = 40)
    {
        try
        {
            List<HistoryEntry> list = [];
            if (File.Exists(_historyPath))
            {
                // A file that cannot be read (copied from another account, damaged) is kept, not overwritten.
                try { list = ReadHistory(); }
                catch (Exception ex) when (ex is CryptographicException or JsonException)
                {
                    File.Move(_historyPath, $"{_historyPath}.unreadable-{DateTime.UtcNow:yyyyMMddHHmmss}", overwrite: true);
                }
            }
            list.Insert(0, entry);
            if (list.Count > maxItems) list = list.Take(maxItems).ToList();
            WriteHistory(list);
        }
        catch { }
    }

    private List<HistoryEntry> ReadHistory() =>
        JsonSerializer.Deserialize<List<HistoryEntry>>(Encoding.UTF8.GetString(Unprotect(File.ReadAllBytes(_historyPath)))) ?? [];

    private void WriteHistory(List<HistoryEntry> list)
    {
        string tmp = _historyPath + ".tmp";
        File.WriteAllBytes(tmp, Protect(JsonSerializer.SerializeToUtf8Bytes(list)));
        File.Move(tmp, _historyPath, overwrite: true);
    }

    // Moves history saved by earlier versions into the encrypted file. The readable copy is deleted only
    // once the encrypted one has been read back.
    private void EncryptOldHistory()
    {
        try
        {
            if (!File.Exists(_plainHistoryPath)) return;
            var old = JsonSerializer.Deserialize<List<HistoryEntry>>(File.ReadAllText(_plainHistoryPath)) ?? [];
            var merged = (File.Exists(_historyPath) ? ReadHistory() : []).Concat(old).DistinctBy(h => (h.Id, h.TimestampUtc))
                .OrderByDescending(h => h.TimestampUtc).ToList();
            WriteHistory(merged);
            if (ReadHistory().Count == merged.Count) File.Delete(_plainHistoryPath);
        }
        catch { }
    }

    private static byte[] Protect(byte[] data) => OperatingSystem.IsWindows()
        ? ProtectedData.Protect(data, Entropy, DataProtectionScope.CurrentUser)
        : throw new PlatformNotSupportedException("History needs Windows DPAPI.");

    private static byte[] Unprotect(byte[] data) => OperatingSystem.IsWindows()
        ? ProtectedData.Unprotect(data, Entropy, DataProtectionScope.CurrentUser)
        : throw new PlatformNotSupportedException("History needs Windows DPAPI.");

    private static readonly byte[] Entropy = "Kairo.History.v1"u8.ToArray();
}
