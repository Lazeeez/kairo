namespace Kairo.Core;

public static class KairoPaths
{
    /// <summary>
    /// Folder for settings, history, logs, trusted keys and the document index. Set
    /// <c>KAIRO_DATA_DIR</c> to use another folder, for example a throwaway one in tests.
    /// </summary>
    public static string DataDirectory =>
        Environment.GetEnvironmentVariable("KAIRO_DATA_DIR") is { Length: > 0 } custom
            ? Path.GetFullPath(custom)
            : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Kairo");
}
