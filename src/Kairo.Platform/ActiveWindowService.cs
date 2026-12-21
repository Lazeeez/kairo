using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Automation;
using Kairo.Core;

namespace Kairo.Platform;

public sealed class ActiveWindowService
{
    [DllImport("user32.dll")]
    private static extern IntPtr GetForegroundWindow();

    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    private static extern int GetWindowText(IntPtr hWnd, StringBuilder text, int count);

    [DllImport("user32.dll")]
    private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);

    [DllImport("user32.dll")]
    private static extern bool OpenClipboard(IntPtr hWndNewOwner);

    [DllImport("user32.dll")]
    private static extern bool CloseClipboard();

    [DllImport("user32.dll")]
    private static extern IntPtr GetClipboardData(uint uFormat);

    [DllImport("user32.dll")]
    private static extern bool IsClipboardFormatAvailable(uint format);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GlobalLock(IntPtr hMem);

    [DllImport("kernel32.dll")]
    private static extern bool GlobalUnlock(IntPtr hMem);

    [DllImport("user32.dll")]
    private static extern uint GetClipboardSequenceNumber();

    [DllImport("user32.dll")]
    private static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);

    [DllImport("user32.dll")]
    private static extern bool EmptyClipboard();

    [DllImport("user32.dll")]
    private static extern IntPtr SetClipboardData(uint uFormat, IntPtr hMem);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GlobalAlloc(uint uFlags, UIntPtr dwBytes);

    private const uint CfUnicodeText = 13;
    private const uint GmemMoveable = 0x0002;
    private const byte VkControl = 0x11;
    private const byte VkC = 0x43;
    private const uint KeyeventfKeyup = 0x0002;

    public ActiveAppContext CaptureForeground(bool includeClipboard = true, bool allowClipboardFallbackSelection = false)
    {
        string procName = "Desktop";
        string title = "Windows Desktop";

        try
        {
            IntPtr hwnd = GetForegroundWindow();
            if (hwnd != IntPtr.Zero)
            {
                var sb = new StringBuilder(512);
                if (GetWindowText(hwnd, sb, sb.Capacity) > 0)
                    title = sb.ToString();

                _ = GetWindowThreadProcessId(hwnd, out uint pid);
                if (pid > 0)
                {
                    try
                    {
                        using var p = Process.GetProcessById((int)pid);
                        procName = p.ProcessName;
                    }
                    catch
                    {
                        procName = $"PID:{pid}";
                    }
                }
            }
        }
        catch { }

        string? clip = includeClipboard ? TryGetClipboardText(1200) : null;
        string? selected = TryCaptureSelectedTextUia(1200, timeoutMs: 120);

        // Non-destructive Ctrl+C fallback for apps without UIA TextPattern (Electron, PDF, terminals)
        if (string.IsNullOrWhiteSpace(selected) && allowClipboardFallbackSelection &&
            !string.Equals(procName, "Kairo.App", StringComparison.OrdinalIgnoreCase))
        {
            selected = TryCaptureSelectionViaNonDestructiveCopy(clip, 1200);
        }

        return new ActiveAppContext(procName, title, Categorize(procName, title), clip, DateTimeOffset.UtcNow, selected);
    }

    private static string? TryCaptureSelectionViaNonDestructiveCopy(string? originalClipboard, int maxChars)
    {
        try
        {
            uint seqBefore = GetClipboardSequenceNumber();
            keybd_event(VkControl, 0, 0, UIntPtr.Zero);
            keybd_event(VkC, 0, 0, UIntPtr.Zero);
            keybd_event(VkC, 0, KeyeventfKeyup, UIntPtr.Zero);
            keybd_event(VkControl, 0, KeyeventfKeyup, UIntPtr.Zero);

            for (int i = 0; i < 8; i++)
            {
                Thread.Sleep(12);
                if (GetClipboardSequenceNumber() != seqBefore) break;
            }

            if (GetClipboardSequenceNumber() == seqBefore)
                return null;

            string? captured = TryGetClipboardText(maxChars);

            // Restore original clipboard cleanly
            if (originalClipboard != null)
                TrySetClipboardText(originalClipboard);

            return string.IsNullOrWhiteSpace(captured) ? null : captured;
        }
        catch
        {
            return null;
        }
    }

    private static void TrySetClipboardText(string text)
    {
        try
        {
            if (!OpenClipboard(IntPtr.Zero)) return;
            try
            {
                EmptyClipboard();
                byte[] bytes = Encoding.Unicode.GetBytes(text + "\0");
                IntPtr hGlobal = GlobalAlloc(GmemMoveable, (UIntPtr)bytes.Length);
                if (hGlobal == IntPtr.Zero) return;
                IntPtr ptr = GlobalLock(hGlobal);
                if (ptr != IntPtr.Zero)
                {
                    Marshal.Copy(bytes, 0, ptr, bytes.Length);
                    GlobalUnlock(hGlobal);
                    SetClipboardData(CfUnicodeText, hGlobal);
                }
            }
            finally { CloseClipboard(); }
        }
        catch { }
    }

    /// <summary>
    /// Reads currently highlighted text directly from the focused Windows control via
    /// UI Automation TextPattern.GetSelection(), bounded by a strict timeout so unresponsive apps never stall UI.
    /// </summary>
    public static string? TryCaptureSelectedTextUia(int maxChars = 1200, int timeoutMs = 120)
    {
        try
        {
            var task = Task.Run(() =>
            {
                try
                {
                    var focused = AutomationElement.FocusedElement;
                    if (focused == null) return null;
                    if (focused.TryGetCurrentPattern(TextPattern.Pattern, out object patternObj) &&
                        patternObj is TextPattern textPattern)
                    {
                        var ranges = textPattern.GetSelection();
                        if (ranges != null && ranges.Length > 0)
                        {
                            string s = ranges[0].GetText(maxChars)?.Trim() ?? string.Empty;
                            return string.IsNullOrEmpty(s) ? null : s;
                        }
                    }
                }
                catch { }
                return null;
            });

            return task.Wait(timeoutMs) ? task.Result : null;
        }
        catch
        {
            return null;
        }
    }

    public static string Categorize(string proc, string title)
    {
        var p = proc.ToLowerInvariant();
        var t = title.ToLowerInvariant();
        if (p is "code" or "devenv" or "rider64" or "windowsterminal" or "powershell" or "pwsh" or "cmd")
            return "IDE / Terminal";
        if (p is "outlook" or "olk" or "teams" or "ms-teams" or "slack" or "discord")
            return "Messaging / Email";
        if (p is "winword" or "excel" or "powerpnt" or "acrobat" or "onenote" or "notion")
            return "Documents / Notes";
        if (p is "msedge" or "chrome" or "firefox" or "brave")
        {
            if (t.Contains("github") || t.Contains("stack overflow")) return "IDE / Terminal";
            if (t.Contains("mail") || t.Contains("gmail") || t.Contains("outlook")) return "Messaging / Email";
            return "Browser";
        }
        return "Desktop";
    }

    private static string? TryGetClipboardText(int maxChars)
    {
        try
        {
            if (!IsClipboardFormatAvailable(CfUnicodeText) || !OpenClipboard(IntPtr.Zero))
                return null;
            try
            {
                IntPtr h = GetClipboardData(CfUnicodeText);
                if (h == IntPtr.Zero) return null;
                IntPtr ptr = GlobalLock(h);
                if (ptr == IntPtr.Zero) return null;
                try
                {
                    var s = Marshal.PtrToStringUni(ptr)?.Trim();
                    if (string.IsNullOrEmpty(s)) return null;
                    return s.Length <= maxChars ? s : s[..maxChars] + "...";
                }
                finally { GlobalUnlock(h); }
            }
            finally { CloseClipboard(); }
        }
        catch { return null; }
    }
}
