using System.Runtime.InteropServices;

namespace Kairo.Platform;

public sealed record HotkeyRegistrationResult(bool Success, string Preset, bool ConflictDetected, string Message);

/// <summary>
/// Registers a remappable global Windows hotkey with Win32 conflict detection (error 1409)
/// and supports pasting answers back into the previously active foreground window.
/// </summary>
public sealed class GlobalHotkeyService : IDisposable
{
    public const int WmHotkey = 0x0312;
    public const int PrimaryHotkeyId = 0x4B41;
    public const int QuickTransformHotkeyId = 0x4B42;
    private const uint ModAlt = 0x0001;
    private const uint ModControl = 0x0002;
    private const uint ModShift = 0x0004;
    private const uint VkSpace = 0x20;
    private const uint VkJ = 0x4A;
    private const uint VkK = 0x4B;
    private const int ErrorHotkeyAlreadyRegistered = 1409;

    [DllImport("user32.dll", SetLastError = true)] private static extern bool RegisterHotKey(IntPtr hWnd, int id, uint fsModifiers, uint vk);
    [DllImport("user32.dll", SetLastError = true)] private static extern bool UnregisterHotKey(IntPtr hWnd, int id);
    [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] private static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] private static extern void keybd_event(byte bVk, byte bScan, uint dwFlags, UIntPtr dwExtraInfo);

    private const byte VkControl = 0x11;
    private const byte VkV = 0x56;
    private const uint KeyeventfKeyup = 0x0002;

    private IntPtr _hwnd;
    private int _id;
    private bool _registered;
    private bool _quickRegistered;

    public string CurrentPreset { get; private set; } = "Ctrl+Shift+Space";

    public IntPtr CaptureCurrentForegroundHandle() => GetForegroundWindow();

    public HotkeyRegistrationResult TryRegisterPreset(IntPtr hwnd, string preset = "Ctrl+Shift+Space", int id = 0x4B41)
    {
        UnregisterPrimary();
        _hwnd = hwnd;
        _id = id;

        var (mods, vk) = ParsePreset(preset);
        bool ok = RegisterHotKey(hwnd, id, mods, vk);
        if (ok)
        {
            _registered = true;
            CurrentPreset = preset;
            return new HotkeyRegistrationResult(true, preset, false, $"Global hotkey active: {preset}");
        }

        int err = Marshal.GetLastWin32Error();
        bool conflict = err == ErrorHotkeyAlreadyRegistered;
        string msg = conflict
            ? $"Hotkey conflict: '{preset}' is already claimed by another app — pick another preset in Inspector."
            : $"Could not register hotkey '{preset}' (Win32 error {err}).";
        return new HotkeyRegistrationResult(false, preset, conflict, msg);
    }

    public bool TryRegister(IntPtr hwnd, int id = PrimaryHotkeyId) =>
        TryRegisterPreset(hwnd, CurrentPreset, id).Success;

    /// <summary>
    /// Registers Ctrl+Shift+J for instant in-place EN &lt;-&gt; JA local translation of selected text.
    /// </summary>
    public bool TryRegisterQuickTransform(IntPtr hwnd)
    {
        if (_quickRegistered && _hwnd != IntPtr.Zero)
        {
            UnregisterHotKey(_hwnd, QuickTransformHotkeyId);
            _quickRegistered = false;
        }
        _hwnd = hwnd;
        _quickRegistered = RegisterHotKey(hwnd, QuickTransformHotkeyId, ModControl | ModShift, VkJ);
        return _quickRegistered;
    }

    public static (uint Modifiers, uint VirtualKey) ParsePreset(string preset) => preset switch
    {
        "Alt+Space" => (ModAlt, VkSpace),
        "Ctrl+Alt+K" => (ModControl | ModAlt, VkK),
        "Ctrl+Shift+K" => (ModControl | ModShift, VkK),
        _ => (ModControl | ModShift, VkSpace)
    };

    public void PasteIntoWindow(IntPtr targetHwnd)
    {
        if (targetHwnd == IntPtr.Zero) return;
        SetForegroundWindow(targetHwnd);
        Thread.Sleep(90);
        keybd_event(VkControl, 0, 0, UIntPtr.Zero);
        keybd_event(VkV, 0, 0, UIntPtr.Zero);
        keybd_event(VkV, 0, KeyeventfKeyup, UIntPtr.Zero);
        keybd_event(VkControl, 0, KeyeventfKeyup, UIntPtr.Zero);
    }

    private void UnregisterPrimary()
    {
        if (_registered && _hwnd != IntPtr.Zero)
        {
            UnregisterHotKey(_hwnd, _id);
            _registered = false;
        }
    }

    private void UnregisterAll()
    {
        UnregisterPrimary();
        if (_quickRegistered && _hwnd != IntPtr.Zero)
        {
            UnregisterHotKey(_hwnd, QuickTransformHotkeyId);
            _quickRegistered = false;
        }
    }

    public void Dispose() => UnregisterAll();
}
