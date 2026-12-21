using System.Runtime.InteropServices;
using System.Windows;
using System.Windows.Interop;

namespace Kairo.App;

/// <summary>
/// Applies native Windows 11 DWM visual styling (Immersive Dark Mode title bar,
/// rounded corners, and obsidian caption/border tint) to WPF windows.
/// </summary>
public static class WindowThemeHelper
{
    private const int DwmwaUseImmersiveDarkMode = 20;
    private const int DwmwaWindowCornerPreference = 33;
    private const int DwmwaBorderColor = 34;
    private const int DwmwaCaptionColor = 35;
    private const int DwmwcpRound = 2;

    [DllImport("dwmapi.dll", PreserveSig = true)]
    private static extern int DwmSetWindowAttribute(IntPtr hwnd, int attr, ref int attrValue, int attrSize);

    public static void ApplyDarkWindowChrome(Window window)
    {
        window.SourceInitialized += (_, _) =>
        {
            try
            {
                IntPtr hwnd = new WindowInteropHelper(window).Handle;
                if (hwnd == IntPtr.Zero) return;

                int dark = 1;
                DwmSetWindowAttribute(hwnd, DwmwaUseImmersiveDarkMode, ref dark, sizeof(int));

                int round = DwmwcpRound;
                DwmSetWindowAttribute(hwnd, DwmwaWindowCornerPreference, ref round, sizeof(int));

                // COLORREF is 0x00BBGGRR: #0B0E14 -> 0x00140E0B
                int captionColor = 0x00140E0B;
                DwmSetWindowAttribute(hwnd, DwmwaCaptionColor, ref captionColor, sizeof(int));

                // Subtle slate border #252E3F -> 0x003F2E25
                int borderColor = 0x003F2E25;
                DwmSetWindowAttribute(hwnd, DwmwaBorderColor, ref borderColor, sizeof(int));
            }
            catch { }
        };
    }
}
