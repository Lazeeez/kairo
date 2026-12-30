using System.Drawing;
using System.Drawing.Drawing2D;
using System.Runtime.InteropServices;
using System.Windows;
using Forms = System.Windows.Forms;

namespace Kairo.App;

public partial class App : System.Windows.Application
{
    private const string SingleInstanceMutexName = "Local\\Kairo.App.SingleInstance.v4";
    private const string WakeEventName = "Local\\Kairo.App.WakeEvent.v4";

    [DllImport("user32.dll", SetLastError = true)]
    private static extern bool DestroyIcon(IntPtr hIcon);

    private Mutex? _instanceMutex;
    private EventWaitHandle? _wakeEvent;
    private CancellationTokenSource? _wakeCts;
    private Task? _wakeTask;
    private MainWindow? _mainWindow;
    private Forms.NotifyIcon? _trayIcon;
    private Icon? _customTrayIcon;

    protected override void OnStartup(StartupEventArgs e)
    {
        // Single-instance consumer guard: launching a second time wakes the existing Kairo bar cleanly
        _instanceMutex = new Mutex(initiallyOwned: true, SingleInstanceMutexName, out bool isFirstInstance);
        if (!isFirstInstance)
        {
            try
            {
                using var ev = EventWaitHandle.OpenExisting(WakeEventName);
                ev.Set();
            }
            catch { }
            Shutdown(0);
            return;
        }

        base.OnStartup(e);
        _mainWindow = new MainWindow();
        SetupTrayIcon();
        StartWakeListener();
        _mainWindow.ShowAndFocus();
    }

    private void StartWakeListener()
    {
        try
        {
            var wakeEvent = new EventWaitHandle(false, EventResetMode.AutoReset, WakeEventName);
            _wakeEvent = wakeEvent;
            _wakeCts = new CancellationTokenSource();
            var token = _wakeCts.Token;
            _wakeTask = Task.Run(() =>
            {
                WaitHandle[] handles = [wakeEvent, token.WaitHandle];
                while (!token.IsCancellationRequested)
                {
                    int signaled = WaitHandle.WaitAny(handles);
                    if (signaled == 0 && !token.IsCancellationRequested)
                    {
                        Dispatcher.BeginInvoke(() => _mainWindow?.ShowAndFocus());
                    }
                    else
                    {
                        break;
                    }
                }
            });
        }
        catch { }
    }

    private void SetupTrayIcon()
    {
        _customTrayIcon = CreateKairoTrayIcon();
        _trayIcon = new Forms.NotifyIcon
        {
            Text = "Kairo — Local AI Command Bar (Ctrl+Shift+Space)",
            Icon = _customTrayIcon ?? SystemIcons.Application,
            Visible = true
        };

        var menu = new Forms.ContextMenuStrip();
        menu.Items.Add("Open Kairo (Ctrl+Shift+Space)", null, (_, _) => Dispatcher.Invoke(() => _mainWindow?.ShowAndFocus()));
        menu.Items.Add("Snip Screen & OCR", null, (_, _) => Dispatcher.Invoke(() => _mainWindow?.TriggerScreenSnip()));
        menu.Items.Add(new Forms.ToolStripSeparator());
        menu.Items.Add("Exit Kairo", null, (_, _) => Dispatcher.Invoke(ExitApp));

        _trayIcon.ContextMenuStrip = menu;
        _trayIcon.DoubleClick += (_, _) => Dispatcher.Invoke(() => _mainWindow?.ShowAndFocus());
    }

    private static Icon? CreateKairoTrayIcon()
    {
        try
        {
            using var bmp = new Bitmap(32, 32);
            using (var g = Graphics.FromImage(bmp))
            {
                g.SmoothingMode = SmoothingMode.AntiAlias;
                using var bg = new LinearGradientBrush(new Rectangle(0, 0, 32, 32),
                    Color.FromArgb(99, 102, 241), Color.FromArgb(20, 184, 166), 45f);
                using var path = new GraphicsPath();
                int r = 7;
                path.AddArc(1, 1, r * 2, r * 2, 180, 90);
                path.AddArc(31 - r * 2, 1, r * 2, r * 2, 270, 90);
                path.AddArc(31 - r * 2, 31 - r * 2, r * 2, r * 2, 0, 90);
                path.AddArc(1, 31 - r * 2, r * 2, r * 2, 90, 90);
                path.CloseFigure();
                g.FillPath(bg, path);

                using var font = new Font("Segoe UI", 16f, System.Drawing.FontStyle.Bold, GraphicsUnit.Pixel);
                using var sf = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
                g.DrawString("K", font, Brushes.White, new RectangleF(0, 1, 32, 31), sf);
            }
            IntPtr hIcon = bmp.GetHicon();
            try
            {
                using var handleIcon = Icon.FromHandle(hIcon);
                return (Icon)handleIcon.Clone();
            }
            finally
            {
                DestroyIcon(hIcon);
            }
        }
        catch
        {
            return null;
        }
    }

    public void ExitApp()
    {
        try { _wakeCts?.Cancel(); } catch { }
        try { _wakeTask?.Wait(TimeSpan.FromSeconds(2)); } catch { }
        try { _wakeCts?.Dispose(); } catch { }
        _wakeCts = null;
        _wakeTask = null;
        try { _wakeEvent?.Dispose(); } catch { }
        _wakeEvent = null;
        try { _instanceMutex?.ReleaseMutex(); _instanceMutex?.Dispose(); } catch { }
        _instanceMutex = null;

        if (_trayIcon != null)
        {
            _trayIcon.Visible = false;
            _trayIcon.Dispose();
            _trayIcon = null;
        }
        try { _customTrayIcon?.Dispose(); } catch { }
        _mainWindow?.CleanupAndClose();
        Shutdown();
    }
}
