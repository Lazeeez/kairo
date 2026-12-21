using System.Drawing;
using System.Windows;
using Forms = System.Windows.Forms;

namespace Kairo.App;

public partial class App : System.Windows.Application
{
    private MainWindow? _mainWindow;
    private Forms.NotifyIcon? _trayIcon;

    protected override void OnStartup(StartupEventArgs e)
    {
        base.OnStartup(e);
        _mainWindow = new MainWindow();
        SetupTrayIcon();
        _mainWindow.ShowAndFocus();
    }

    private void SetupTrayIcon()
    {
        _trayIcon = new Forms.NotifyIcon
        {
            Text = "Kairo — Local AI Command Bar (Ctrl+Shift+Space)",
            Icon = SystemIcons.Application,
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

    public void ExitApp()
    {
        if (_trayIcon != null)
        {
            _trayIcon.Visible = false;
            _trayIcon.Dispose();
            _trayIcon = null;
        }
        _mainWindow?.CleanupAndClose();
        Shutdown();
    }
}
