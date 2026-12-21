using System.Drawing;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;

namespace Kairo.App;

/// <summary>
/// Full-screen translucent crosshair overlay allowing the user to drag-select any screen region.
/// Handles DPI scaling accurately so screen capture coordinates match physical pixels.
/// </summary>
public partial class SnipOverlayWindow : Window
{
    private System.Windows.Point _startPoint;
    private bool _dragging;

    public Rectangle? SelectedPhysicalRect { get; private set; }

    public SnipOverlayWindow()
    {
        InitializeComponent();
        Left = SystemParameters.VirtualScreenLeft;
        Top = SystemParameters.VirtualScreenTop;
        Width = SystemParameters.VirtualScreenWidth;
        Height = SystemParameters.VirtualScreenHeight;
    }

    private void Window_KeyDown(object sender, System.Windows.Input.KeyEventArgs e)
    {
        if (e.Key == Key.Escape)
        {
            SelectedPhysicalRect = null;
            DialogResult = false;
            Close();
        }
    }

    private void Window_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        _startPoint = e.GetPosition(OverlayCanvas);
        _dragging = true;
        SelectionRect.Visibility = Visibility.Visible;
        Canvas.SetLeft(SelectionRect, _startPoint.X);
        Canvas.SetTop(SelectionRect, _startPoint.Y);
        SelectionRect.Width = 0;
        SelectionRect.Height = 0;
        CaptureMouse();
    }

    private void Window_MouseMove(object sender, System.Windows.Input.MouseEventArgs e)
    {
        if (!_dragging) return;
        var cur = e.GetPosition(OverlayCanvas);
        double x = Math.Min(_startPoint.X, cur.X);
        double y = Math.Min(_startPoint.Y, cur.Y);
        double w = Math.Abs(cur.X - _startPoint.X);
        double h = Math.Abs(cur.Y - _startPoint.Y);
        Canvas.SetLeft(SelectionRect, x);
        Canvas.SetTop(SelectionRect, y);
        SelectionRect.Width = w;
        SelectionRect.Height = h;
    }

    private void Window_MouseLeftButtonUp(object sender, MouseButtonEventArgs e)
    {
        if (!_dragging) return;
        _dragging = false;
        ReleaseMouseCapture();

        var end = e.GetPosition(OverlayCanvas);
        double x = Math.Min(_startPoint.X, end.X);
        double y = Math.Min(_startPoint.Y, end.Y);
        double w = Math.Abs(end.X - _startPoint.X);
        double h = Math.Abs(end.Y - _startPoint.Y);

        if (w < 12 || h < 12)
        {
            DialogResult = false;
            Close();
            return;
        }

        // Convert WPF DIPs to physical screen pixels
        var dpi = VisualTreeHelper.GetDpi(this);
        int pxX = (int)Math.Round((Left + x) * dpi.DpiScaleX);
        int pxY = (int)Math.Round((Top + y) * dpi.DpiScaleY);
        int pxW = (int)Math.Round(w * dpi.DpiScaleX);
        int pxH = (int)Math.Round(h * dpi.DpiScaleY);

        SelectedPhysicalRect = new Rectangle(pxX, pxY, pxW, pxH);
        DialogResult = true;
        Close();
    }
}
