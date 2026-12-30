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

        // Convert WPF coordinates to exact physical screen pixels across mixed-DPI monitors.
        var topLeftPx = OverlayCanvas.PointToScreen(new System.Windows.Point(x, y));
        var bottomRightPx = OverlayCanvas.PointToScreen(new System.Windows.Point(x + w, y + h));
        int pxX = (int)Math.Round(topLeftPx.X);
        int pxY = (int)Math.Round(topLeftPx.Y);
        int pxW = Math.Max(1, (int)Math.Round(bottomRightPx.X - topLeftPx.X));
        int pxH = Math.Max(1, (int)Math.Round(bottomRightPx.Y - topLeftPx.Y));

        SelectedPhysicalRect = new Rectangle(pxX, pxY, pxW, pxH);
        DialogResult = true;
        Close();
    }
}
