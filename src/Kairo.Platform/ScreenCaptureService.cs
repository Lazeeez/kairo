using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;

namespace Kairo.Platform;

public sealed class ScreenCaptureService
{
    [DllImport("user32.dll")]
    private static extern int GetSystemMetrics(int nIndex);

    private const int SmXVirtualScreen = 76;
    private const int SmYVirtualScreen = 77;
    private const int SmCxVirtualScreen = 78;
    private const int SmCyVirtualScreen = 79;

    private static readonly float[] Mean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] Std = [0.229f, 0.224f, 0.225f];

    public (byte[] FullPng, float[] VisionTensorNchw, string Summary) CaptureRegion(Rectangle region)
    {
        int w = Math.Max(16, region.Width);
        int h = Math.Max(16, region.Height);
        using var bmp = new Bitmap(w, h, PixelFormat.Format24bppRgb);
        using (var g = Graphics.FromImage(bmp))
        {
            g.CopyFromScreen(region.X, region.Y, 0, 0, new Size(w, h), CopyPixelOperation.SourceCopy);
        }
        return ProcessBitmap(bmp, $"Screen Region ({w}x{h})");
    }

    public (byte[] FullPng, float[] VisionTensorNchw, string Summary) CaptureFullDesktop()
    {
        try
        {
            int x = GetSystemMetrics(SmXVirtualScreen);
            int y = GetSystemMetrics(SmYVirtualScreen);
            int w = Math.Max(320, GetSystemMetrics(SmCxVirtualScreen));
            int h = Math.Max(240, GetSystemMetrics(SmCyVirtualScreen));
            return CaptureRegion(new Rectangle(x, y, Math.Min(w, 1920), Math.Min(h, 1080)));
        }
        catch
        {
            using var fallback = new Bitmap(224, 224, PixelFormat.Format24bppRgb);
            using (var g = Graphics.FromImage(fallback))
            {
                g.Clear(Color.FromArgb(20, 24, 32));
            }
            return ProcessBitmap(fallback, "Headless Fallback Frame");
        }
    }

    public (byte[] FullPng, float[] VisionTensorNchw, string Summary) LoadFromFile(string imagePath)
    {
        using var bmp = new Bitmap(imagePath);
        return ProcessBitmap(bmp, Path.GetFileName(imagePath));
    }

    public static (byte[] FullPng, float[] VisionTensorNchw, string Summary) ProcessBitmap(Bitmap source, string label)
    {
        byte[] fullPng;
        using (var ms = new MemoryStream())
        {
            source.Save(ms, ImageFormat.Png);
            fullPng = ms.ToArray();
        }

        using var resized = new Bitmap(224, 224, PixelFormat.Format24bppRgb);
        using (var g = Graphics.FromImage(resized))
        {
            g.InterpolationMode = InterpolationMode.HighQualityBicubic;
            g.DrawImage(source, 0, 0, 224, 224);
        }

        var tensor = new float[3 * 224 * 224];
        const int plane = 224 * 224;
        for (int y = 0; y < 224; y++)
        {
            for (int x = 0; x < 224; x++)
            {
                var px = resized.GetPixel(x, y);
                int idx = y * 224 + x;
                tensor[idx] = (px.R / 255f - Mean[0]) / Std[0];
                tensor[plane + idx] = (px.G / 255f - Mean[1]) / Std[1];
                tensor[2 * plane + idx] = (px.B / 255f - Mean[2]) / Std[2];
            }
        }

        return (fullPng, tensor, label);
    }
}
