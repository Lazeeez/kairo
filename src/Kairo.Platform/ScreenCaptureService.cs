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
            return CaptureRegion(new Rectangle(x, y, w, h));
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

        // Output raw [0, 1] RGB NCHW so each vision model (ResNet-18, CLIP, ViT-GPT2) applies its own exact normalization.
        var tensor = new float[3 * 224 * 224];
        const int plane = 224 * 224;
        var rect = new Rectangle(0, 0, 224, 224);
        var bmpData = resized.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format24bppRgb);
        try
        {
            int stride = bmpData.Stride;
            byte[] raw = new byte[stride * 224];
            Marshal.Copy(bmpData.Scan0, raw, 0, raw.Length);
            const float inv255 = 1f / 255f;
            for (int y = 0; y < 224; y++)
            {
                int rowOffset = y * stride;
                int rowPixelOffset = y * 224;
                for (int x = 0; x < 224; x++)
                {
                    int pxOffset = rowOffset + x * 3;
                    int idx = rowPixelOffset + x;
                    // Format24bppRgb stores channels in B, G, R order in memory.
                    tensor[idx] = raw[pxOffset + 2] * inv255;
                    tensor[plane + idx] = raw[pxOffset + 1] * inv255;
                    tensor[2 * plane + idx] = raw[pxOffset] * inv255;
                }
            }
        }
        finally
        {
            resized.UnlockBits(bmpData);
        }

        return (fullPng, tensor, label);
    }
}
