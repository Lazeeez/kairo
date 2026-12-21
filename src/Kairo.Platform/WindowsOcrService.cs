using System.Drawing;
using System.Drawing.Imaging;
using System.IO;
using Windows.Globalization;
using Windows.Graphics.Imaging;
using Windows.Media.Ocr;
using Windows.Storage.Streams;

namespace Kairo.Platform;

/// <summary>
/// Real local on-device OCR using Windows 11 built-in Windows.Media.Ocr.
/// Supports English, Japanese, and any installed Windows OCR language packs with zero cloud calls.
/// </summary>
public sealed class WindowsOcrService
{
    public IReadOnlyList<string> AvailableLanguages =>
        OcrEngine.AvailableRecognizerLanguages.Select(l => l.LanguageTag).ToList();

    public async Task<(string Text, string LanguageUsed)> ExtractTextAsync(byte[] pngBytes, string? preferredLang = null)
    {
        if (pngBytes.Length == 0) return (string.Empty, "none");

        try
        {
            using var stream = new InMemoryRandomAccessStream();
            using (var writer = new DataWriter(stream.GetOutputStreamAt(0)))
            {
                writer.WriteBytes(pngBytes);
                await writer.StoreAsync();
                await writer.FlushAsync();
            }

            var decoder = await BitmapDecoder.CreateAsync(stream);
            using var softwareBitmap = await decoder.GetSoftwareBitmapAsync(
                BitmapPixelFormat.Bgra8, BitmapAlphaMode.Premultiplied);

            var engine = SelectEngine(preferredLang);
            if (engine == null) return (string.Empty, "unavailable");

            var result = await engine.RecognizeAsync(softwareBitmap);
            var lines = result.Lines.Select(l => l.Text.Trim()).Where(t => !string.IsNullOrEmpty(t));
            string joined = string.Join(Environment.NewLine, lines);

            // If primary language yielded very little text and Japanese pack is installed, retry Japanese
            if (joined.Length < 4 && !engine.RecognizerLanguage.LanguageTag.StartsWith("ja", StringComparison.OrdinalIgnoreCase))
            {
                var jaLang = OcrEngine.AvailableRecognizerLanguages
                    .FirstOrDefault(l => l.LanguageTag.StartsWith("ja", StringComparison.OrdinalIgnoreCase));
                if (jaLang != null)
                {
                    var jaEngine = OcrEngine.TryCreateFromLanguage(jaLang);
                    if (jaEngine != null)
                    {
                        var jaRes = await jaEngine.RecognizeAsync(softwareBitmap);
                        var jaText = string.Join(Environment.NewLine, jaRes.Lines.Select(l => l.Text.Trim()));
                        if (jaText.Length > joined.Length)
                            return (jaText, jaLang.LanguageTag);
                    }
                }
            }

            return (joined, engine.RecognizerLanguage.LanguageTag);
        }
        catch
        {
            return (string.Empty, "error");
        }
    }

    public async Task<(string Text, string LanguageUsed)> ExtractTextAsync(Bitmap bitmap, string? preferredLang = null)
    {
        using var ms = new MemoryStream();
        bitmap.Save(ms, ImageFormat.Png);
        return await ExtractTextAsync(ms.ToArray(), preferredLang);
    }

    private static OcrEngine? SelectEngine(string? preferredLang)
    {
        if (!string.IsNullOrWhiteSpace(preferredLang))
        {
            var lang = new Language(preferredLang);
            if (OcrEngine.IsLanguageSupported(lang))
                return OcrEngine.TryCreateFromLanguage(lang);
        }
        return OcrEngine.TryCreateFromUserProfileLanguages()
            ?? OcrEngine.AvailableRecognizerLanguages.Select(OcrEngine.TryCreateFromLanguage).FirstOrDefault(e => e != null);
    }
}
