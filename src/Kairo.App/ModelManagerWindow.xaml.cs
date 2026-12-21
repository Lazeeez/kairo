using System.Windows;
using Kairo.Inference;

namespace Kairo.App;

public partial class ModelManagerWindow : Window
{
    private sealed record ModelRow(string Id, string Precision, string SizeMb, string TargetSilicon, string Status);

    private readonly ModelCatalog _catalog;

    public ModelManagerWindow(ModelCatalog catalog)
    {
        InitializeComponent();
        WindowThemeHelper.ApplyDarkWindowChrome(this);
        _catalog = catalog;
        LoadCatalog(verifyHashes: false);
    }

    private void LoadCatalog(bool verifyHashes)
    {
        var (sigOk, sigDetail) = _catalog.VerifyManifestSignature();
        SignatureStatusText.Text = sigOk ? $"✓ {sigDetail}" : $"⚠ {sigDetail}";
        SignatureStatusText.Foreground = sigOk
            ? new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(94, 234, 212))
            : new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(251, 191, 36));

        CatalogMetaText.Text =
            $"Catalog v{_catalog.Manifest.CatalogVersion} · {_catalog.Manifest.Models.Count} models · Root: {_catalog.ModelsRoot}";

        var checks = verifyHashes
            ? _catalog.VerifyAll(verifyLargeWeights: false).ToDictionary(c => c.ModelId, StringComparer.OrdinalIgnoreCase)
            : null;

        var rows = new List<ModelRow>();
        foreach (var m in _catalog.Manifest.Models)
        {
            string fullPath = _catalog.ResolveFilePath(m.File);
            bool exists = System.IO.File.Exists(fullPath);
            string status = !exists
                ? "Missing"
                : (checks != null && checks.TryGetValue(m.Id, out var c)
                    ? (c.HashValid ? "SHA-256 Verified ✓" : "Hash Mismatch ✗")
                    : "Present on Disk");

            string arch = m.TargetArch is { Count: > 0 } ? string.Join(", ", m.TargetArch) : m.PreferredEp;
            rows.Add(new ModelRow(m.Id, m.Precision, (m.SizeBytes / (1024.0 * 1024.0)).ToString("F2"), arch, status));
        }
        ModelsGrid.ItemsSource = rows;
    }

    private void VerifyAll_Click(object sender, RoutedEventArgs e)
    {
        FooterMsg.Text = "Verifying ECDSA P-256 signature and SHA-256 digests...";
        LoadCatalog(verifyHashes: true);
        FooterMsg.Text = "Cryptographic verification complete.";
    }

    private void Rollback_Click(object sender, RoutedEventArgs e)
    {
        bool ok = ModelCatalog.RollbackManifest(_catalog.ModelsRoot);
        FooterMsg.Text = ok
            ? "Rolled back manifest.json to previous .bak snapshot."
            : "No previous manifest.json.bak snapshot available yet.";
        if (ok) LoadCatalog(verifyHashes: false);
    }

    private void Close_Click(object sender, RoutedEventArgs e) => Close();
}
