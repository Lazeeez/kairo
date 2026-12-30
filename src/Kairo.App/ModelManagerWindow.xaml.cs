using System.Windows;
using Kairo.Core;
using Kairo.Inference;

namespace Kairo.App;

public partial class ModelManagerWindow : Window
{
    private sealed record ModelRow(string Id, string Precision, string SizeMb, string TargetSilicon, string Status);

    private ModelCatalog _catalog;
    private ModelCatalog? _ownedReloadedCatalog;
    private bool _verifying;

    public ModelManagerWindow(ModelCatalog catalog)
    {
        InitializeComponent();
        WindowThemeHelper.ApplyDarkWindowChrome(this);
        _catalog = catalog;
        Closed += (_, _) =>
        {
            _ownedReloadedCatalog?.Dispose();
            _ownedReloadedCatalog = null;
        };
        RenderCatalog(checks: null);
    }

    private void RenderCatalog(Dictionary<string, ModelCheckResult>? checks)
    {
        var (sigOk, sigDetail) = _catalog.VerifyManifestSignature();
        SignatureStatusText.Text = sigOk ? $"✓ {sigDetail}" : $"⚠ {sigDetail}";
        SignatureStatusText.Foreground = sigOk
            ? new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(94, 234, 212))
            : new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(251, 191, 36));

        CatalogMetaText.Text =
            $"Catalog v{_catalog.Manifest.CatalogVersion} · {_catalog.Manifest.Models.Count} models · Root: {_catalog.ModelsRoot}";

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

    private async void VerifyAll_Click(object sender, RoutedEventArgs e)
    {
        if (_verifying) return;
        _verifying = true;
        var btn = sender as System.Windows.Controls.Button;
        if (btn != null) btn.IsEnabled = false;
        FooterMsg.Text = "Verifying ECDSA P-256 signature and SHA-256 digests...";
        try
        {
            var catalog = _catalog;
            var checks = await Task.Run(() =>
                catalog.VerifyAll(verifyLargeWeights: false)
                    .ToDictionary(c => c.ModelId, StringComparer.OrdinalIgnoreCase));
            RenderCatalog(checks);
            FooterMsg.Text = "Cryptographic verification complete.";
        }
        catch (Exception ex)
        {
            FooterMsg.Text = $"Verification failed: {ex.Message}";
        }
        finally
        {
            if (btn != null) btn.IsEnabled = true;
            _verifying = false;
        }
    }

    private void Rollback_Click(object sender, RoutedEventArgs e)
    {
        bool ok = ModelCatalog.RollbackManifest(_catalog.ModelsRoot);
        if (!ok)
        {
            FooterMsg.Text = "There is no previous model list to go back to.";
            return;
        }

        try
        {
            var fresh = new ModelCatalog(_catalog.ModelsRoot);
            _ownedReloadedCatalog?.Dispose();
            _ownedReloadedCatalog = fresh;
            _catalog = fresh;
            RenderCatalog(checks: null);
            FooterMsg.Text = "Rolled back and reloaded the previous model manifest.";
        }
        catch (Exception ex)
        {
            FooterMsg.Text = $"Rolled back manifest, but reload failed: {ex.Message}";
        }
    }

    private void Close_Click(object sender, RoutedEventArgs e) => Close();
}
