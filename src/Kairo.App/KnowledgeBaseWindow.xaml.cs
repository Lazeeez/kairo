using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using Kairo.Inference;
using Microsoft.Win32;

namespace Kairo.App;

public partial class KnowledgeBaseWindow : Window
{
    private readonly LocalRagEngine _rag;

    public KnowledgeBaseWindow(LocalRagEngine rag)
    {
        InitializeComponent();
        WindowThemeHelper.ApplyDarkWindowChrome(this);
        _rag = rag;
        RefreshView();
    }

    private void RefreshView()
    {
        var h = _rag.GetStoreHealth();
        StoreHealthText.Text =
            $"{h.Backend} | v{h.Version} | SIMD: {h.SimdLevel.ToUpperInvariant()} | Durable WAL: {(h.IsDurable ? "Yes" : "No")} | " +
            $"{h.SourceCount} source(s), {h.ChunkCount} chunks | Health: {h.Advice}";

        var folders = _rag.WatchedFolders;
        WatchedFoldersText.Text = folders.Count > 0
            ? $"Live FileSystemWatcher active on {folders.Count} folder(s): {string.Join(", ", folders)}"
            : "Watched folders: none (click '+ Watch Folder' or drag a folder onto Kairo for auto-reindexing)";

        try { SourcesGrid.ItemsSource = _rag.ListSources(); }
        catch (VectorStoreException ex) { StoreHealthText.Text = $"Sources unavailable: {ex.Message}"; }
    }

    /// <summary>Runs a store action off the UI thread and shows failures instead of crashing or hiding them.</summary>
    private async Task RunStoreActionAsync(Func<string> action)
    {
        string message;
        try { message = await Task.Run(action); }
        catch (Exception ex) when (ex is VectorStoreException or ModelTrustException or IOException)
        {
            message = $"Failed: {ex.Message}";
        }
        RefreshView();
        SearchResultsBox.Text = message;
    }

    private async void AddFiles_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFileDialog
        {
            Title = "Select PDF, Markdown, Code, or Text Files to Index in Epzero",
            Multiselect = true,
            Filter = "Supported Docs|*.pdf;*.md;*.txt;*.cs;*.py;*.json;*.yaml;*.yml;*.ts;*.js;*.cpp;*.h;*.ps1;*.csv;*.log|All Files|*.*"
        };
        if (dlg.ShowDialog() != true || dlg.FileNames.Length == 0) return;

        StoreHealthText.Text = $"Indexing {dlg.FileNames.Length} file(s) with Multilingual E5-Small -> Epzero...";
        await RunStoreActionAsync(() =>
        {
            var (added, skipped, chunks, ms) = _rag.IngestPathsDetailed(dlg.FileNames);
            return $"Indexed {added} file(s) ({skipped} unchanged skipped), {chunks} chunks in {ms:F1} ms.";
        });
    }

    private async void AddFolder_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFolderDialog { Title = "Select Folder to Index & Watch Live in Epzero" };
        if (dlg.ShowDialog() != true || string.IsNullOrWhiteSpace(dlg.FolderName)) return;

        StoreHealthText.Text = $"Indexing & watching folder '{dlg.FolderName}'...";
        await RunStoreActionAsync(() =>
        {
            var (added, skipped, chunks, ms) = _rag.IngestPathsDetailed([dlg.FolderName], maxFiles: 40);
            return $"Folder indexed & watched: {added} new/updated file(s), {skipped} unchanged skipped, {chunks} chunks in {ms:F1} ms.";
        });
    }

    private async void RemoveSource_Click(object sender, RoutedEventArgs e)
    {
        if (sender is System.Windows.Controls.Button btn && btn.Tag is string sourceFile && !string.IsNullOrWhiteSpace(sourceFile))
        {
            await RunStoreActionAsync(() =>
                $"Removed '{sourceFile}' ({_rag.RemoveSource(sourceFile)} chunk(s)) from the index.");
        }
    }

    private async void Maintain_Click(object sender, RoutedEventArgs e)
    {
        await RunStoreActionAsync(() =>
            $"Completed Epzero WAL checkpoint & HNSW graph maintenance in {_rag.MaintainAndCheckpoint():F2} ms.");
    }

    private async void ClearAll_Click(object sender, RoutedEventArgs e)
    {
        if (System.Windows.MessageBox.Show("Clear all indexed documents and reset the Epzero vector store?", "Confirm Clear",
                MessageBoxButton.YesNo, MessageBoxImage.Warning) != MessageBoxResult.Yes)
            return;
        await RunStoreActionAsync(() =>
        {
            _rag.Clear();
            return "Knowledge base cleared.";
        });
    }

    private void TestQueryBox_KeyDown(object sender, System.Windows.Input.KeyEventArgs e)
    {
        if (e.Key == Key.Enter) TestSearch_Click(sender, e);
    }

    private async void TestSearch_Click(object sender, RoutedEventArgs e)
    {
        string q = TestQueryBox.Text.Trim();
        string mode = (ModeBox.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "hybrid";
        if (string.IsNullOrWhiteSpace(q)) return;

        IReadOnlyList<RagSearchHit> hits;
        double ms;
        try { (hits, ms) = await Task.Run(() => _rag.Query(q, topK: 5, minSimilarity: 0.05, mode: mode)); }
        catch (Exception ex) when (ex is VectorStoreException or ModelTrustException)
        {
            SearchResultsBox.Text = $"Search failed: {ex.Message}";
            return;
        }
        var sb = new StringBuilder();
        sb.AppendLine($"Mode: {mode.ToUpperInvariant()} | Query+Search Latency: {ms:F2} ms | Hits: {hits.Count}");
        sb.AppendLine(new string('-', 72));
        foreach (var h in hits)
        {
            string preview = h.Text.Replace('\n', ' ').Replace('\r', ' ');
            if (preview.Length > 130) preview = preview[..130] + "...";
            sb.AppendLine($"[{h.SourceType}] {h.SourceFile}#chunk{h.ChunkIndex} | sim={h.Similarity:F3} | rrf={h.RrfScore:F4}");
            sb.AppendLine($"   {preview}");
        }
        SearchResultsBox.Text = sb.ToString();
    }
}
