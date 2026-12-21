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

        SourcesGrid.ItemsSource = _rag.ListSources();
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
        var (added, skipped, chunks, ms) = await Task.Run(() => _rag.IngestPathsDetailed(dlg.FileNames));
        RefreshView();
        SearchResultsBox.Text = $"Indexed {added} file(s) ({skipped} unchanged skipped), {chunks} chunks in {ms:F1} ms.";
    }

    private async void AddFolder_Click(object sender, RoutedEventArgs e)
    {
        var dlg = new Microsoft.Win32.OpenFolderDialog { Title = "Select Folder to Index & Watch Live in Epzero" };
        if (dlg.ShowDialog() != true || string.IsNullOrWhiteSpace(dlg.FolderName)) return;

        StoreHealthText.Text = $"Indexing & watching folder '{dlg.FolderName}'...";
        var (added, skipped, chunks, ms) = await Task.Run(() => _rag.IngestPathsDetailed([dlg.FolderName], maxFiles: 40));
        RefreshView();
        SearchResultsBox.Text = $"Folder indexed & watched: {added} new/updated file(s), {skipped} unchanged skipped, {chunks} chunks in {ms:F1} ms.";
    }

    private void RemoveSource_Click(object sender, RoutedEventArgs e)
    {
        if (sender is System.Windows.Controls.Button btn && btn.Tag is string sourceFile && !string.IsNullOrWhiteSpace(sourceFile))
        {
            int removed = _rag.RemoveSource(sourceFile);
            RefreshView();
            SearchResultsBox.Text = $"Removed '{sourceFile}' ({removed} chunk(s)) from Epzero WAL index.";
        }
    }

    private void Maintain_Click(object sender, RoutedEventArgs e)
    {
        double ms = _rag.MaintainAndCheckpoint();
        RefreshView();
        SearchResultsBox.Text = $"Completed Epzero WAL checkpoint & HNSW graph maintenance in {ms:F2} ms.";
    }

    private void ClearAll_Click(object sender, RoutedEventArgs e)
    {
        if (System.Windows.MessageBox.Show("Clear all indexed documents and reset the Epzero vector store?", "Confirm Clear",
                MessageBoxButton.YesNo, MessageBoxImage.Warning) != MessageBoxResult.Yes)
            return;
        _rag.Clear();
        RefreshView();
        SearchResultsBox.Text = "Epzero vector store cleared.";
    }

    private void TestQueryBox_KeyDown(object sender, System.Windows.Input.KeyEventArgs e)
    {
        if (e.Key == Key.Enter) TestSearch_Click(sender, e);
    }

    private void TestSearch_Click(object sender, RoutedEventArgs e)
    {
        string q = TestQueryBox.Text.Trim();
        string mode = (ModeBox.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "hybrid";
        if (string.IsNullOrWhiteSpace(q)) return;

        var (hits, ms) = _rag.Query(q, topK: 5, minSimilarity: 0.05, mode: mode);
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
