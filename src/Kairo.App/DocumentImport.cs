using System.Windows;
using Kairo.Inference;

namespace Kairo.App;

internal static class DocumentImport
{
    // Called on a worker thread. Keep each batch bounded and ask before indexing more.
    public static string Run(Window owner, LocalRagEngine rag, string[] paths)
    {
        int offset = 0, added = 0, skipped = 0, chunks = 0;
        double elapsed = 0;
        while (true)
        {
            var page = rag.IngestPage(paths, offset);
            added += page.FilesAdded;
            skipped += page.FilesSkippedUnchanged;
            chunks += page.ChunksAdded;
            elapsed += page.ElapsedMs;
            string status = $"Indexed {added} file(s), skipped {skipped} unchanged, added {chunks} chunks in {elapsed:F0} ms.";
            if (page.NextOffset is not int next) return status;
            bool proceed = owner.Dispatcher.Invoke(() => owner.IsVisible &&
                System.Windows.MessageBox.Show(owner,
                    $"{status}\n\nMore documents remain. Process the next batch of up to 40 files?",
                    "Continue indexing", MessageBoxButton.YesNo, MessageBoxImage.Question) == MessageBoxResult.Yes);
            if (!proceed) return $"{status} Stopped with documents remaining.";
            offset = next;
        }
    }
}
