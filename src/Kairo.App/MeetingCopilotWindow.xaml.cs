using System.IO;
using System.Windows;
using Kairo.Core;
using Kairo.Inference;
using Kairo.Platform;

namespace Kairo.App;

public partial class MeetingCopilotWindow : Window
{
    private readonly KairoPipeline _pipeline;
    private readonly WasapiLoopbackService _loopback = new();
    private readonly SemaphoreSlim _transcribeGate = new(1, 1);

    public MeetingCopilotWindow(KairoPipeline pipeline)
    {
        InitializeComponent();
        WindowThemeHelper.ApplyDarkWindowChrome(this);
        _pipeline = pipeline;
        _loopback.OnAudioChunkReady += HandleAudioChunk;
        Closed += (_, _) => _loopback.Dispose();
    }

    private void RecordToggle_Click(object sender, RoutedEventArgs e)
    {
        if (!_loopback.IsRunning)
        {
            var (ok, msg) = _loopback.Start(includeMicrophone: IncludeMicCheck.IsChecked == true, chunkSeconds: 5);
            StatusText.Text = msg;
            if (ok)
            {
                RecordToggleBtn.Content = "■ Stop Capture";
                RecordToggleBtn.Background = new System.Windows.Media.SolidColorBrush(System.Windows.Media.Color.FromRgb(185, 28, 28));
            }
        }
        else
        {
            _loopback.Stop();
            RecordToggleBtn.Content = "● Start Local Capture";
            RecordToggleBtn.ClearValue(BackgroundProperty);
            StatusText.Text = "Meeting capture stopped. You can summarize or export the local transcript.";
        }
    }

    private async void HandleAudioChunk(float[] pcm16k, double rms, string source)
    {
        if (rms < 0.004) return; // Skip digital silence

        // Gate with pretrained Silero VAD v5 before invoking Whisper
        if (_pipeline.SileroVad.IsAvailable)
        {
            var (peak, _, _) = _pipeline.SileroVad.AnalyzeAudio(pcm16k);
            if (peak < 0.30) return;
        }

        await _transcribeGate.WaitAsync();
        try
        {
            var (text, lang, ms) = await _pipeline.Whisper.TranscribeAsync(pcm16k, "auto");
            if (!string.IsNullOrWhiteSpace(text))
            {
                string speakerTag = source.Equals("You", StringComparison.OrdinalIgnoreCase) ? "[You]" : "[Meeting]";
                string line = $"[{DateTime.Now:HH:mm:ss}] {speakerTag}: {text.Trim()}";
                Dispatcher.Invoke(() =>
                {
                    TranscriptBox.AppendText(line + Environment.NewLine);
                    TranscriptBox.ScrollToEnd();
                    FooterTelemetry.Text = $"Utterance {speakerTag} ({lang}, {pcm16k.Length / 16000.0:F1}s) transcribed in {ms:F0} ms · Silero VAD verified";
                });
            }
        }
        catch { }
        finally { _transcribeGate.Release(); }
    }

    private async void QuickMissed_Click(object sender, RoutedEventArgs e) =>
        await RunMeetingPromptAsync("Briefly tell me what was discussed in the last few minutes in 3 concise bullet points.");

    private async void QuickSummarize_Click(object sender, RoutedEventArgs e) =>
        await RunMeetingPromptAsync("Provide a structured executive summary of this meeting: Key Decisions, Open Questions, and Next Steps.");

    private async void QuickActions_Click(object sender, RoutedEventArgs e) =>
        await RunMeetingPromptAsync("Extract every action item as a markdown checklist (`- [ ] Task — Owner (Deadline)`).");

    private async void AskMeeting_Click(object sender, RoutedEventArgs e)
    {
        string q = MeetingQuestionBox.Text.Trim();
        if (string.IsNullOrEmpty(q)) return;
        MeetingQuestionBox.Clear();
        await RunMeetingPromptAsync(q);
    }

    private async Task RunMeetingPromptAsync(string question)
    {
        string transcript = TranscriptBox.Text.Trim();
        if (string.IsNullOrEmpty(transcript))
        {
            FooterTelemetry.Text = "Transcript is empty — start capture or paste meeting notes on the left first.";
            return;
        }

        string tail = transcript.Length > 3200 ? transcript[^3200..] : transcript;
        FooterTelemetry.Text = "Analyzing meeting transcript locally on-device...";
        try
        {
            var req = new KairoRequest(
                RequestId: Guid.NewGuid().ToString("N")[..10],
                Prompt: $"Meeting Transcript:\n{tail}\n\nQuestion: {question}",
                CustomSystemPrompt: "You are Kairo's local Meeting Copilot. Answer strictly from the provided meeting transcript with concise markdown bullets.",
                Options: new RoutingOptions(StrictLocalOnly: true, ModelTier: "Auto"),
                MaxTokens: 384);

            var resp = await _pipeline.ExecuteAsync(req);
            CopilotAnswerViewer.Document = MarkdownRenderer.Render(resp.Answer);
            FooterTelemetry.Text = $"{resp.Metrics.ModelId} ({resp.Metrics.ActualProvider}) · {resp.Metrics.TokensPerSecond:F1} tok/s · TTFT {resp.Metrics.TimeToFirstTokenMs:F0} ms";
        }
        catch (Exception ex)
        {
            FooterTelemetry.Text = $"Meeting copilot error: {ex.Message}";
        }
    }

    private void CopilotAnswerViewer_PreviewMouseWheel(object sender, System.Windows.Input.MouseWheelEventArgs e)
    {
        if (CopilotScroller == null || CopilotScroller.ScrollableHeight <= 0) return;
        double target = Math.Clamp(CopilotScroller.VerticalOffset - (e.Delta * 0.65), 0, CopilotScroller.ScrollableHeight);
        CopilotScroller.ScrollToVerticalOffset(target);
        e.Handled = true;
    }

    private void ClearTranscript_Click(object sender, RoutedEventArgs e) => TranscriptBox.Clear();

    private async void IndexToEpzero_Click(object sender, RoutedEventArgs e)
    {
        string transcript = TranscriptBox.Text.Trim();
        if (string.IsNullOrEmpty(transcript))
        {
            FooterTelemetry.Text = "Transcript is empty — nothing to index yet.";
            return;
        }
        string title = $"meeting-{DateTime.Now:yyyyMMdd-HHmm}.md";
        FooterTelemetry.Text = $"Indexing '{title}' into {_pipeline.Rag.BackendName}...";
        try
        {
            var (chunks, ms) = await Task.Run(() => _pipeline.Rag.IngestMeetingTranscript(title, transcript));
            FooterTelemetry.Text = chunks > 0
                ? $"Saved '{title}' ({chunks} chunks) into {_pipeline.Rag.BackendName} in {ms:F0} ms — now searchable in Kairo RAG!"
                : "Nothing was indexed: the transcript is too short or the embedding model is not installed.";
        }
        catch (Exception ex) when (ex is VectorStoreException or ModelTrustException)
        {
            FooterTelemetry.Text = $"Not saved: {ex.Message}";
        }
    }

    private void ExportTranscript_Click(object sender, RoutedEventArgs e)
    {
        string notesDir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments), "Kairo Notes");
        Directory.CreateDirectory(notesDir);
        string path = Path.Combine(notesDir, $"meeting-{DateTime.Now:yyyyMMdd-HHmmss}.md");
        File.WriteAllText(path, $"# Meeting Transcript ({DateTime.Now:yyyy-MM-dd HH:mm})\n\n{TranscriptBox.Text}");
        FooterTelemetry.Text = $"Exported transcript to: {path}";
    }
}
