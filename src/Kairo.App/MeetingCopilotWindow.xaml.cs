using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Threading;
using Kairo.Core;
using Kairo.Inference;
using Kairo.Platform;

namespace Kairo.App;

public partial class MeetingCopilotWindow : Window
{
    private readonly KairoPipeClient _pipeClient;
    private readonly Func<Task<KairoPipeline>> _getLocalPipeline;
    private readonly Func<KairoPipeline?> _peekLocalPipeline;
    private readonly WasapiLoopbackService _loopback = new();
    private readonly SemaphoreSlim _transcribeGate = new(1, 1);
    private readonly CancellationTokenSource _windowCts = new();
    private int _activeChunks;
    private int _closed;

    // Batched streaming progress state for Copilot answers
    private readonly object _streamLock = new();
    private readonly StringBuilder _streamBuffer = new();
    private int _streamFlushQueued;

    public MeetingCopilotWindow(
        KairoPipeClient pipeClient,
        Func<Task<KairoPipeline>> getLocalPipeline,
        Func<KairoPipeline?>? peekLocalPipeline = null)
    {
        InitializeComponent();
        WindowThemeHelper.ApplyDarkWindowChrome(this);
        _pipeClient = pipeClient;
        _getLocalPipeline = getLocalPipeline;
        _peekLocalPipeline = peekLocalPipeline ?? (() => null);
        _loopback.OnAudioChunkReady += HandleAudioChunk;
        Closed += OnWindowClosed;
    }

    public MeetingCopilotWindow(KairoPipeline pipeline)
        : this(new KairoPipeClient(), () => Task.FromResult(pipeline), () => pipeline)
    {
    }

    private void OnWindowClosed(object? sender, EventArgs e)
    {
        if (Interlocked.Exchange(ref _closed, 1) == 1) return;
        _loopback.OnAudioChunkReady -= HandleAudioChunk;
        try { _windowCts.Cancel(); } catch { }
        _loopback.Dispose();
        TryDisposeGateIfIdle();
    }

    private void TryDisposeGateIfIdle()
    {
        if (Volatile.Read(ref _closed) == 1 && Volatile.Read(ref _activeChunks) == 0)
        {
            try { _transcribeGate.Dispose(); } catch { }
            try { _windowCts.Dispose(); } catch { }
        }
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

    private void HandleAudioChunk(float[] pcm16k, double rms, string source)
    {
        if (rms < 0.004 || Volatile.Read(ref _closed) == 1) return; // Skip digital silence or closed window

        Interlocked.Increment(ref _activeChunks);
        _ = Task.Run(async () =>
        {
            bool gateHeld = false;
            try
            {
                var ct = _windowCts.Token;
                ct.ThrowIfCancellationRequested();

                // Offload Silero VAD off the WASAPI timer callback thread when a local pipeline is already loaded
                var existingLocal = _peekLocalPipeline();
                if (existingLocal?.SileroVad.IsAvailable == true)
                {
                    var (peak, _, _) = existingLocal.SileroVad.AnalyzeAudio(pcm16k);
                    if (peak < 0.30) return;
                }

                await _transcribeGate.WaitAsync(ct);
                gateHeld = true;

                string text = string.Empty;
                string lang = "auto";
                double ms = 0;

                // Route through Kairo.Daemon first so we don't duplicate Whisper/SLM memory in-process
                (string Text, string Language, double LatencyMs)? daemonRes = null;
                try
                {
                    daemonRes = await _pipeClient.TryTranscribeAsync(pcm16k, 400, ct);
                }
                catch (OperationCanceledException) { throw; }
                catch { }

                if (daemonRes.HasValue)
                {
                    (text, lang, ms) = daemonRes.Value;
                }
                else
                {
                    var local = await _getLocalPipeline();
                    if (existingLocal == null && local.SileroVad.IsAvailable)
                    {
                        var (peak, _, _) = local.SileroVad.AnalyzeAudio(pcm16k);
                        if (peak < 0.30) return;
                    }
                    (text, lang, ms) = await local.Whisper.TranscribeAsync(pcm16k, "auto", ct);
                }

                if (!string.IsNullOrWhiteSpace(text) && Volatile.Read(ref _closed) == 0)
                {
                    string speakerTag = source.Equals("You", StringComparison.OrdinalIgnoreCase) ? "[You]" : "[Meeting]";
                    string line = $"[{DateTime.Now:HH:mm:ss}] {speakerTag}: {text.Trim()}";
                    _ = Dispatcher.BeginInvoke(DispatcherPriority.Background, () =>
                    {
                        if (Volatile.Read(ref _closed) == 1) return;
                        TranscriptBox.AppendText(line + Environment.NewLine);
                        TranscriptBox.ScrollToEnd();
                        FooterTelemetry.Text = $"Utterance {speakerTag} ({lang}, {pcm16k.Length / 16000.0:F1}s) transcribed in {ms:F0} ms · Silero VAD verified";
                    });
                }
            }
            catch (OperationCanceledException) { }
            catch (ObjectDisposedException) { }
            catch { }
            finally
            {
                if (gateHeld)
                {
                    try { _transcribeGate.Release(); } catch (ObjectDisposedException) { }
                }
                Interlocked.Decrement(ref _activeChunks);
                TryDisposeGateIfIdle();
            }
        });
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

    private void EnqueueAnswerToken(string token)
    {
        lock (_streamLock) _streamBuffer.Append(token);
        if (Interlocked.Exchange(ref _streamFlushQueued, 1) == 0)
        {
            _ = Dispatcher.BeginInvoke(DispatcherPriority.Background, () =>
            {
                Interlocked.Exchange(ref _streamFlushQueued, 0);
                if (Volatile.Read(ref _closed) == 1) return;
                int chars;
                lock (_streamLock) chars = _streamBuffer.Length;
                if (chars > 0)
                    FooterTelemetry.Text = $"Generating meeting answer locally ({chars} chars streamed)...";
            });
        }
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
        lock (_streamLock) _streamBuffer.Clear();
        try
        {
            var req = new KairoRequest(
                RequestId: Guid.NewGuid().ToString("N")[..10],
                Prompt: $"Meeting Transcript:\n{tail}\n\nQuestion: {question}",
                CustomSystemPrompt: "You are Kairo's local Meeting Copilot. Answer strictly from the provided meeting transcript with concise markdown bullets.",
                Options: new RoutingOptions(StrictLocalOnly: true, ModelTier: "Auto"),
                MaxTokens: 384);

            KairoResponse? resp = null;
            var ct = _windowCts.Token;
            var daemonHealth = await _pipeClient.TryGetHealthAsync(250, ct);
            if (daemonHealth != null)
            {
                resp = await _pipeClient.InferStreamingAsync(
                    req,
                    onToken: EnqueueAnswerToken,
                    connectTimeoutMs: 500,
                    ct: ct);
            }
            if (resp == null)
            {
                var pipeline = await _getLocalPipeline();
                resp = await pipeline.ExecuteAsync(req, onToken: EnqueueAnswerToken, ct: ct);
            }

            if (Volatile.Read(ref _closed) == 1) return;
            CopilotAnswerViewer.Document = MarkdownRenderer.Render(resp.Answer);
            FooterTelemetry.Text = $"{resp.Metrics.ModelId} ({resp.Metrics.ActualProvider}) · {resp.Metrics.TokensPerSecond:F1} tok/s · TTFT {resp.Metrics.TimeToFirstTokenMs:F0} ms";
        }
        catch (OperationCanceledException) { }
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
        try
        {
            var pipeline = await _getLocalPipeline();
            FooterTelemetry.Text = $"Indexing '{title}' into {pipeline.Rag.BackendName}...";
            var (chunks, ms) = await Task.Run(() => pipeline.Rag.IngestMeetingTranscript(title, transcript));
            FooterTelemetry.Text = chunks > 0
                ? $"Saved '{title}' ({chunks} chunks) into {pipeline.Rag.BackendName} in {ms:F0} ms — now searchable in Kairo RAG!"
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
