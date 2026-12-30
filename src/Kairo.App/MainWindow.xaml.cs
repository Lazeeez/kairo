using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Interop;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Kairo.Core;
using Kairo.Inference;
using Kairo.Platform;

namespace Kairo.App;

public partial class MainWindow : Window
{
    private readonly ActiveWindowService _activeWindow = new();
    private readonly HardwareProbeService _hardware = new();
    private readonly ScreenCaptureService _screenCapture = new();
    private readonly WindowsOcrService _ocr = new();
    private readonly AudioCaptureService _audio = new();
    private readonly GlobalHotkeyService _hotkey = new();
    private readonly KairoPipeClient _pipeClient = new();
    private readonly UserSettingsStore _store = new();
    private readonly SlashCommandRegistry _slashCommands = new();
    private List<SlashCommand> _filteredSlashCommands = [];

    private KairoPipeline? _localPipeline;
    private readonly SemaphoreSlim _pipelineInitLock = new(1, 1);

    private IntPtr _previousForegroundHwnd = IntPtr.Zero;
    private ActiveAppContext? _capturedAppContext;
    private bool _includeSelectedText;
    private bool _includeClipboard;

    private string? _attachedSnipOcr;
    private float[]? _attachedVisionTensor;
    private float[]? _attachedAudioMel;
    private string? _attachedVoiceTranscript;
    private float[]? _attachedInkGray;
    private float[]? _attachedInkRgb;

    private readonly List<ChatTurn> _threadHistory = [];
    private string _currentThreadId = Guid.NewGuid().ToString("N")[..10];
    private List<HistoryEntry> _savedHistory = [];
    private string _latestRawAnswer = string.Empty;

    private CancellationTokenSource? _generationCts;
    private string? _activeRequestId;
    private bool _isClosingForExit;
    private bool _initializingUi = true;

    // Batched UI streaming buffer (avoids per-token synchronous Dispatcher.Invoke stalls/deadlocks)
    private readonly object _streamBufferLock = new();
    private readonly StringBuilder _streamBuffer = new();
    private int _streamFlushQueued;

    // Live Voice Meter, Rolling Partial Captions & Silence Auto-Stop End-Pointing
    private DispatcherTimer? _voiceTimer;
    private bool _voiceHeardSpeech;
    private DateTime _lastSpeechUtc;
    private DateTime _lastRollingTranscribeUtc;
    private bool _rollingTranscribeBusy;
    private bool _vadCheckBusy;
    private bool _vadSpeechDetected;

    public MainWindow()
    {
        InitializeComponent();
        PromptBox.TextChanged += (_, _) =>
        {
            PromptPlaceholder.Visibility = string.IsNullOrEmpty(PromptBox.Text) ? Visibility.Visible : Visibility.Collapsed;
            UpdateSlashAutocomplete();
        };

        LoadPersistedSettings();
        _initializingUi = false;

        SourceInitialized += OnSourceInitialized;
        Loaded += async (_, _) =>
        {
            PositionTopCenter();
            RefreshHardwareUi();
            try
            {
                // Avoid spinning up a second in-process KairoPipeline (and duplicate epzero_worker) when Kairo.Daemon is reachable.
                var daemonHealth = await _pipeClient.TryGetHealthAsync(300);
                if (daemonHealth == null)
                {
                    var p = await GetLocalPipelineAsync();
                    UpdateRagPill(p.Rag);
                }
                else
                {
                    ModeBadgeText.Text = "Daemon · Ready";
                }
            }
            catch { }
        };
    }

    private void UpdateSlashAutocomplete()
    {
        string text = PromptBox.Text;
        if (text.StartsWith('/') && !text.Contains(' '))
        {
            _filteredSlashCommands = _slashCommands.Search(text).ToList();
            if (_filteredSlashCommands.Count > 0)
            {
                SlashCommandList.ItemsSource = _filteredSlashCommands
                    .Select(c => $"{c.Trigger,-10}  {c.Title}  —  {c.Description}")
                    .ToList();
                SlashCommandList.SelectedIndex = 0;
                SlashPopup.Visibility = Visibility.Visible;
                return;
            }
        }
        SlashPopup.Visibility = Visibility.Collapsed;
    }

    private void CommitSelectedSlashCommand()
    {
        int idx = SlashCommandList.SelectedIndex;
        if (idx < 0 || idx >= _filteredSlashCommands.Count) return;
        var cmd = _filteredSlashCommands[idx];
        SlashPopup.Visibility = Visibility.Collapsed;

        if (cmd.ActionHint == "open_meeting")
        {
            PromptBox.Clear();
            MeetingBtn_Click(this, new RoutedEventArgs());
            return;
        }

        PromptBox.Text = cmd.Trigger + " ";
        PromptBox.CaretIndex = PromptBox.Text.Length;
        PromptBox.Focus();
    }

    private void SlashCommandList_Commit(object sender, MouseButtonEventArgs e) => CommitSelectedSlashCommand();

    private void SlashCommandList_KeyDown(object sender, System.Windows.Input.KeyEventArgs e)
    {
        if (e.Key == Key.Enter || e.Key == Key.Tab)
        {
            e.Handled = true;
            CommitSelectedSlashCommand();
        }
    }

    private void LoadPersistedSettings()
    {
        var s = _store.LoadSettings();
        StrictLocalCheck.IsChecked = s.StrictLocalOnly;
        AutoVadCheck.IsChecked = s.AutoVoiceEndpointing;
        ClipFallbackCheck.IsChecked = s.EnableClipboardFallbackSelection;
        CloudUrlBox.Text = s.CloudEndpointUrl;
        StartupCheck.IsChecked = StartupRegistrationService.IsEnabled();

        SelectComboByTag(ModelTierCombo, s.ModelTier);
        SelectComboByContent(ProviderCombo, s.PreferredProvider);
        SelectComboByContent(HotkeyCombo, s.HotkeyPreset);
        RefreshHistoryList();
    }

    private void SaveCurrentSettings()
    {
        if (_initializingUi) return;
        string tier = (ModelTierCombo.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "Auto";
        string ep = (ProviderCombo.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "Auto";
        string hk = (HotkeyCombo.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "Ctrl+Shift+Space";
        _store.SaveSettings(new UserSettings(
            ModelTier: tier,
            PreferredProvider: ep,
            StrictLocalOnly: StrictLocalCheck.IsChecked == true,
            CloudEndpointUrl: CloudUrlBox.Text.Trim(),
            AutoVoiceEndpointing: AutoVadCheck.IsChecked == true,
            StartWithWindows: StartupCheck.IsChecked == true,
            HotkeyPreset: hk,
            EnableClipboardFallbackSelection: ClipFallbackCheck.IsChecked == true));
    }

    private void RefreshHistoryList()
    {
        _savedHistory = _store.LoadHistory(30);
        HistoryList.ItemsSource = _savedHistory.Select(h =>
            $"[{h.TimestampUtc.ToLocalTime():HH:mm}] {(h.Prompt.Length > 58 ? h.Prompt[..58] + "…" : h.Prompt)}  ({h.ModelId})").ToList();
    }

    private void OnSourceInitialized(object? sender, EventArgs e)
    {
        var handle = new WindowInteropHelper(this).Handle;
        var source = HwndSource.FromHwnd(handle);
        source?.AddHook(WndProc);
        ApplySelectedHotkey(handle);
    }

    private void ApplySelectedHotkey(IntPtr handle)
    {
        if (handle == IntPtr.Zero) return;
        string preset = (HotkeyCombo.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "Ctrl+Shift+Space";
        var res = _hotkey.TryRegisterPreset(handle, preset);
        _hotkey.TryRegisterQuickTransform(handle);
        if (!res.Success)
        {
            MetricsFooterText.Text = res.Message;
            ResponseCard.Visibility = Visibility.Visible;
        }
    }

    private IntPtr WndProc(IntPtr hwnd, int msg, IntPtr wParam, IntPtr lParam, ref bool handled)
    {
        if (msg == GlobalHotkeyService.WmHotkey)
        {
            handled = true;
            int id = wParam.ToInt32();
            if (id == GlobalHotkeyService.QuickTransformHotkeyId)
            {
                _ = RunInPlaceQuickTranslateAsync();
            }
            else
            {
                if (IsVisible && IsActive) Hide();
                else ShowAndFocus();
            }
        }
        return IntPtr.Zero;
    }

    private async Task RunInPlaceQuickTranslateAsync()
    {
        IntPtr targetHwnd = _hotkey.CaptureCurrentForegroundHandle();
        var appCtx = _activeWindow.CaptureForeground(includeClipboard: false, allowClipboardFallbackSelection: true);
        string selected = appCtx.SelectedText?.Trim() ?? string.Empty;
        if (string.IsNullOrEmpty(selected))
        {
            ShowAndFocus();
            MetricsFooterText.Text = "Highlight text in any app and press Ctrl+Shift+J for instant in-place EN ↔ JA translation.";
            ResponseCard.Visibility = Visibility.Visible;
            return;
        }

        try
        {
            var req = new KairoRequest(
                RequestId: Guid.NewGuid().ToString("N")[..10],
                Prompt: selected,
                ActionPreset: "EN ↔ JA",
                AppContext: appCtx,
                Options: BuildRoutingOptions(),
                MaxTokens: 256);

            KairoResponse? resp = null;
            var daemonHealth = await _pipeClient.TryGetHealthAsync(250);
            if (daemonHealth != null)
            {
                resp = await _pipeClient.InferStreamingAsync(req, connectTimeoutMs: 500);
            }
            if (resp == null)
            {
                var pipeline = await GetLocalPipelineAsync();
                resp = await pipeline.ExecuteAsync(req);
            }

            if (!string.IsNullOrWhiteSpace(resp.Answer))
            {
                System.Windows.Clipboard.SetText(resp.Answer.Trim());
                _hotkey.PasteIntoWindow(targetHwnd);
            }
        }
        catch { }
    }

    public void ShowAndFocus()
    {
        _previousForegroundHwnd = _hotkey.CaptureCurrentForegroundHandle();
        _capturedAppContext = _activeWindow.CaptureForeground(
            includeClipboard: true,
            allowClipboardFallbackSelection: ClipFallbackCheck.IsChecked == true);
        _includeSelectedText = !string.IsNullOrWhiteSpace(_capturedAppContext.SelectedText);
        // Clipboard is strictly opt-in so stale copied logs/URLs never pollute general questions
        _includeClipboard = false;
        if (ClipboardIncludeCheck != null) ClipboardIncludeCheck.IsChecked = false;

        UpdateContextPills();
        PositionTopCenter();
        Show();
        Activate();
        PromptBox.Focus();
        PromptBox.SelectAll();
        RefreshHardwareUi();
    }

    private void PositionTopCenter()
    {
        var work = SystemParameters.WorkArea;
        Left = work.Left + (work.Width - Width) / 2;
        Top = work.Top + Math.Max(42, work.Height * 0.10);
    }

    private void UpdateContextPills()
    {
        if (_capturedAppContext != null && !string.Equals(_capturedAppContext.ProcessName, "Kairo.App", StringComparison.OrdinalIgnoreCase))
        {
            ActiveAppPill.Visibility = Visibility.Visible;
            string title = _capturedAppContext.WindowTitle.Length > 32
                ? _capturedAppContext.WindowTitle[..32] + "…"
                : _capturedAppContext.WindowTitle;
            ActiveAppText.Text = $"App: {_capturedAppContext.ProcessName} ({title})";
        }
        else
        {
            ActiveAppPill.Visibility = Visibility.Collapsed;
        }

        if (_includeSelectedText && !string.IsNullOrWhiteSpace(_capturedAppContext?.SelectedText))
        {
            SelectionPill.Visibility = Visibility.Visible;
            SelectionPillText.Text = $"Selected ({_capturedAppContext.SelectedText.Length} chars)";
        }
        else
        {
            SelectionPill.Visibility = Visibility.Collapsed;
        }

        if (!_includeSelectedText && !string.IsNullOrWhiteSpace(_capturedAppContext?.ClipboardText))
        {
            ClipboardPill.Visibility = Visibility.Visible;
            ClipboardPillText.Text = _includeClipboard
                ? $"Clipboard attached ({_capturedAppContext.ClipboardText.Length} chars)"
                : $"Attach Clipboard ({_capturedAppContext.ClipboardText.Length} chars)";
        }
        else
        {
            ClipboardPill.Visibility = Visibility.Collapsed;
        }
    }

    private async Task<KairoPipeline> GetLocalPipelineAsync()
    {
        if (_localPipeline != null) return _localPipeline;
        await _pipelineInitLock.WaitAsync();
        try
        {
            if (_localPipeline == null)
            {
                _localPipeline = await Task.Run(() => new KairoPipeline());
                _localPipeline.Rag.OnAutoReindexed += message =>
                    Dispatcher.BeginInvoke(() => MetricsFooterText.Text = message);
            }
            return _localPipeline;
        }
        finally { _pipelineInitLock.Release(); }
    }

    private async void AskBtn_Click(object sender, RoutedEventArgs e) => await RunPromptAsync(null);

    private async void PresetChip_Click(object sender, RoutedEventArgs e)
    {
        if (sender is System.Windows.Controls.Button btn && btn.Tag is string preset)
            await RunPromptAsync(preset);
    }

    private async Task RunPromptAsync(string? actionPreset)
    {
        SlashPopup.Visibility = Visibility.Collapsed;
        string rawPrompt = PromptBox.Text.Trim();
        var (slashCmd, parsedPrompt) = _slashCommands.Parse(rawPrompt);
        if (slashCmd?.ActionHint == "open_meeting")
        {
            PromptBox.Clear();
            MeetingBtn_Click(this, new RoutedEventArgs());
            return;
        }

        string prompt = slashCmd != null ? parsedPrompt : rawPrompt;
        if (string.IsNullOrEmpty(prompt) && string.IsNullOrEmpty(actionPreset) && slashCmd == null &&
            string.IsNullOrEmpty(_attachedSnipOcr) && !_includeClipboard && !_includeSelectedText)
        {
            return;
        }

        if (SketchCanvas.Strokes.Count > 0)
        {
            (_attachedInkGray, _attachedInkRgb) = RasterizeInkCanvas();
        }

        // If user clicked a quick preset (Summarize / Rewrite / EN <-> JA) with an empty prompt and no selection,
        // automatically include clipboard text so 1-click clipboard actions still work effortlessly!
        bool attachClipboardForRun = _includeClipboard ||
                                     (string.IsNullOrEmpty(prompt) && !string.IsNullOrEmpty(actionPreset) &&
                                      !_includeSelectedText && !string.IsNullOrWhiteSpace(_capturedAppContext?.ClipboardText));

        var appCtx = _capturedAppContext == null
            ? null
            : _capturedAppContext with
            {
                SelectedText = _includeSelectedText ? _capturedAppContext.SelectedText : null,
                ClipboardText = attachClipboardForRun ? _capturedAppContext.ClipboardText : null
            };

        var routingOpts = BuildRoutingOptions();
        if (slashCmd != null && !string.Equals(slashCmd.PreferredTier, "Auto", StringComparison.OrdinalIgnoreCase))
            routingOpts = routingOpts with { ModelTier = slashCmd.PreferredTier };

        string? priorRequestId = _activeRequestId;
        if (!string.IsNullOrEmpty(priorRequestId))
            _ = _pipeClient.TryCancelRequestAsync(priorRequestId);

        var oldCts = _generationCts;
        if (oldCts != null)
        {
            try { oldCts.Cancel(); } catch { }
            try { oldCts.Dispose(); } catch { }
        }
        var currentCts = new CancellationTokenSource();
        _generationCts = currentCts;

        bool useRag = RagPill.Visibility == Visibility.Visible && RagActiveCheck.IsChecked == true;
        _activeRequestId = Guid.NewGuid().ToString("N")[..12];
        var request = new KairoRequest(
            RequestId: _activeRequestId,
            Prompt: prompt,
            ActionPreset: actionPreset ?? slashCmd?.Trigger,
            Modality: DetermineModality(),
            AppContext: appCtx,
            VoiceTranscript: _attachedVoiceTranscript,
            AudioMelSpec40x48: _attachedAudioMel,
            ScreenOcrText: _attachedSnipOcr,
            VisionRgb224x224: _attachedVisionTensor,
            InkGray64x64: _attachedInkGray,
            Options: routingOpts,
            MaxTokens: 448,
            ConversationHistory: _threadHistory.Count > 0 ? _threadHistory.ToList() : null,
            InkRgb224x224: _attachedInkRgb,
            ThreadId: _currentThreadId,
            CustomSystemPrompt: slashCmd?.SystemPrompt,
            UseLocalRag: useRag);

        lock (_streamBufferLock) _streamBuffer.Clear();
        Interlocked.Exchange(ref _streamFlushQueued, 0);

        SetBusy(true);
        ResponseCard.Visibility = Visibility.Visible;
        StreamingBox.Visibility = Visibility.Visible;
        MarkdownViewer.Visibility = Visibility.Collapsed;
        StreamingBox.Text = string.Empty;
        _latestRawAnswer = string.Empty;
        MetricsFooterText.Text = "Thinking locally on-device...";

        try
        {
            KairoResponse? response = null;
            bool usedDaemon = false;

            var daemonHealth = await _pipeClient.TryGetHealthAsync(250, currentCts.Token);
            if (daemonHealth != null)
            {
                usedDaemon = true;
                response = await _pipeClient.InferStreamingAsync(
                    request,
                    onToken: EnqueueStreamToken,
                    connectTimeoutMs: 500,
                    ct: currentCts.Token);
            }
            else
            {
                var pipeline = await GetLocalPipelineAsync();
                response = await pipeline.ExecuteAsync(
                    request,
                    onToken: EnqueueStreamToken,
                    ct: currentCts.Token);
            }

            FlushStreamBuffer();
            if (response != null)
            {
                _latestRawAnswer = string.IsNullOrEmpty(response.Answer) ? StreamingBox.Text : response.Answer;
                RenderMarkdownAnswer(_latestRawAnswer);
                PopulateQuickActions(_latestRawAnswer, rawPrompt);

                // Append to multi-turn thread & persistent history
                string userSummary = string.IsNullOrWhiteSpace(rawPrompt) ? $"[{actionPreset ?? "Context"}]" : rawPrompt;
                _threadHistory.Add(new ChatTurn("user", userSummary));
                _threadHistory.Add(new ChatTurn("assistant", _latestRawAnswer));
                UpdateThreadBadge();

                _store.AppendHistory(new HistoryEntry(
                    response.RequestId, DateTimeOffset.UtcNow, userSummary, _latestRawAnswer,
                    response.Metrics.ModelId, response.Metrics.ActualProvider, response.Metrics.TokensPerSecond));
                RefreshHistoryList();

                PromptBox.Clear();
                UpdateResultBadgesAndInspector(response, usedDaemon);
            }
        }
        catch (OperationCanceledException)
        {
            FlushStreamBuffer();
            _latestRawAnswer = StreamingBox.Text;
            RenderMarkdownAnswer(_latestRawAnswer);
            MetricsFooterText.Text = "Generation stopped.";
        }
        catch (Exception ex)
        {
            FlushStreamBuffer();
            StreamingBox.Text = $"Error: {ex.Message}";
            MetricsFooterText.Text = "Inference error — check Inspector for diagnostics.";
        }
        finally
        {
            if (ReferenceEquals(_generationCts, currentCts))
            {
                _activeRequestId = null;
                SetBusy(false);
            }
        }
    }

    private void EnqueueStreamToken(string token)
    {
        lock (_streamBufferLock)
        {
            _streamBuffer.Append(token);
        }
        if (Interlocked.Exchange(ref _streamFlushQueued, 1) == 0)
        {
            _ = Dispatcher.BeginInvoke(DispatcherPriority.Background, FlushStreamBuffer);
        }
    }

    private void FlushStreamBuffer()
    {
        Interlocked.Exchange(ref _streamFlushQueued, 0);
        string chunk;
        lock (_streamBufferLock)
        {
            if (_streamBuffer.Length == 0) return;
            chunk = _streamBuffer.ToString();
            _streamBuffer.Clear();
        }
        StreamingBox.AppendText(chunk);
        ResponseScroller.ScrollToEnd();
    }

    private void RenderMarkdownAnswer(string markdown)
    {
        StreamingBox.Visibility = Visibility.Collapsed;
        MarkdownViewer.Document = MarkdownRenderer.Render(markdown);
        MarkdownViewer.Visibility = Visibility.Visible;
    }

    private void UpdateThreadBadge()
    {
        int turns = _threadHistory.Count / 2;
        ThreadBadge.Visibility = turns > 0 ? Visibility.Visible : Visibility.Collapsed;
        ThreadBadgeText.Text = $"Thread: {turns}";
    }

    private void UpdateResultBadgesAndInspector(KairoResponse res, bool usedDaemon)
    {
        string epLabel = res.Metrics.UsedCloud
            ? "Cloud API"
            : (res.Metrics.ActualProvider.Contains("Dml", StringComparison.OrdinalIgnoreCase) ? "DirectML GPU" : "CPU Local");

        string kvTag = res.Metrics.KvCacheHit ? " · KV-Hit" : "";
        ModeBadgeText.Text = $"{(usedDaemon ? "Daemon" : "Local")} · {epLabel}{kvTag}";
        MetricsFooterText.Text =
            $"{epLabel} · {res.Metrics.ModelId} · {res.Metrics.TokensPerSecond:F1} tok/s · TTFT {res.Metrics.TimeToFirstTokenMs:F0} ms{kvTag} · Total {res.Metrics.TotalLatencyMs:F0} ms" +
            (res.RagNote == null ? "" : $" · {res.RagNote}");
        if (res.ModelWarning != null) MetricsFooterText.Text = $"⚠ {res.ModelWarning} · {MetricsFooterText.Text}";

        if (res.Privacy.Tier == SensitivityTier.SensitivePii || res.Privacy.PromptInjectionFlagged)
        {
            PrivacyBadge.Background = new SolidColorBrush(System.Windows.Media.Color.FromRgb(69, 26, 3));
            PrivacyBadge.BorderBrush = new SolidColorBrush(System.Windows.Media.Color.FromRgb(245, 158, 11));
            PrivacyBadgeText.Foreground = new SolidColorBrush(System.Windows.Media.Color.FromRgb(252, 211, 77));
            PrivacyBadgeText.Text = res.Privacy.PromptInjectionFlagged
                ? "Injection Guard · Local"
                : $"PII Shielded ({res.Privacy.DetectedPatterns.Count}) · Local";
        }
        else
        {
            PrivacyBadge.Background = new SolidColorBrush(System.Windows.Media.Color.FromRgb(22, 51, 45));
            PrivacyBadge.BorderBrush = new SolidColorBrush(System.Windows.Media.Color.FromRgb(20, 184, 166));
            PrivacyBadgeText.Foreground = new SolidColorBrush(System.Windows.Media.Color.FromRgb(94, 234, 212));
            PrivacyBadgeText.Text = res.Metrics.UsedCloud ? "Public · Cloud Escalated" : "Privacy Shield · Local";
        }

        var lines = new List<string>
        {
            $"Target:     {res.Routing.Target} ({res.Metrics.ActualProvider})",
            $"Model:      {res.Metrics.ModelId} [{res.Routing.Precision}]",
            $"Intent:     {res.PredictedIntent} ({res.IntentConfidence:P0}) | Complexity: {res.ComplexityScore:F2}",
            $"Privacy:    {res.Privacy.Tier} — {res.Privacy.Summary}",
            $"Fallbacks:  {string.Join(" -> ", res.Routing.FallbackChain)}",
            $"Reasons:    {string.Join(" | ", res.Routing.Reasons)}"
        };
        if (!string.IsNullOrWhiteSpace(res.VisualCaption))
            lines.Add($"VLM Caption: {res.VisualCaption}");
        if (res.VisualDescriptions is { Count: > 0 })
            lines.Add($"CLIP Vision:{Environment.NewLine}  - {string.Join(Environment.NewLine + "  - ", res.VisualDescriptions)}");
        if (res.RagCitations is { Count: > 0 })
            lines.Add($"Local RAG:  {string.Join(" | ", res.RagCitations)}");
        if (res.Privacy.NerEntities is { Count: > 0 })
            lines.Add($"mBERT NER:  {string.Join(", ", res.Privacy.NerEntities)}");
        if (!string.IsNullOrEmpty(res.DetectedInkGesture))
            lines.Add($"Ink CNN:    {res.DetectedInkGesture} ({res.InkConfidence:P0})");
        if (!string.IsNullOrEmpty(res.AudioVadClass))
            lines.Add($"Audio VAD:  {res.AudioVadClass} (p={res.VadProbability:F2})");
        if (res.Routing.FallbackTriggered && !string.IsNullOrEmpty(res.Routing.FallbackNote))
            lines.Add($"Fallback!:  {res.Routing.FallbackNote}");

        RoutingTraceText.Text = string.Join(Environment.NewLine, lines);
        var hwNow = _hardware.Sample();
        RecordTelemetrySample(res.Metrics.TokensPerSecond, res.Metrics.TimeToFirstTokenMs, hwNow.GpuTempCelsius);
        RefreshHardwareUi();
    }

    private readonly List<(double TokPerSec, double TtftMs, double GpuTempC)> _sparklineHistory = [];

    private void RecordTelemetrySample(double tokPerSec, double ttftMs, double gpuTempC)
    {
        _sparklineHistory.Add((tokPerSec, ttftMs, gpuTempC));
        if (_sparklineHistory.Count > 18) _sparklineHistory.RemoveAt(0);
        RenderTelemetrySparklines();
    }

    private void RenderTelemetrySparklines()
    {
        if (TelemetrySparklineCanvas == null) return;
        TelemetrySparklineCanvas.Children.Clear();
        if (_sparklineHistory.Count == 0) return;

        double maxTok = Math.Max(110.0, _sparklineHistory.Max(s => s.TokPerSec));
        double barW = 14;
        double gap = 4;
        double canvasH = 34;

        for (int i = 0; i < _sparklineHistory.Count; i++)
        {
            var s = _sparklineHistory[i];
            double h = Math.Max(3, (s.TokPerSec / maxTok) * (canvasH - 4));
            var bar = new System.Windows.Shapes.Rectangle
            {
                Width = barW,
                Height = h,
                RadiusX = 2,
                RadiusY = 2,
                Fill = s.GpuTempC >= 82
                    ? new SolidColorBrush(System.Windows.Media.Color.FromRgb(245, 158, 11))
                    : new SolidColorBrush(System.Windows.Media.Color.FromRgb(20, 184, 166)),
                ToolTip = $"{s.TokPerSec:F1} tok/s · TTFT {s.TtftMs:F0} ms · GPU {s.GpuTempC:F0}°C"
            };
            Canvas.SetLeft(bar, i * (barW + gap));
            Canvas.SetTop(bar, canvasH - h);
            TelemetrySparklineCanvas.Children.Add(bar);
        }

        var last = _sparklineHistory[^1];
        SparklineCaption.Text = $"SPARKLINE ({_sparklineHistory.Count} runs) · Last: {last.TokPerSec:F1} tok/s · TTFT {last.TtftMs:F0}ms · GPU {last.GpuTempC:F0}°C";
    }

    private RoutingOptions BuildRoutingOptions()
    {
        string ep = (ProviderCombo.SelectedItem as ComboBoxItem)?.Content?.ToString() ?? "Auto";
        string tier = (ModelTierCombo.SelectedItem as ComboBoxItem)?.Tag?.ToString() ?? "Auto";
        bool strictLocal = StrictLocalCheck.IsChecked == true;
        string url = CloudUrlBox.Text.Trim();
        string key = CloudKeyBox.Password.Trim();

        return new RoutingOptions(
            StrictLocalOnly: strictLocal,
            AllowCloudEscalation: !strictLocal && !string.IsNullOrEmpty(url) && !string.IsNullOrEmpty(key),
            CloudEndpointUrl: string.IsNullOrEmpty(url) ? null : url,
            CloudApiKey: string.IsNullOrEmpty(key) ? null : key,
            PreferredProvider: ep,
            ModelTier: tier,
            SimulatedBatteryPercent: SimBatteryCheck.IsChecked == true ? (int)SimBatterySlider.Value : null,
            SimulatedOnAc: SimBatteryCheck.IsChecked == true ? false : null,
            SimulatedOffline: SimOfflineCheck.IsChecked == true ? true : null,
            SimulatedAvailableRamMb: SimLowRamCheck.IsChecked == true ? 1024 : null,
            SimulatedAvailableVramMb: SimLowVramCheck.IsChecked == true ? 1200 : null,
            SimulatedGpuTempCelsius: SimThermalCheck.IsChecked == true ? 85.0 : null);
    }

    private InputModality DetermineModality()
    {
        int active = 0;
        if (!string.IsNullOrEmpty(_attachedVoiceTranscript)) active++;
        if (!string.IsNullOrEmpty(_attachedSnipOcr) || _attachedVisionTensor != null) active++;
        if (_attachedInkGray != null) active++;
        if (active > 1) return InputModality.Multimodal;
        if (!string.IsNullOrEmpty(_attachedVoiceTranscript)) return InputModality.Voice;
        if (_attachedVisionTensor != null) return InputModality.ScreenSnip;
        if (_attachedInkGray != null) return InputModality.InkSketch;
        return InputModality.Text;
    }

    // --- Voice Recording + Live Waveform + Silero VAD Auto-Stop + Local Whisper ---

    private async void VoiceBtn_Click(object sender, RoutedEventArgs e)
    {
        if (!_audio.IsRecording)
        {
            if (!_audio.HasMicrophone())
            {
                MetricsFooterText.Text = "No microphone device detected.";
                ResponseCard.Visibility = Visibility.Visible;
                return;
            }
            if (_audio.StartRecording(maxSeconds: 20))
            {
                VoiceBtnLabel.Text = "Stop Mic";
                VoiceBtn.Background = new SolidColorBrush(System.Windows.Media.Color.FromRgb(127, 29, 29));
                VoiceMeterPanel.Visibility = Visibility.Visible;
                VoiceLevelBar.Value = 0;
                _voiceHeardSpeech = false;
                _lastSpeechUtc = DateTime.UtcNow;

                _voiceTimer = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(120) };
                _voiceTimer.Tick += VoiceTimer_Tick;
                _voiceTimer.Start();
            }
        }
        else
        {
            await StopVoiceAndTranscribeAsync();
        }
    }

    private async void VoiceTimer_Tick(object? sender, EventArgs e)
    {
        if (!_audio.IsRecording) return;
        var (rms, tail512) = _audio.SampleLiveTail();
        VoiceLevelBar.Value = Math.Clamp(rms * 550.0, 2, 100);

        bool speechNow = rms > 0.018 || _vadSpeechDetected;
        _vadSpeechDetected = false;
        if (!speechNow && !_vadCheckBusy && _localPipeline?.SileroVad.IsAvailable == true && tail512.Length == 512)
        {
            _vadCheckBusy = true;
            var vadEngine = _localPipeline.SileroVad;
            _ = Task.Run(() =>
            {
                try
                {
                    if (vadEngine.EvaluateSingleWindow512(tail512) > 0.55)
                        _vadSpeechDetected = true;
                }
                catch { }
                finally { _vadCheckBusy = false; }
            });
        }

        if (speechNow)
        {
            _voiceHeardSpeech = true;
            _lastSpeechUtc = DateTime.UtcNow;
            if (!_rollingTranscribeBusy && (DateTime.UtcNow - _lastRollingTranscribeUtc).TotalMilliseconds >= 1800)
            {
                _lastRollingTranscribeUtc = DateTime.UtcNow;
                var snap = _audio.SnapshotRecordedPcmSoFar();
                if (snap.Length >= AudioCaptureService.SampleRate && _localPipeline?.Whisper.IsLoaded == true)
                {
                    _rollingTranscribeBusy = true;
                    var whisper = _localPipeline.Whisper;
                    _ = Task.Run(async () =>
                    {
                        try
                        {
                            var (partial, _, _) = await whisper.TranscribeAsync(snap, "auto");
                            if (!string.IsNullOrWhiteSpace(partial) && _audio.IsRecording)
                                _ = Dispatcher.BeginInvoke(DispatcherPriority.Background, () =>
                                    VoiceStatusLabel.Text = $"Live: \"{(partial.Length > 48 ? "…" + partial[^48..] : partial)}\"");
                        }
                        catch { }
                        finally { _rollingTranscribeBusy = false; }
                    });
                }
                else
                {
                    VoiceStatusLabel.Text = $"Speech detected ({_audio.ElapsedSeconds:F1}s)...";
                }
            }
        }
        else if (_voiceHeardSpeech && AutoVadCheck.IsChecked == true &&
                 (DateTime.UtcNow - _lastSpeechUtc).TotalMilliseconds >= 1400)
        {
            await StopVoiceAndTranscribeAsync();
        }
    }

    private async Task StopVoiceAndTranscribeAsync()
    {
        _voiceTimer?.Stop();
        _voiceTimer = null;
        VoiceMeterPanel.Visibility = Visibility.Collapsed;
        VoiceBtnLabel.Text = "Transcribing...";
        VoiceBtn.IsEnabled = false;

        try
        {
            var (pcm, mel, rms) = _audio.StopRecording();
            _attachedAudioMel = mel;

            double sileroPeak = 0;
            string text = string.Empty;
            string lang = "auto";
            double ms = 0;

            if (_localPipeline?.SileroVad.IsAvailable == true)
            {
                var vad = _localPipeline.SileroVad;
                (sileroPeak, _, _) = await Task.Run(() => vad.AnalyzeAudio(pcm));
            }

            (string Text, string Language, double LatencyMs)? daemonRes = null;
            try { daemonRes = await _pipeClient.TryTranscribeAsync(pcm, 300); } catch { }
            if (daemonRes.HasValue)
            {
                (text, lang, ms) = daemonRes.Value;
            }
            else
            {
                var pipeline = await GetLocalPipelineAsync();
                if (sileroPeak == 0 && pipeline.SileroVad.IsAvailable)
                    (sileroPeak, _, _) = await Task.Run(() => pipeline.SileroVad.AnalyzeAudio(pcm));
                (text, lang, ms) = await pipeline.Whisper.TranscribeAsync(pcm, "auto");
            }

            ResponseCard.Visibility = Visibility.Visible;
            if (!string.IsNullOrWhiteSpace(text))
            {
                _attachedVoiceTranscript = text;
                PromptBox.Text = string.IsNullOrWhiteSpace(PromptBox.Text) ? text : $"{PromptBox.Text} {text}";
                PromptBox.CaretIndex = PromptBox.Text.Length;
                MetricsFooterText.Text = $"Whisper ({lang}) in {ms:F0} ms · Silero VAD peak={sileroPeak:F2} · RMS={rms:F3}";
            }
            else
            {
                MetricsFooterText.Text = $"No speech transcribed (Silero VAD peak={sileroPeak:F2}).";
            }
        }
        catch (Exception ex)
        {
            MetricsFooterText.Text = $"Voice transcription error: {ex.Message}";
        }
        finally
        {
            VoiceBtnLabel.Text = "Voice";
            VoiceBtn.ClearValue(BackgroundProperty);
            VoiceBtn.IsEnabled = true;
        }
    }

    // --- Interactive Screen Snip + Windows 11 Built-in OCR + CLIP ViT-B/32 Vision ---

    private void SnipBtn_Click(object sender, RoutedEventArgs e) => TriggerScreenSnip();

    public async void TriggerScreenSnip()
    {
        Hide();
        await Task.Delay(140);

        var overlay = new SnipOverlayWindow();
        bool? ok = overlay.ShowDialog();

        Show();
        Activate();

        if (ok != true || overlay.SelectedPhysicalRect == null) return;

        try
        {
            var (png, tensor, summary) = _screenCapture.CaptureRegion(overlay.SelectedPhysicalRect.Value);
            var (ocrText, ocrLang) = await _ocr.ExtractTextAsync(png);

            _attachedVisionTensor = tensor;
            _attachedSnipOcr = ocrText;

            string clipTag = "Visual";
            var pipeline = _localPipeline ?? (await _pipeClient.TryGetHealthAsync(200) == null ? await GetLocalPipelineAsync() : null);
            if (pipeline?.ClipVision.IsAvailable == true)
            {
                var (matches, _, _) = await Task.Run(() => pipeline.ClipVision.AnalyzeImage(tensor, topK: 1));
                if (matches.Count > 0) clipTag = $"CLIP: {matches[0].Id} ({matches[0].Score:P0})";
            }

            SnipPill.Visibility = Visibility.Visible;
            SnipPillText.Text = string.IsNullOrWhiteSpace(ocrText)
                ? $"✂ {summary} · {clipTag}"
                : $"✂ {summary} · OCR {ocrText.Length}ch ({ocrLang}) · {clipTag}";

            PromptBox.Focus();
        }
        catch (Exception ex)
        {
            MetricsFooterText.Text = $"Screen snip failed: {ex.Message}";
            ResponseCard.Visibility = Visibility.Visible;
        }
    }

    // --- Pen / Ink Scratchpad + Ink CNN + CLIP ViT-B/32 Visual Semantics ---

    private void SketchBtn_Click(object sender, RoutedEventArgs e)
    {
        InkDrawer.Visibility = InkDrawer.Visibility == Visibility.Visible ? Visibility.Collapsed : Visibility.Visible;
    }

    private async void ClassifyInk_Click(object sender, RoutedEventArgs e)
    {
        if (SketchCanvas.Strokes.Count == 0)
        {
            InkGestureStatus.Text = "Draw something first";
            return;
        }
        (_attachedInkGray, _attachedInkRgb) = RasterizeInkCanvas();
        var inkGray = _attachedInkGray;
        var inkRgb = _attachedInkRgb;
        var pipeline = await GetLocalPipelineAsync();
        var (gesture, conf, ms, clipSummary) = await Task.Run(() =>
        {
            var (g, c, gMs, _) = pipeline.Helpers.ClassifyInkGesture(inkGray, preferDirectMl: false);
            string clip = string.Empty;
            if (pipeline.ClipVision.IsAvailable)
            {
                var (matches, clipMs, _) = pipeline.ClipVision.AnalyzeImage(inkRgb, topK: 1);
                if (matches.Count > 0)
                    clip = $" | CLIP: {matches[0].Id} ({matches[0].Score:P0}, {clipMs:F0}ms)";
            }
            return (g, c, gMs, clip);
        });

        InkGestureStatus.Text = $"CNN: {gesture} ({conf:P0}, {ms:F1}ms){clipSummary}";
    }

    private void ClearInk_Click(object sender, RoutedEventArgs e)
    {
        SketchCanvas.Strokes.Clear();
        _attachedInkGray = null;
        _attachedInkRgb = null;
        InkGestureStatus.Text = string.Empty;
    }

    private (float[] Gray64x64, float[] Rgb224x224) RasterizeInkCanvas()
    {
        int w = Math.Max(64, (int)SketchCanvas.ActualWidth);
        int h = Math.Max(64, (int)SketchCanvas.ActualHeight);
        var rtb = new RenderTargetBitmap(w, h, 96, 96, PixelFormats.Pbgra32);
        rtb.Render(SketchCanvas);

        // 64x64 grayscale for fast Ink CNN
        var scaled64 = new TransformedBitmap(rtb, new ScaleTransform(64.0 / w, 64.0 / h));
        byte[] px64 = new byte[64 * 64 * 4];
        scaled64.CopyPixels(px64, 64 * 4, 0);
        var gray = new float[64 * 64];
        for (int i = 0; i < 64 * 64; i++)
        {
            byte a = px64[i * 4 + 3];
            gray[i] = a > 10 ? Math.Clamp((px64[i * 4] + px64[i * 4 + 1] + px64[i * 4 + 2]) / (3f * 255f), 0f, 1f) : 0f;
        }

        // 224x224 raw [0, 1] RGB NCHW (each vision model applies its own normalization)
        var scaled224 = new TransformedBitmap(rtb, new ScaleTransform(224.0 / w, 224.0 / h));
        byte[] px224 = new byte[224 * 224 * 4];
        scaled224.CopyPixels(px224, 224 * 4, 0);
        var rgb = new float[3 * 224 * 224];
        const int plane = 224 * 224;
        for (int i = 0; i < plane; i++)
        {
            bool ink = px224[i * 4 + 3] > 10;
            rgb[i] = ink ? 0.08f : 0.96f;
            rgb[plane + i] = ink ? 0.12f : 0.96f;
            rgb[2 * plane + i] = ink ? 0.18f : 0.96f;
        }

        return (gray, rgb);
    }

    // --- UI Helpers, Cancel Propagation, Multi-turn, Settings & History ---

    private void SetBusy(bool busy)
    {
        AskBtn.Visibility = busy ? Visibility.Collapsed : Visibility.Visible;
        StopBtn.Visibility = busy ? Visibility.Visible : Visibility.Collapsed;
    }

    private async void StopBtn_Click(object sender, RoutedEventArgs e)
    {
        _generationCts?.Cancel();
        if (!string.IsNullOrEmpty(_activeRequestId))
            await _pipeClient.TryCancelRequestAsync(_activeRequestId);
    }

    private void NewChat_Click(object sender, RoutedEventArgs e)
    {
        _threadHistory.Clear();
        _currentThreadId = Guid.NewGuid().ToString("N")[..10];
        _localPipeline?.Slm.ResetKvCache();
        UpdateThreadBadge();
        QuickActionsPanel.Children.Clear();
        QuickActionsPanel.Visibility = Visibility.Collapsed;
        ResponseCard.Visibility = Visibility.Collapsed;
        StreamingBox.Text = string.Empty;
        _latestRawAnswer = string.Empty;
        PromptBox.Focus();
    }

    private void PopulateQuickActions(string answer, string? prompt)
    {
        QuickActionsPanel.Children.Clear();
        var actions = QuickActionEngine.DetectActions(answer, prompt);
        if (actions.Count == 0)
        {
            QuickActionsPanel.Visibility = Visibility.Collapsed;
            return;
        }

        QuickActionsPanel.Children.Add(new TextBlock
        {
            Text = "Approve Action:",
            Foreground = new SolidColorBrush(System.Windows.Media.Color.FromRgb(156, 163, 175)),
            FontSize = 11,
            VerticalAlignment = VerticalAlignment.Center,
            Margin = new Thickness(0, 0, 8, 0)
        });

        foreach (var act in actions)
        {
            var btn = new System.Windows.Controls.Button
            {
                Content = $"✓ {act.Label}",
                Style = (Style)FindResource("PillButton"),
                Padding = new Thickness(9, 3, 9, 3),
                FontSize = 11,
                ToolTip = act.PreviewDescription
            };
            btn.Click += (_, _) =>
            {
                try
                {
                    string saved = QuickActionEngine.ExecuteApprovedAction(act);
                    MetricsFooterText.Text = $"Executed approved action → {saved}";
                    btn.Content = "Done ✓";
                }
                catch (Exception ex)
                {
                    MetricsFooterText.Text = $"Action failed: {ex.Message}";
                }
            };
            QuickActionsPanel.Children.Add(btn);
        }
        QuickActionsPanel.Visibility = Visibility.Visible;
    }

    // --- Private Local Meeting Copilot & Drag-and-Drop Document RAG ---

    private void MeetingBtn_Click(object sender, RoutedEventArgs e)
    {
        var win = new MeetingCopilotWindow(_pipeClient, GetLocalPipelineAsync, () => _localPipeline) { Owner = this };
        win.Show();
    }

    private async void DocsBtn_Click(object sender, RoutedEventArgs e)
    {
        var pipeline = await GetLocalPipelineAsync();
        var win = new KnowledgeBaseWindow(pipeline.Rag) { Owner = this };
        win.ShowDialog();
        UpdateRagPill(pipeline.Rag);
    }

    private void SlashStudio_Click(object sender, RoutedEventArgs e)
    {
        var win = new SlashCommandStudioWindow(_slashCommands) { Owner = this };
        win.ShowDialog();
    }

    private async void Window_Drop(object sender, System.Windows.DragEventArgs e)
    {
        if (e.Data.GetDataPresent(System.Windows.DataFormats.FileDrop) &&
            e.Data.GetData(System.Windows.DataFormats.FileDrop) is string[] paths && paths.Length > 0)
        {
            await IngestRagFilesAsync(paths);
        }
    }

    private async Task IngestRagFilesAsync(string[] paths)
    {
        ResponseCard.Visibility = Visibility.Visible;
        MetricsFooterText.Text = "Indexing local documents with Multilingual E5-Small ONNX...";
        try
        {
            var pipeline = await GetLocalPipelineAsync();
            var (files, skipped, chunks, ms) = await Task.Run(() => pipeline.Rag.IngestPathsDetailed(paths));
            UpdateRagPill(pipeline.Rag);
            MetricsFooterText.Text = $"[{pipeline.Rag.BackendName}] Indexed {files} file(s) ({skipped} unchanged skipped), {chunks} chunks in {ms:F0} ms.";
        }
        catch (Exception ex)
        {
            MetricsFooterText.Text = $"RAG ingestion error: {ex.Message}";
        }
    }

    private void UpdateRagPill(LocalRagEngine rag)
    {
        try
        {
            int chunks = rag.IndexedChunkCount;
            RagPill.Visibility = chunks > 0 ? Visibility.Visible : Visibility.Collapsed;
            if (chunks > 0) RagPillText.Text = $"RAG: {rag.IndexedFiles.Count} doc(s) · {chunks} chunks";
        }
        catch (VectorStoreException ex)
        {
            RagPill.Visibility = Visibility.Visible;
            RagPillText.Text = $"RAG unavailable: {ex.Message}";
        }
    }

    private async void ClearRagPill_Click(object sender, RoutedEventArgs e)
    {
        var pipeline = await GetLocalPipelineAsync();
        try { await Task.Run(pipeline.Rag.Clear); }
        catch (VectorStoreException ex) { MetricsFooterText.Text = $"Could not clear the knowledge base: {ex.Message}"; }
        UpdateRagPill(pipeline.Rag);
    }

    private void HistoryToggle_Click(object sender, RoutedEventArgs e)
    {
        HistoryDrawer.Visibility = HistoryDrawer.Visibility == Visibility.Visible ? Visibility.Collapsed : Visibility.Visible;
        if (HistoryDrawer.Visibility == Visibility.Visible) RefreshHistoryList();
    }

    private void HistoryList_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        int idx = HistoryList.SelectedIndex;
        if (idx < 0 || idx >= _savedHistory.Count) return;
        var item = _savedHistory[idx];
        PromptBox.Text = item.Prompt;
        _latestRawAnswer = item.Answer;
        ResponseCard.Visibility = Visibility.Visible;
        RenderMarkdownAnswer(item.Answer);
        MetricsFooterText.Text = $"Restored from history · {item.ModelId} ({item.TokensPerSecond:F1} tok/s)";
        HistoryDrawer.Visibility = Visibility.Collapsed;
    }

    private void CopyAnswer_Click(object sender, RoutedEventArgs e)
    {
        string text = string.IsNullOrEmpty(_latestRawAnswer) ? StreamingBox.Text : _latestRawAnswer;
        if (!string.IsNullOrEmpty(text))
        {
            System.Windows.Clipboard.SetText(text);
            MetricsFooterText.Text = "Copied full answer to clipboard.";
        }
    }

    private void PasteAnswer_Click(object sender, RoutedEventArgs e)
    {
        string text = string.IsNullOrEmpty(_latestRawAnswer) ? StreamingBox.Text : _latestRawAnswer;
        if (string.IsNullOrEmpty(text)) return;
        System.Windows.Clipboard.SetText(text);
        Hide();
        _hotkey.PasteIntoWindow(_previousForegroundHwnd);
    }

    private void RefreshHardwareUi()
    {
        var hw = _hardware.Sample();
        string vramInfo = hw.VramBudgetMb > 0
            ? $"{hw.AvailableVramMb:F0} MB free / {hw.VramBudgetMb:F0} MB budget"
            : $"{hw.DedicatedVramMb:F0} MB dedicated";
        string thermInfo = hw.GpuTempCelsius > 0
            ? $" · {hw.GpuTempCelsius:F0}°C · {hw.GpuPowerWatts:F1}W · {hw.GpuUtilizationPct}% util"
            : string.Empty;
        string eps = hw.SupportedExecutionProviders is { Count: > 0 } ? string.Join(" → ", hw.SupportedExecutionProviders) : "CPU";
        string fsState = hw.IsFullscreenAppActive ? $"Fullscreen ({hw.FullscreenStateLabel})" : (hw.FullscreenStateLabel ?? "Desktop");
        string vecBackend = _localPipeline?.Rag.BackendName ?? "Epzero C++20 (lazy-init)";
        HardwareSummaryText.Text =
            $"GPU: {hw.GpuName}{thermInfo}\n" +
            $"Live DXGI VRAM: {vramInfo} | Display: {fsState}\n" +
            $"EPs: {eps} | Vector DB: {vecBackend}\n" +
            $"CPU: {hw.LogicalCores} threads ({hw.CpuArch}) | Free RAM: {hw.AvailableRamMb / 1024.0:F1} / {hw.TotalRamMb / 1024.0:F1} GB | {(hw.IsOnAcPower ? "AC" : $"Bat {hw.BatteryPercent}%")}";
    }

    private void RefreshTelemetry_Click(object sender, RoutedEventArgs e) => RefreshHardwareUi();

    private async void ModelManager_Click(object sender, RoutedEventArgs e)
    {
        var pipeline = await GetLocalPipelineAsync();
        var win = new ModelManagerWindow(pipeline.Catalog) { Owner = this };
        win.ShowDialog();
    }

    private void HotkeyCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_initializingUi) return;
        SaveCurrentSettings();
        var handle = new WindowInteropHelper(this).Handle;
        ApplySelectedHotkey(handle);
    }

    private async void ExportDiagnostics_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            MetricsFooterText.Text = "Exporting privacy-safe diagnostics bundle...";
            ResponseCard.Visibility = Visibility.Visible;
            var pipeline = await GetLocalPipelineAsync();
            string outPath = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
                $"kairo-diagnostics-{DateTime.Now:yyyyMMdd-HHmmss}.zip");
            string zip = await Task.Run(() =>
            {
                var hw = _hardware.Sample();
                var checks = pipeline.Catalog.VerifyAll(false);
                return pipeline.Telemetry.ExportDiagnosticBundle(outPath, hw, checks);
            });
            MetricsFooterText.Text = $"Exported privacy-safe diagnostics bundle: {Path.GetFileName(zip)}";
        }
        catch (Exception ex)
        {
            MetricsFooterText.Text = $"Diagnostics export failed: {ex.Message}";
        }
    }

    private void InspectorToggle_Click(object sender, RoutedEventArgs e)
    {
        InspectorDrawer.Visibility = InspectorDrawer.Visibility == Visibility.Visible ? Visibility.Collapsed : Visibility.Visible;
        if (InspectorDrawer.Visibility == Visibility.Visible) RefreshHardwareUi();
    }

    private void StartupCheck_Click(object sender, RoutedEventArgs e)
    {
        string? exe = Environment.ProcessPath;
        if (!string.IsNullOrEmpty(exe))
            StartupRegistrationService.SetEnabled(StartupCheck.IsChecked == true, exe);
        SaveCurrentSettings();
    }

    private void SettingsChanged_Click(object sender, RoutedEventArgs e) => SaveCurrentSettings();
    private void ModelTierCombo_SelectionChanged(object sender, SelectionChangedEventArgs e) => SaveCurrentSettings();
    private void ProviderCombo_SelectionChanged(object sender, SelectionChangedEventArgs e) => SaveCurrentSettings();
    private void CloudUrlBox_LostFocus(object sender, RoutedEventArgs e) => SaveCurrentSettings();

    private void SimBatterySlider_ValueChanged(object sender, RoutedPropertyChangedEventArgs<double> e)
    {
        if (SimBatteryLabel != null) SimBatteryLabel.Text = $"Battery: {(int)e.NewValue}%";
    }

    private void ClearSelectionPill_Click(object sender, RoutedEventArgs e)
    {
        _includeSelectedText = false;
        SelectionPill.Visibility = Visibility.Collapsed;
    }

    private void ClipboardIncludeCheck_Click(object sender, RoutedEventArgs e)
    {
        _includeClipboard = ClipboardIncludeCheck.IsChecked == true;
        UpdateContextPills();
    }

    private void ResponseContent_PreviewMouseWheel(object sender, MouseWheelEventArgs e)
    {
        if (ResponseScroller == null || ResponseScroller.ScrollableHeight <= 0) return;
        double target = Math.Clamp(
            ResponseScroller.VerticalOffset - (e.Delta * 0.65),
            0,
            ResponseScroller.ScrollableHeight);
        ResponseScroller.ScrollToVerticalOffset(target);
        e.Handled = true;
    }

    private void ClearClipboardPill_Click(object sender, RoutedEventArgs e)
    {
        _includeClipboard = false;
        ClipboardPill.Visibility = Visibility.Collapsed;
    }

    private void ClearSnipPill_Click(object sender, RoutedEventArgs e)
    {
        _attachedSnipOcr = null;
        _attachedVisionTensor = null;
        SnipPill.Visibility = Visibility.Collapsed;
    }

    private static void SelectComboByTag(System.Windows.Controls.ComboBox cb, string tag)
    {
        for (int i = 0; i < cb.Items.Count; i++)
        {
            if (cb.Items[i] is ComboBoxItem item && string.Equals(item.Tag?.ToString(), tag, StringComparison.OrdinalIgnoreCase))
            {
                cb.SelectedIndex = i;
                return;
            }
        }
    }

    private static void SelectComboByContent(System.Windows.Controls.ComboBox cb, string text)
    {
        for (int i = 0; i < cb.Items.Count; i++)
        {
            if (cb.Items[i] is ComboBoxItem item && string.Equals(item.Content?.ToString(), text, StringComparison.OrdinalIgnoreCase))
            {
                cb.SelectedIndex = i;
                return;
            }
        }
    }

    private void Header_MouseLeftButtonDown(object sender, MouseButtonEventArgs e)
    {
        if (e.LeftButton == MouseButtonState.Pressed) DragMove();
    }

    private void PromptBox_PreviewKeyDown(object sender, System.Windows.Input.KeyEventArgs e)
    {
        if (SlashPopup.Visibility == Visibility.Visible)
        {
            if (e.Key == Key.Down)
            {
                e.Handled = true;
                if (SlashCommandList.SelectedIndex < SlashCommandList.Items.Count - 1) SlashCommandList.SelectedIndex++;
                return;
            }
            if (e.Key == Key.Up)
            {
                e.Handled = true;
                if (SlashCommandList.SelectedIndex > 0) SlashCommandList.SelectedIndex--;
                return;
            }
            if (e.Key == Key.Tab || e.Key == Key.Enter)
            {
                e.Handled = true;
                CommitSelectedSlashCommand();
                return;
            }
        }

        if (e.Key == Key.Enter && Keyboard.Modifiers == ModifierKeys.None)
        {
            e.Handled = true;
            _ = RunPromptAsync(null);
        }
    }

    private void Window_PreviewKeyDown(object sender, System.Windows.Input.KeyEventArgs e)
    {
        if (e.Key == Key.Escape)
        {
            e.Handled = true;
            Hide();
        }
    }

    private void HideButton_Click(object sender, RoutedEventArgs e) => Hide();

    private void ExitButton_Click(object sender, RoutedEventArgs e)
    {
        if (System.Windows.Application.Current is App app) app.ExitApp();
        else Close();
    }

    protected override void OnClosing(System.ComponentModel.CancelEventArgs e)
    {
        if (!_isClosingForExit)
        {
            e.Cancel = true;
            Hide();
        }
        base.OnClosing(e);
    }

    public void CleanupAndClose()
    {
        _isClosingForExit = true;
        _voiceTimer?.Stop();
        try { _generationCts?.Cancel(); } catch { }
        try { _generationCts?.Dispose(); } catch { }
        _generationCts = null;
        _hotkey.Dispose();
        _audio.Dispose();
        _localPipeline?.Dispose();
        Close();
    }
}
