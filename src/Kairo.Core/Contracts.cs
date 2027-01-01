using System.Text.Json.Serialization;

namespace Kairo.Core;

public enum InputModality
{
    Text = 0,
    Voice = 1,
    ScreenSnip = 2,
    InkSketch = 3,
    Multimodal = 4
}

public enum ExecutionTarget
{
    LocalDirectMlGpu = 0,
    LocalCpuInt8 = 1,
    LocalCpuFp32 = 2,
    HybridCloud = 3,
    OfflineFallback = 4
}

public enum SensitivityTier
{
    Public = 0,
    Private = 1,
    SensitivePii = 2
}

public enum PowerProfile
{
    AcPerformance = 0,
    BatteryBalanced = 1,
    BatterySaver = 2
}

public sealed record ChatTurn(string Role, string Content);

public sealed record ActiveAppContext(
    string ProcessName,
    string WindowTitle,
    string Category,
    string? ClipboardText,
    DateTimeOffset CapturedAtUtc,
    string? SelectedText = null);

public sealed record HardwareSnapshot(
    string OsVersion,
    string CpuArch,
    int LogicalCores,
    double TotalRamMb,
    double AvailableRamMb,
    string GpuName,
    uint GpuVendorId,
    double DedicatedVramMb,
    bool DirectMlAvailable,
    bool NpuAvailable,
    bool IsOnAcPower,
    int BatteryPercent,
    bool BatterySaverEnabled,
    bool NetworkOnline,
    double ProcessWorkingSetMb,
    DateTimeOffset SampledAtUtc,
    double VramBudgetMb = 0,
    double CurrentVramUsageMb = 0,
    double AvailableVramMb = 0,
    double GpuTempCelsius = 0,
    double GpuPowerWatts = 0,
    int GpuUtilizationPct = 0,
    IReadOnlyList<string>? SupportedExecutionProviders = null,
    bool IsFullscreenAppActive = false,
    string? FullscreenStateLabel = null);

public sealed record RoutingOptions(
    bool StrictLocalOnly = true,
    bool AllowCloudEscalation = false,
    string? CloudEndpointUrl = null,
    string? CloudApiKey = null,
    string? CloudModelName = null,
    string PreferredProvider = "Auto", // Auto | DirectML | CPU_INT8 | CPU_FP32
    string ModelTier = "Auto",         // Auto | Fast (Qwen2.5-1.5B) | Smart (Qwen3-4B) | Phi4 (Phi-4-mini)
    int? SimulatedBatteryPercent = null,
    bool? SimulatedOnAc = null,
    bool? SimulatedOffline = null,
    double? SimulatedAvailableRamMb = null,
    bool? SimulateGpuUnavailable = null,
    double? SimulatedAvailableVramMb = null,
    double? SimulatedGpuTempCelsius = null,
    string? CurrentlyLoadedModelId = null);

public sealed record PrivacyReport(
    SensitivityTier Tier,
    IReadOnlyList<string> DetectedPatterns,
    string RedactedPrompt,
    bool CloudPermitted,
    string Summary,
    bool PromptInjectionFlagged = false,
    IReadOnlyList<string>? NerEntities = null);

public sealed record RoutingReceipt(
    ExecutionTarget Target,
    string ExecutionProvider,
    string Precision,
    string PrimaryModelId,
    IReadOnlyList<string> FallbackChain,
    IReadOnlyList<string> Reasons,
    PowerProfile PowerMode,
    bool FallbackTriggered,
    string? FallbackNote);

public sealed record KairoRequest(
    string RequestId,
    string Prompt,
    string? ActionPreset = null,
    InputModality Modality = InputModality.Text,
    ActiveAppContext? AppContext = null,
    string? VoiceTranscript = null,
    float[]? AudioMelSpec40x48 = null,
    string? ScreenOcrText = null,
    float[]? VisionRgb224x224 = null,
    float[]? InkGray64x64 = null,
    RoutingOptions? Options = null,
    int MaxTokens = 384,
    IReadOnlyList<ChatTurn>? ConversationHistory = null,
    float[]? InkRgb224x224 = null,
    string? ThreadId = null,
    string? CustomSystemPrompt = null,
    bool UseLocalRag = false);

public sealed record InferenceMetrics(
    string ActualProvider,
    string ModelId,
    double HelperInferenceMs,
    double TimeToFirstTokenMs,
    double TotalLatencyMs,
    int GeneratedTokens,
    double TokensPerSecond,
    double WorkingSetMb,
    bool UsedCloud,
    bool KvCacheHit = false);

public sealed record KairoResponse(
    string RequestId,
    string Answer,
    string PredictedIntent,
    double IntentConfidence,
    double ComplexityScore,
    string? DetectedInkGesture,
    double? InkConfidence,
    string? AudioVadClass,
    double? VadProbability,
    string? VisionTag,
    double? VisionConfidence,
    PrivacyReport Privacy,
    RoutingReceipt Routing,
    InferenceMetrics Metrics,
    DateTimeOffset CompletedAtUtc,
    IReadOnlyList<string>? VisualDescriptions = null,
    string? VisualCaption = null,
    IReadOnlyList<string>? RagCitations = null,
    string? RagNote = null,
    string? ModelWarning = null);

public sealed class ModelManifest
{
    [JsonPropertyName("schema_version")] public string SchemaVersion { get; set; } = "1.0.0";
    [JsonPropertyName("catalog_version")] public string CatalogVersion { get; set; } = "1.0.0";
    [JsonPropertyName("generated_utc")] public string GeneratedUtc { get; set; } = string.Empty;
    [JsonPropertyName("vocab_file")] public string VocabFile { get; set; } = string.Empty;
    [JsonPropertyName("vocab_sha256")] public string VocabSha256 { get; set; } = string.Empty;
    [JsonPropertyName("labels_file")] public string LabelsFile { get; set; } = string.Empty;
    [JsonPropertyName("labels_sha256")] public string LabelsSha256 { get; set; } = string.Empty;
    [JsonPropertyName("models")] public List<ModelEntry> Models { get; set; } = new();
}

public sealed class ModelEntry
{
    [JsonPropertyName("id")] public string Id { get; set; } = string.Empty;
    [JsonPropertyName("family")] public string Family { get; set; } = string.Empty;
    [JsonPropertyName("version")] public string Version { get; set; } = "1.0.0";
    [JsonPropertyName("precision")] public string Precision { get; set; } = "FP32";
    [JsonPropertyName("file")] public string File { get; set; } = string.Empty;
    [JsonPropertyName("directory")] public string? Directory { get; set; }
    [JsonPropertyName("sha256")] public string Sha256 { get; set; } = string.Empty;
    [JsonPropertyName("weights_sha256")] public string? WeightsSha256 { get; set; }
    [JsonPropertyName("size_bytes")] public long SizeBytes { get; set; }
    [JsonPropertyName("preferred_ep")] public string PreferredEp { get; set; } = "CPU";
    [JsonPropertyName("fallback_model_id")] public string? FallbackModelId { get; set; }
    [JsonPropertyName("slo_p95_latency_ms")] public double SloP95LatencyMs { get; set; } = 50.0;
    [JsonPropertyName("slo_max_ram_mb")] public double SloMaxRamMb { get; set; } = 256.0;
    [JsonPropertyName("target_arch")] public List<string>? TargetArch { get; set; }
}

public sealed record ModelCheckResult(
    string ModelId,
    string Path,
    bool Exists,
    bool HashValid,
    long SizeBytes,
    string ExpectedHash,
    string ActualHash);

public sealed record IpcEnvelope(
    string Method,
    string RequestId,
    string? PayloadJson = null);

public sealed record IpcReply(
    string RequestId,
    bool Ok,
    string? PayloadJson = null,
    string? Error = null);

public sealed record RagSourceInfo(
    string SourceFile,
    string SourcePath,
    string SourceType,
    string Sha256,
    int ChunkCount,
    string IndexedUtc);

public sealed record VectorStoreHealth(
    string Backend,
    bool IsEpzeroActive,
    string Version,
    string SimdLevel,
    string Machine,
    bool IsDurable,
    int ChunkCount,
    int SourceCount,
    string Advice,
    string StorageProtection = "Unavailable");

public sealed record DaemonStatus(
    string Version,
    string CatalogVersion,
    DateTimeOffset StartedAtUtc,
    long RequestsServed,
    bool LocalLlmLoaded,
    string LocalLlmProvider,
    bool WhisperLoaded,
    int LoadedOnnxSessions,
    HardwareSnapshot Hardware,
    string? VectorStoreBackend = null,
    string? LastVramReclaimNote = null);
