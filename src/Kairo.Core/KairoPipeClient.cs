using System.IO.Pipes;
using System.Text;
using System.Text.Json;

namespace Kairo.Core;

/// <summary>
/// Lightweight Named Pipe JSON-RPC client for communicating with Kairo.Daemon (\\.\pipe\Kairo.AI.v1).
/// Supports streaming token callbacks for instant UI responsiveness.
/// </summary>
public sealed class KairoPipeClient
{
    // CurrentUserOnly makes Connect fail unless this Windows user owns the pipe, so prompts are never
    // sent to a pipe that another account created under Kairo's name.
    private const PipeOptions ClientOptions = PipeOptions.Asynchronous | PipeOptions.CurrentUserOnly;

    public string PipeName { get; }

    public KairoPipeClient(string pipeName = "Kairo.AI.v1")
    {
        PipeName = pipeName;
    }

    public async Task<DaemonStatus?> TryGetHealthAsync(int timeoutMs = 400, CancellationToken ct = default)
    {
        try
        {
            var reply = await SendSingleAsync(new IpcEnvelope("health", Guid.NewGuid().ToString("N")), timeoutMs, ct);
            if (reply is { Ok: true, PayloadJson: not null })
                return JsonSerializer.Deserialize<DaemonStatus>(reply.PayloadJson);
        }
        catch { }
        return null;
    }

    public async Task<KairoResponse?> InferStreamingAsync(
        KairoRequest request,
        Action<string>? onToken = null,
        int connectTimeoutMs = 600,
        CancellationToken ct = default)
    {
        using var pipe = new NamedPipeClientStream(".", PipeName, PipeDirection.InOut, ClientOptions);
        await pipe.ConnectAsync(connectTimeoutMs, ct);

        using var writer = new StreamWriter(pipe, new UTF8Encoding(false), leaveOpen: true) { AutoFlush = true };
        using var reader = new StreamReader(pipe, Encoding.UTF8, leaveOpen: true);

        var env = new IpcEnvelope("infer", request.RequestId, JsonSerializer.Serialize(request));
        await writer.WriteLineAsync(JsonSerializer.Serialize(env));

        while (!ct.IsCancellationRequested)
        {
            string? line = await reader.ReadLineAsync(ct);
            if (line == null) break;
            var reply = JsonSerializer.Deserialize<IpcReply>(line);
            if (reply == null) continue;

            if (!reply.Ok)
                throw new InvalidOperationException(reply.Error ?? "Daemon inference error.");

            if (reply.Error == "__token__" && reply.PayloadJson != null)
            {
                onToken?.Invoke(reply.PayloadJson);
            }
            else if (reply.Error == "__done__" && reply.PayloadJson != null)
            {
                return JsonSerializer.Deserialize<KairoResponse>(reply.PayloadJson);
            }
        }
        return null;
    }

    public async Task<(string Text, string Language, double LatencyMs)?> TryTranscribeAsync(
        float[] pcm16k, int connectTimeoutMs = 600, CancellationToken ct = default)
    {
        var reply = await SendSingleAsync(
            new IpcEnvelope("transcribe", Guid.NewGuid().ToString("N"), JsonSerializer.Serialize(pcm16k)),
            connectTimeoutMs, ct);
        if (reply is not { Ok: true, PayloadJson: not null }) return null;
        using var doc = JsonDocument.Parse(reply.PayloadJson);
        return (
            doc.RootElement.GetProperty("text").GetString() ?? string.Empty,
            doc.RootElement.GetProperty("language").GetString() ?? "auto",
            doc.RootElement.GetProperty("latencyMs").GetDouble());
    }

    public async Task<bool> TryCancelRequestAsync(string requestId, int timeoutMs = 300)
    {
        try
        {
            var reply = await SendSingleAsync(new IpcEnvelope("cancel", requestId, null), timeoutMs);
            return reply is { Ok: true };
        }
        catch { return false; }
    }

    public async Task<IpcReply?> SendSingleAsync(IpcEnvelope envelope, int connectTimeoutMs = 600, CancellationToken ct = default)
    {
        using var pipe = new NamedPipeClientStream(".", PipeName, PipeDirection.InOut, ClientOptions);
        await pipe.ConnectAsync(connectTimeoutMs, ct);

        using var writer = new StreamWriter(pipe, new UTF8Encoding(false), leaveOpen: true) { AutoFlush = true };
        using var reader = new StreamReader(pipe, Encoding.UTF8, leaveOpen: true);

        await writer.WriteLineAsync(JsonSerializer.Serialize(envelope));
        string? line = await reader.ReadLineAsync(ct);
        return string.IsNullOrWhiteSpace(line) ? null : JsonSerializer.Deserialize<IpcReply>(line);
    }
}
