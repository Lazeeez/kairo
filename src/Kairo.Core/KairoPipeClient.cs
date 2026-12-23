using System.IO.Pipes;
using System.Runtime.Versioning;
using System.Security.Principal;
using System.Text;
using System.Text.Json;

namespace Kairo.Core;

/// <summary>
/// Lightweight Named Pipe JSON-RPC client for communicating with Kairo.Daemon (\\.\pipe\Kairo.AI.v1).
/// Supports streaming token callbacks for instant UI responsiveness.
/// </summary>
[SupportedOSPlatform("windows")]
public sealed class KairoPipeClient
{
    /// <summary>
    /// Connects, and fails unless this Windows user owns the pipe, so prompts are never sent to a pipe
    /// that another account created under Kairo's name. PipeOptions.CurrentUserOnly is not used: when
    /// Kairo runs as administrator it expects the Administrators group as the owner and rejects our own daemon.
    /// </summary>
    private async Task<NamedPipeClientStream> ConnectAsync(int timeoutMs, CancellationToken ct)
    {
        var pipe = new NamedPipeClientStream(".", PipeName, PipeDirection.InOut, PipeOptions.Asynchronous);
        try
        {
            await pipe.ConnectAsync(timeoutMs, ct);
            using var me = WindowsIdentity.GetCurrent();
            if (!Equals(pipe.GetAccessControl().GetOwner(typeof(SecurityIdentifier)), me.User))
                throw new UnauthorizedAccessException("The Kairo pipe belongs to another Windows account, so nothing was sent.");
            return pipe;
        }
        catch
        {
            await pipe.DisposeAsync();
            throw;
        }
    }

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
        using var pipe = await ConnectAsync(connectTimeoutMs, ct);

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
        using var pipe = await ConnectAsync(connectTimeoutMs, ct);

        using var writer = new StreamWriter(pipe, new UTF8Encoding(false), leaveOpen: true) { AutoFlush = true };
        using var reader = new StreamReader(pipe, Encoding.UTF8, leaveOpen: true);

        await writer.WriteLineAsync(JsonSerializer.Serialize(envelope));
        string? line = await reader.ReadLineAsync(ct);
        return string.IsNullOrWhiteSpace(line) ? null : JsonSerializer.Deserialize<IpcReply>(line);
    }
}
