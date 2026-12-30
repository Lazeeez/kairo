using System.Net;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using Kairo.Core;

namespace Kairo.Inference;

/// <summary>
/// Optional OpenAI-compatible cloud escalation client (works with OpenAI, Gemini OpenAI-compat,
/// Azure OpenAI, etc.). Only invoked when HybridRouter permits cloud escalation on non-sensitive data.
/// </summary>
public sealed class CloudLlmClient
{
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(25) };

    /// <summary>
    /// Validates that a cloud endpoint uses HTTPS, allowing plaintext HTTP only for loopback hosts
    /// (<c>localhost</c>, <c>127.0.0.1</c>, <c>::1</c>).
    /// </summary>
    public static Uri ValidateEndpointUri(string endpointUrl)
    {
        if (string.IsNullOrWhiteSpace(endpointUrl) || !Uri.TryCreate(endpointUrl.Trim(), UriKind.Absolute, out var uri))
            throw new ArgumentException("Cloud endpoint URL is not a valid absolute URI.", nameof(endpointUrl));

        if (uri.Scheme.Equals(Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase))
            return uri;

        if (uri.Scheme.Equals(Uri.UriSchemeHttp, StringComparison.OrdinalIgnoreCase) && IsLoopbackHost(uri.Host))
            return uri;

        throw new ArgumentException(
            $"Cloud endpoint URL must use https:// (plaintext http:// is only allowed for localhost, 127.0.0.1, or ::1): '{endpointUrl}'.",
            nameof(endpointUrl));
    }

    private static bool IsLoopbackHost(string host)
    {
        if (host.Equals("localhost", StringComparison.OrdinalIgnoreCase))
            return true;
        string unbracketed = host.Trim('[', ']');
        return IPAddress.TryParse(unbracketed, out var ip) && IPAddress.IsLoopback(ip);
    }

    public async Task<string> CompleteAsync(
        string endpointUrl,
        string apiKey,
        string modelName,
        string systemPrompt,
        string userPrompt,
        int maxTokens = 512,
        CancellationToken ct = default,
        IReadOnlyList<ChatTurn>? history = null)
    {
        Uri validatedUri = ValidateEndpointUri(endpointUrl);

        using var req = new HttpRequestMessage(HttpMethod.Post, validatedUri);
        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);

        var messages = new List<object> { new { role = "system", content = systemPrompt } };
        if (history != null)
        {
            foreach (var turn in history.TakeLast(6))
            {
                string role = turn.Role.Equals("assistant", StringComparison.OrdinalIgnoreCase) ? "assistant" : "user";
                string content = turn.Content.Length > 700 ? turn.Content[..700] + "..." : turn.Content;
                messages.Add(new { role, content });
            }
        }
        messages.Add(new { role = "user", content = userPrompt });

        var body = new
        {
            model = string.IsNullOrWhiteSpace(modelName) ? "gpt-4o-mini" : modelName,
            max_tokens = maxTokens,
            temperature = 0.25,
            messages
        };

        req.Content = new StringContent(JsonSerializer.Serialize(body), Encoding.UTF8, "application/json");
        using var resp = await Http.SendAsync(req, ct);
        resp.EnsureSuccessStatusCode();

        string json = await resp.Content.ReadAsStringAsync(ct);
        using var doc = JsonDocument.Parse(json);
        return doc.RootElement
            .GetProperty("choices")[0]
            .GetProperty("message")
            .GetProperty("content")
            .GetString() ?? string.Empty;
    }
}
