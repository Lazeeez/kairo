using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;

namespace Kairo.Inference;

/// <summary>
/// Optional OpenAI-compatible cloud escalation client (works with OpenAI, Gemini OpenAI-compat,
/// Azure OpenAI, etc.). Only invoked when HybridRouter permits cloud escalation on non-sensitive data.
/// </summary>
public sealed class CloudLlmClient
{
    private static readonly HttpClient Http = new() { Timeout = TimeSpan.FromSeconds(25) };

    public async Task<string> CompleteAsync(
        string endpointUrl,
        string apiKey,
        string modelName,
        string systemPrompt,
        string userPrompt,
        int maxTokens = 512,
        CancellationToken ct = default)
    {
        using var req = new HttpRequestMessage(HttpMethod.Post, endpointUrl);
        req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", apiKey);

        var body = new
        {
            model = string.IsNullOrWhiteSpace(modelName) ? "gpt-4o-mini" : modelName,
            max_tokens = maxTokens,
            temperature = 0.25,
            messages = new object[]
            {
                new { role = "system", content = systemPrompt },
                new { role = "user", content = userPrompt }
            }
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
