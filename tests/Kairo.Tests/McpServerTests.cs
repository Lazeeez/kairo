using System.Text.Json;
using Kairo.Core;
using Kairo.Inference;
using Xunit;

namespace Kairo.Tests;

public class McpServerTests
{
    private static KairoMcpServer CreateMockServer()
    {
        var hit = new RagSearchHit(
            SourceFile: "meeting_tokyo_2026_10_privacy.md",
            ChunkIndex: 0,
            Text: "DPAPI CurrentUser encryption for rag_index_fallback.dat.",
            Similarity: 0.9688,
            RrfScore: 0.032,
            SourceType: "meeting");

        return new KairoMcpServer(
            search: (q, k, mode) => ([hit], 0.083),
            listSources: () => [new RagSourceInfo("meeting_tokyo_2026_10_privacy.md", "C:/notes/meeting_tokyo_2026_10_privacy.md", "meeting", "abc123", 3, "2026-12-31T00:00:00Z")],
            getHealth: () => new VectorStoreHealth("Epzero C++20 Native (epzero_c.dll)", true, "1.4.0", "AVX2", "x64", true, 29, 12, "Healthy"),
            ingest: path => (1, 0, 4, 12.5));
    }

    [Fact]
    public async Task EndToEndJsonRpcStdioSession_WorksAcrossAllTools()
    {
        var server = CreateMockServer();
        var script = string.Join('\n',
        [
            """{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}""",
            """{"jsonrpc":"2.0","method":"notifications/initialized"}""",
            """{"jsonrpc":"2.0","id":2,"method":"tools/list"}""",
            """{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"kairo_rag_search","arguments":{"query":"DPAPI fallback","top_k":3,"mode":"hybrid"}}}""",
            """{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"kairo_rag_sources","arguments":{}}}""",
            """{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"kairo_rag_health","arguments":{}}}""",
            """{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"kairo_rag_ingest","arguments":{"path":"C:/notes"}}}""",
            """{"jsonrpc":"2.0","id":7,"method":"ping"}""",
        ]);

        using var reader = new StringReader(script);
        using var writer = new StringWriter();
        await server.RunAsync(reader, writer);

        var lines = writer.ToString().Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries);
        // 8 messages, 1 notification -> exactly 7 responses
        Assert.Equal(7, lines.Length);

        using var initDoc = JsonDocument.Parse(lines[0]);
        Assert.Equal(KairoMcpServer.ProtocolVersion, initDoc.RootElement.GetProperty("result").GetProperty("protocolVersion").GetString());
        Assert.Equal(KairoMcpServer.ServerName, initDoc.RootElement.GetProperty("result").GetProperty("serverInfo").GetProperty("name").GetString());

        using var listDoc = JsonDocument.Parse(lines[1]);
        var tools = listDoc.RootElement.GetProperty("result").GetProperty("tools");
        Assert.Equal(4, tools.GetArrayLength());

        using var searchDoc = JsonDocument.Parse(lines[2]);
        string searchPayload = searchDoc.RootElement.GetProperty("result").GetProperty("content")[0].GetProperty("text").GetString()!;
        using var parsedSearch = JsonDocument.Parse(searchPayload);
        Assert.Equal("hybrid", parsedSearch.RootElement.GetProperty("mode").GetString());
        Assert.Equal(1, parsedSearch.RootElement.GetProperty("hitCount").GetInt32());
        Assert.Equal("meeting_tokyo_2026_10_privacy.md", parsedSearch.RootElement.GetProperty("hits")[0].GetProperty("sourceFile").GetString());

        using var healthDoc = JsonDocument.Parse(lines[4]);
        string healthPayload = healthDoc.RootElement.GetProperty("result").GetProperty("content")[0].GetProperty("text").GetString()!;
        Assert.Contains("epzero_c.dll", healthPayload);

        using var ingestDoc = JsonDocument.Parse(lines[5]);
        string ingestPayload = ingestDoc.RootElement.GetProperty("result").GetProperty("content")[0].GetProperty("text").GetString()!;
        Assert.Contains("\"chunksAdded\":4", ingestPayload);
    }

    [Fact]
    public void InvalidJsonAndUnknownTool_ReturnStructuredJsonRpcErrors()
    {
        var server = CreateMockServer();

        string? parseErr = server.HandleLine("{not valid json");
        Assert.NotNull(parseErr);
        using (var d = JsonDocument.Parse(parseErr!))
            Assert.Equal(-32700, d.RootElement.GetProperty("error").GetProperty("code").GetInt32());

        string? methodErr = server.HandleLine("""{"jsonrpc":"2.0","id":9,"method":"nonexistent/method"}""");
        Assert.NotNull(methodErr);
        using (var d = JsonDocument.Parse(methodErr!))
            Assert.Equal(-32601, d.RootElement.GetProperty("error").GetProperty("code").GetInt32());

        string? argErr = server.HandleLine("""{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"kairo_rag_search","arguments":{"query":""}}}""");
        Assert.NotNull(argErr);
        using (var d = JsonDocument.Parse(argErr!))
            Assert.Equal(-32602, d.RootElement.GetProperty("error").GetProperty("code").GetInt32());
    }

    [Theory]
    [InlineData("-1")]
    [InlineData("1.25")]
    [InlineData("\"40\"")]
    public void IngestRejectsInvalidOffsets(string offset)
    {
        var response = CreateMockServer().HandleLine(
            """{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"kairo_rag_ingest","arguments":{"path":"notes","offset":"""
            + offset + "}}}");
        using var doc = JsonDocument.Parse(response!);
        Assert.Equal(-32602, doc.RootElement.GetProperty("error").GetProperty("code").GetInt32());
    }

    [Fact]
    public void InstallClientConfig_MergesSafelyWithoutOverwritingExistingServers()
    {
        string tmp = Path.Combine(Path.GetTempPath(), "kairo_mcp_install_" + Guid.NewGuid().ToString("N"));
        try
        {
            string claudeDir = Path.Combine(tmp, ".claude");
            Directory.CreateDirectory(claudeDir);
            File.WriteAllText(Path.Combine(claudeDir, "settings.local.json"), """{"mcpServers":{"existing":{"command":"foo"}}}""");

            string written = KairoMcpServer.InstallClientConfig(tmp, "claude", "C:/kairo/kairo.exe");
            Assert.True(File.Exists(written));
            using var doc = JsonDocument.Parse(File.ReadAllText(written));
            var servers = doc.RootElement.GetProperty("mcpServers");
            Assert.Equal("foo", servers.GetProperty("existing").GetProperty("command").GetString());
            Assert.Equal("C:/kairo/kairo.exe", servers.GetProperty("kairo-local-rag").GetProperty("command").GetString());
            Assert.Equal("mcp", servers.GetProperty("kairo-local-rag").GetProperty("args")[0].GetString());

            string cursorPath = KairoMcpServer.InstallClientConfig(tmp, "cursor", "kairo");
            Assert.EndsWith(Path.Combine(".cursor", "mcp.json"), cursorPath);
            Assert.True(File.Exists(cursorPath));
        }
        finally
        {
            if (Directory.Exists(tmp)) Directory.Delete(tmp, recursive: true);
        }
    }
}
