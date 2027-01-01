using System.Text.Json;
using System.Text.Json.Nodes;
using Kairo.Core;

namespace Kairo.Inference;

/// <summary>
/// Offline local-first Model Context Protocol (MCP 2024-11-05) stdio JSON-RPC 2.0 server
/// exposing Kairo's local RAG index to local coding agents
/// (Claude Code, Cursor, VS Code) without sending any data off-device.
/// </summary>
public sealed class KairoMcpServer
{
    public const string ProtocolVersion = "2024-11-05";
    public const string ServerName = "kairo-local-rag";
    public static readonly string ServerVersion = typeof(KairoMcpServer).Assembly.GetName().Version!.ToString(3);

    private static readonly JsonSerializerOptions CompactJson = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = false,
        Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private readonly Func<string, int, string, (IReadOnlyList<RagSearchHit> Hits, double SearchMs)> _search;
    private readonly Func<IReadOnlyList<RagSourceInfo>> _listSources;
    private readonly Func<VectorStoreHealth> _getHealth;
    private readonly Func<string, int, (int FilesAdded, int FilesSkipped, int ChunksAdded, double ElapsedMs, int? NextOffset)> _ingest;

    public KairoMcpServer(
        Func<string, int, string, (IReadOnlyList<RagSearchHit> Hits, double SearchMs)> search,
        Func<IReadOnlyList<RagSourceInfo>> listSources,
        Func<VectorStoreHealth> getHealth,
        Func<string, (int FilesAdded, int FilesSkipped, int ChunksAdded, double ElapsedMs)> ingest)
        : this(search, listSources, getHealth, (path, offset) =>
        {
            if (offset != 0) throw new ArgumentException("This ingest provider does not support paging.");
            var (added, skipped, chunks, ms) = ingest(path);
            return (added, skipped, chunks, ms, null);
        })
    {
        ArgumentNullException.ThrowIfNull(ingest);
    }

    public KairoMcpServer(LocalRagEngine rag)
        : this(
            (query, topK, mode) => rag.Query(query, topK: topK, mode: mode),
            () => rag.ListSources(),
            () => rag.GetStoreHealth(),
            (path, offset) => rag.IngestPage([path], offset))
    {
    }

    public KairoMcpServer(
        Func<string, int, string, (IReadOnlyList<RagSearchHit> Hits, double SearchMs)> search,
        Func<IReadOnlyList<RagSourceInfo>> listSources,
        Func<VectorStoreHealth> getHealth,
        Func<string, int, (int FilesAdded, int FilesSkipped, int ChunksAdded, double ElapsedMs, int? NextOffset)> ingest)
    {
        _search = search ?? throw new ArgumentNullException(nameof(search));
        _listSources = listSources ?? throw new ArgumentNullException(nameof(listSources));
        _getHealth = getHealth ?? throw new ArgumentNullException(nameof(getHealth));
        _ingest = ingest ?? throw new ArgumentNullException(nameof(ingest));
    }

    /// <summary>
    /// Runs the newline-delimited JSON-RPC 2.0 loop over stdin/stdout until EOF or cancellation.
    /// </summary>
    public async Task RunAsync(TextReader input, TextWriter output, CancellationToken ct = default)
    {
        while (!ct.IsCancellationRequested)
        {
            string? line = await input.ReadLineAsync(ct).ConfigureAwait(false);
            if (line is null) break;
            if (string.IsNullOrWhiteSpace(line)) continue;

            string? reply = HandleLine(line);
            if (reply is not null)
            {
                await output.WriteLineAsync(reply.AsMemory(), ct).ConfigureAwait(false);
                await output.FlushAsync(ct).ConfigureAwait(false);
            }
        }
    }

    /// <summary>
    /// Processes a single JSON-RPC request line. Returns null for notifications.
    /// </summary>
    public string? HandleLine(string line)
    {
        JsonNode? rootNode;
        try
        {
            rootNode = JsonNode.Parse(line);
        }
        catch (JsonException ex)
        {
            return SerializeError(null, -32700, $"Parse error: {ex.Message}");
        }

        if (rootNode is not JsonObject req)
            return SerializeError(null, -32600, "Invalid Request: expected JSON object.");

        JsonNode? idNode = req["id"]?.DeepClone();
        bool isNotification = idNode is null;
        string? method = req["method"]?.GetValue<string>();
        if (string.IsNullOrWhiteSpace(method))
            return isNotification ? null : SerializeError(idNode, -32600, "Invalid Request: missing method.");

        try
        {
            if (method.StartsWith("notifications/", StringComparison.Ordinal))
                return null;

            JsonObject? paramsObj = req["params"] as JsonObject;
            object result = method switch
            {
                "initialize" => BuildInitializeResult(),
                "ping" => new { },
                "tools/list" => BuildToolsList(),
                "tools/call" => HandleToolCall(paramsObj),
                _ => throw new McpMethodNotFoundException($"Method not found: {method}"),
            };

            return isNotification ? null : SerializeResult(idNode, result);
        }
        catch (McpMethodNotFoundException ex)
        {
            return isNotification ? null : SerializeError(idNode, -32601, ex.Message);
        }
        catch (ArgumentException ex)
        {
            return isNotification ? null : SerializeError(idNode, -32602, ex.Message);
        }
        catch (Exception ex)
        {
            return isNotification ? null : SerializeError(idNode, -32000, ex.Message);
        }
    }

    private static object BuildInitializeResult() => new
    {
        protocolVersion = ProtocolVersion,
        capabilities = new { tools = new { listChanged = false } },
        serverInfo = new { name = ServerName, version = ServerVersion },
        instructions = "Kairo Local RAG MCP server. All search, embeddings, and storage execute 100% offline on this Windows device.",
    };

    private static object BuildToolsList() => new
    {
        tools = new object[]
        {
            new
            {
                name = "kairo_rag_search",
                description = "Hybrid BM25 + semantic vector search over Kairo's local Epzero knowledge base (meetings, notes, PDFs, code).",
                inputSchema = new
                {
                    type = "object",
                    properties = new
                    {
                        query = new { type = "string", description = "Search query in English or Japanese." },
                        top_k = new { type = "integer", description = "Number of chunks to return (1-20, default 5).", minimum = 1, maximum = 20 },
                        mode = new { type = "string", description = "Retrieval mode: 'hybrid' (default) or 'dense'.", @enum = new[] { "hybrid", "dense" } },
                    },
                    required = new[] { "query" },
                },
            },
            new
            {
                name = "kairo_rag_sources",
                description = "List all locally indexed documents, meeting transcripts, and their chunk counts.",
                inputSchema = new { type = "object", properties = new { } },
            },
            new
            {
                name = "kairo_rag_health",
                description = "Inspect the active Kairo vector store tier (Native epzero_c.dll, Python worker, or DPAPI SIMD fallback) and chunk count.",
                inputSchema = new { type = "object", properties = new { } },
            },
            new
            {
                name = "kairo_rag_ingest",
                description = "Index up to 40 local files. Repeat with offset set to nextOffset until null. Restart at zero if the folder changes.",
                inputSchema = new
                {
                    type = "object",
                    properties = new
                    {
                        path = new { type = "string", description = "Local file or directory path to ingest." },
                        offset = new { type = "integer", minimum = 0, description = "Use nextOffset from the previous page." },
                    },
                    required = new[] { "path" },
                },
            },
        },
    };

    private object HandleToolCall(JsonObject? paramsObj)
    {
        string? name = paramsObj?["name"]?.GetValue<string>();
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("tools/call requires 'name'.");

        JsonObject? args = paramsObj?["arguments"] as JsonObject;
        object payload = name switch
        {
            "kairo_rag_search" => ExecuteSearchTool(args),
            "kairo_rag_sources" => new { sources = _listSources() },
            "kairo_rag_health" => _getHealth(),
            "kairo_rag_ingest" => ExecuteIngestTool(args),
            _ => throw new ArgumentException($"Unknown tool: {name}"),
        };

        string text = JsonSerializer.Serialize(payload, CompactJson);
        return new
        {
            content = new object[] { new { type = "text", text } },
            isError = false,
        };
    }

    private object ExecuteSearchTool(JsonObject? args)
    {
        string? query = args?["query"]?.GetValue<string>();
        if (string.IsNullOrWhiteSpace(query))
            throw new ArgumentException("kairo_rag_search requires a non-empty 'query' string.");

        int topK = 5;
        if (args?["top_k"] is JsonValue tkVal && tkVal.TryGetValue<int>(out int parsedK))
            topK = Math.Clamp(parsedK, 1, 20);

        string mode = args?["mode"]?.GetValue<string>()?.ToLowerInvariant() == "dense" ? "dense" : "hybrid";
        var (hits, searchMs) = _search(query, topK, mode);
        return new
        {
            query,
            mode,
            searchMs = Math.Round(searchMs, 3),
            hitCount = hits.Count,
            hits = hits.Select(h => new
            {
                sourceFile = h.SourceFile,
                chunkIndex = h.ChunkIndex,
                score = Math.Round(h.Similarity, 4),
                rrfScore = Math.Round(h.RrfScore, 4),
                sourceType = h.SourceType,
                excerpt = h.Text,
            }).ToArray(),
        };
    }

    private object ExecuteIngestTool(JsonObject? args)
    {
        string? path = args?["path"]?.GetValue<string>();
        if (string.IsNullOrWhiteSpace(path))
            throw new ArgumentException("kairo_rag_ingest requires a non-empty 'path' string.");

        int offset = 0;
        if (args?["offset"] is JsonNode node &&
            (node is not JsonValue value || !value.TryGetValue<int>(out offset) || offset < 0))
            throw new ArgumentException("offset must be a non-negative integer.");
        var (filesAdded, filesSkipped, chunksAdded, elapsedMs, nextOffset) = _ingest(path, offset);
        return new
        {
            path,
            filesAdded,
            filesSkippedUnchanged = filesSkipped,
            nextOffset,
            chunksAdded,
            elapsedMs = Math.Round(elapsedMs, 2),
        };
    }

    private static string SerializeResult(JsonNode? id, object result)
    {
        var envelope = new JsonObject
        {
            ["jsonrpc"] = "2.0",
            ["id"] = id,
            ["result"] = JsonSerializer.SerializeToNode(result, CompactJson),
        };
        return envelope.ToJsonString(CompactJson);
    }

    private static string SerializeError(JsonNode? id, int code, string message)
    {
        var envelope = new JsonObject
        {
            ["jsonrpc"] = "2.0",
            ["id"] = id,
            ["error"] = new JsonObject
            {
                ["code"] = code,
                ["message"] = message,
            },
        };
        return envelope.ToJsonString(CompactJson);
    }

    private sealed class McpMethodNotFoundException(string message) : Exception(message);

    /// <summary>
    /// Registers Kairo's offline stdio MCP server into `.claude/settings.local.json` or `.cursor/mcp.json`,
    /// preserving any existing user configuration keys.
    /// </summary>
    public static string InstallClientConfig(string targetDirectory, string client = "claude", string? executablePath = null)
    {
        if (string.IsNullOrWhiteSpace(targetDirectory))
            throw new ArgumentException("Target directory must not be empty.", nameof(targetDirectory));

        string normClient = (client ?? "claude").Trim().ToLowerInvariant();
        string relPath = normClient switch
        {
            "claude" => Path.Combine(".claude", "settings.local.json"),
            "cursor" => Path.Combine(".cursor", "mcp.json"),
            _ => throw new ArgumentException($"Unsupported MCP client '{client}'. Choose 'claude' or 'cursor'."),
        };

        string fullPath = Path.Combine(targetDirectory, relPath);
        string? parent = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(parent))
            Directory.CreateDirectory(parent);

        JsonObject root;
        if (File.Exists(fullPath))
        {
            root = JsonNode.Parse(File.ReadAllText(fullPath)) as JsonObject ?? new JsonObject();
        }
        else
        {
            root = new JsonObject();
        }

        if (root["mcpServers"] is not JsonObject servers)
        {
            servers = new JsonObject();
            root["mcpServers"] = servers;
        }

        string cmd = string.IsNullOrWhiteSpace(executablePath)
            ? (Environment.ProcessPath ?? "kairo")
            : executablePath;

        servers["kairo-local-rag"] = new JsonObject
        {
            ["command"] = cmd,
            ["args"] = new JsonArray("mcp"),
        };

        var pretty = new JsonSerializerOptions { WriteIndented = true };
        File.WriteAllText(fullPath, root.ToJsonString(pretty) + Environment.NewLine);
        return fullPath;
    }
}
