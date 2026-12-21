using System.Text.Json;
using Kairo.Core;
using Kairo.Inference;
using Kairo.Platform;

var jsonOpts = new JsonSerializerOptions { WriteIndented = true };
string cmd = args.Length > 0 ? args[0].ToLowerInvariant() : "help";

switch (cmd)
{
    case "probe":
    {
        var hw = new HardwareProbeService().Sample();
        var ocr = new WindowsOcrService();
        Console.WriteLine(JsonSerializer.Serialize(new { hardware = hw, ocrLanguages = ocr.AvailableLanguages }, jsonOpts));
        return 0;
    }

    case "verify":
    {
        bool full = args.Contains("--full");
        using var catalog = new ModelCatalog();
        var (sigOk, sigDetail) = catalog.VerifyManifestSignature();
        var results = catalog.VerifyAll(verifyLargeWeights: full);
        Console.WriteLine(JsonSerializer.Serialize(new { signatureValid = sigOk, signatureDetail = sigDetail, models = results }, jsonOpts));
        bool allOk = sigOk && results.All(r => r.Exists && r.HashValid);
        Console.Error.WriteLine(allOk
            ? $"OK: ECDSA P-256 signature valid & all {results.Count} models passed SHA-256 verification."
            : $"FAIL: sigOk={sigOk} ({sigDetail}), hashesOk={results.All(r => r.Exists && r.HashValid)}.");
        return allOk ? 0 : 1;
    }

    case "ask":
    {
        string tier = "Auto";
        bool jsonOut = false;
        var promptParts = new List<string>();
        foreach (var a in args.Skip(1))
        {
            if (a == "--fast") tier = "Fast";
            else if (a == "--smart" || a == "--qwen3") tier = "Smart";
            else if (a == "--phi4") tier = "Phi4";
            else if (a == "--json") jsonOut = true;
            else promptParts.Add(a);
        }
        string prompt = promptParts.Count > 0 ? string.Join(' ', promptParts) : "Explain why DirectML is useful for Windows on-device AI in 3 bullets.";
        using var pipeline = new KairoPipeline();
        var req = new KairoRequest(Guid.NewGuid().ToString("N")[..10], prompt, Options: new RoutingOptions(ModelTier: tier), MaxTokens: 256);
        if (!jsonOut) Console.WriteLine($"> Prompt [{tier}]: {prompt}\n");
        var resp = await pipeline.ExecuteAsync(req, onToken: jsonOut ? null : t => Console.Write(t));
        if (jsonOut)
        {
            Console.WriteLine(JsonSerializer.Serialize(resp, jsonOpts));
        }
        else
        {
            Console.WriteLine("\n");
            Console.WriteLine($"--- Telemetry: {resp.Metrics.ActualProvider} | {resp.Metrics.ModelId} | TTFT={resp.Metrics.TimeToFirstTokenMs:F1}ms | {resp.Metrics.TokensPerSecond:F1} tok/s | Total={resp.Metrics.TotalLatencyMs:F1}ms | Privacy={resp.Privacy.Tier} ---");
        }
        return 0;
    }

    case "bench":
    {
        string? outJson = null;
        bool includeLlm = !args.Contains("--no-llm");
        for (int i = 1; i < args.Length - 1; i++)
        {
            if (args[i] == "--out") outJson = args[i + 1];
        }

        using var pipeline = new KairoPipeline();
        var hw = pipeline.Hardware.Sample();
        Console.WriteLine($"Hardware: {hw.GpuName} ({hw.DedicatedVramMb:F0} MB VRAM, DirectML={hw.DirectMlAvailable}) | {hw.LogicalCores} CPU threads | {hw.TotalRamMb / 1024.0:F1} GB RAM\n");

        var rows = new List<BenchmarkRow>();
        var targets = new (string ModelId, bool DirectMl)[]
        {
            ("intent-router-fp32", false),
            ("intent-router-int8", false),
            ("intent-router-fp32", true),
            ("ink-gesture-fp32", false),
            ("ink-gesture-int8", false),
            ("ink-gesture-fp32", true),
            ("audio-vad-fp32", false),
            ("audio-vad-int8", false),
            ("vision-resnet18-fp32", false),
            ("vision-resnet18-int8", false),
            ("vision-resnet18-fp32", true),
        };

        Console.WriteLine($"{"Model",-24} {"Prec",-6} {"Provider",-22} {"SizeMB",7} {"Mean",8} {"P50",8} {"P95",8} {"SLO",6}");
        Console.WriteLine(new string('-', 96));

        foreach (var (modelId, useDml) in targets)
        {
            var row = pipeline.Helpers.BenchmarkModel(modelId, preferDirectMl: useDml, warmup: 5, iterations: 25);
            rows.Add(row);
            Console.WriteLine($"{row.ModelId,-24} {row.Precision,-6} {row.ExecutionProvider,-22} {row.SizeMb,7:F2} {row.MeanMs,7:F2}ms {row.P50Ms,7:F2}ms {row.P95Ms,7:F2}ms {(row.SloPassed ? "PASS" : "FAIL"),6}");
        }

        object? llmBench = null;
        if (includeLlm && pipeline.Slm.AnyModelExists)
        {
            var prompts = new[]
            {
                ("Bullet Summary", "Explain three benefits of running AI models locally on a Windows PC in concise bullet points."),
                ("C# Code Gen", "Write a C# helper method that safely truncates a string to maxLength without throwing on null."),
                ("EN -> JA", "Translate to natural, polite business Japanese (keigo): Thank you for reviewing the architecture proposal. Let's sync tomorrow.")
            };

            var llmRuns = new List<object>();

            // 1. Fast Tier: Qwen2.5-1.5B INT4 DirectML
            if (pipeline.Slm.ModelExists(LocalSlmEngine.FastModelId))
            {
                Console.WriteLine("\nBenchmarking Fast Tier: Qwen2.5-1.5B-Instruct INT4 (DirectML GPU)...");
                _ = await pipeline.Slm.GenerateAsync(LocalSlmEngine.FastModelId, "You are concise.", "Say ready.", preferDirectMl: true, maxNewTokens: 8);
                foreach (var (tag, p) in prompts)
                {
                    var r = await pipeline.Slm.GenerateAsync(LocalSlmEngine.FastModelId, "You are Kairo, a concise Windows AI assistant.", p, preferDirectMl: true, maxNewTokens: 96);
                    Console.WriteLine($"  [Qwen2.5-1.5B | {r.Provider}] ({tag}) TTFT={r.TtftMs:F1}ms | {r.TokensPerSecond:F1} tok/s | {r.GeneratedTokens} tok | Total={r.TotalMs:F1}ms");
                    llmRuns.Add(new
                    {
                        tier = "Fast (Qwen2.5-1.5B)",
                        task = tag,
                        modelId = r.ModelId,
                        provider = r.Provider,
                        promptTokens = r.PromptTokens,
                        generatedTokens = r.GeneratedTokens,
                        ttftMs = r.TtftMs,
                        totalMs = r.TotalMs,
                        tokensPerSecond = r.TokensPerSecond,
                        sampleOutput = r.Text.Length > 200 ? r.Text[..200] + "..." : r.Text
                    });
                }

                // CPU Baseline on Fast Tier
                Console.WriteLine("  Running Qwen2.5-1.5B CPUExecutionProvider baseline...");
                var cpuRun = await pipeline.Slm.GenerateAsync(LocalSlmEngine.FastModelId, "You are Kairo, a concise Windows AI assistant.", prompts[0].Item2, preferDirectMl: false, maxNewTokens: 48);
                Console.WriteLine($"  [Qwen2.5-1.5B | {cpuRun.Provider}] TTFT={cpuRun.TtftMs:F1}ms | {cpuRun.TokensPerSecond:F1} tok/s | {cpuRun.GeneratedTokens} tok | Total={cpuRun.TotalMs:F1}ms");
                llmRuns.Add(new
                {
                    tier = "CPU Baseline (Qwen2.5-1.5B)",
                    task = "Bullet Summary (CPU)",
                    modelId = cpuRun.ModelId,
                    provider = cpuRun.Provider,
                    promptTokens = cpuRun.PromptTokens,
                    generatedTokens = cpuRun.GeneratedTokens,
                    ttftMs = cpuRun.TtftMs,
                    totalMs = cpuRun.TotalMs,
                    tokensPerSecond = cpuRun.TokensPerSecond,
                    sampleOutput = cpuRun.Text.Length > 200 ? cpuRun.Text[..200] + "..." : cpuRun.Text
                });
            }

            // 2. Smart Tier: Qwen3-4B INT4 DirectML
            if (pipeline.Slm.ModelExists(LocalSlmEngine.SmartModelId))
            {
                Console.WriteLine("\nBenchmarking Smart Tier: Qwen3-4B INT4 (DirectML GPU)...");
                _ = await pipeline.Slm.GenerateAsync(LocalSlmEngine.SmartModelId, "You are concise.", "Say ready.", preferDirectMl: true, maxNewTokens: 8);
                foreach (var (tag, p) in prompts)
                {
                    var r = await pipeline.Slm.GenerateAsync(LocalSlmEngine.SmartModelId, "You are Kairo, a concise Windows AI assistant.", p, preferDirectMl: true, maxNewTokens: 96);
                    Console.WriteLine($"  [Qwen3-4B | {r.Provider}] ({tag}) TTFT={r.TtftMs:F1}ms | {r.TokensPerSecond:F1} tok/s | {r.GeneratedTokens} tok | Total={r.TotalMs:F1}ms");
                    llmRuns.Add(new
                    {
                        tier = "Smart (Qwen3-4B)",
                        task = tag,
                        modelId = r.ModelId,
                        provider = r.Provider,
                        promptTokens = r.PromptTokens,
                        generatedTokens = r.GeneratedTokens,
                        ttftMs = r.TtftMs,
                        totalMs = r.TotalMs,
                        tokensPerSecond = r.TokensPerSecond,
                        sampleOutput = r.Text.Length > 200 ? r.Text[..200] + "..." : r.Text
                    });
                }
            }

            // 3. Alt Smart Tier: Phi-4-mini-instruct 3.8B INT4 DirectML
            if (pipeline.Slm.ModelExists(LocalSlmEngine.Phi4ModelId))
            {
                Console.WriteLine("\nBenchmarking Alt Smart Tier: Phi-4-mini-instruct 3.8B INT4 (DirectML GPU)...");
                _ = await pipeline.Slm.GenerateAsync(LocalSlmEngine.Phi4ModelId, "You are concise.", "Say ready.", preferDirectMl: true, maxNewTokens: 8);
                foreach (var (tag, p) in prompts)
                {
                    var r = await pipeline.Slm.GenerateAsync(LocalSlmEngine.Phi4ModelId, "You are Kairo, a concise Windows AI assistant.", p, preferDirectMl: true, maxNewTokens: 96);
                    Console.WriteLine($"  [Phi-4-mini | {r.Provider}] ({tag}) TTFT={r.TtftMs:F1}ms | {r.TokensPerSecond:F1} tok/s | {r.GeneratedTokens} tok | Total={r.TotalMs:F1}ms");
                    llmRuns.Add(new
                    {
                        tier = "Alt Smart (Phi-4-mini 3.8B)",
                        task = tag,
                        modelId = r.ModelId,
                        provider = r.Provider,
                        promptTokens = r.PromptTokens,
                        generatedTokens = r.GeneratedTokens,
                        ttftMs = r.TtftMs,
                        totalMs = r.TotalMs,
                        tokensPerSecond = r.TokensPerSecond,
                        sampleOutput = r.Text.Length > 200 ? r.Text[..200] + "..." : r.Text
                    });
                }
            }

            llmBench = llmRuns;
        }

        var report = new
        {
            generatedUtc = DateTimeOffset.UtcNow,
            hardware = hw,
            onnxBenchmarks = rows,
            phi3DirectMlBenchmarks = llmBench
        };

        if (!string.IsNullOrWhiteSpace(outJson))
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(outJson))!);
            File.WriteAllText(outJson, JsonSerializer.Serialize(report, jsonOpts));
            Console.WriteLine($"\nSaved benchmark report to {outJson}");
        }
        return 0;
    }

    case "bench-kv":
    {
        using var pipeline = new KairoPipeline();
        if (!pipeline.Slm.ModelExists(LocalSlmEngine.FastModelId))
        {
            Console.Error.WriteLine("Fast SLM not found.");
            return 1;
        }
        string sys = "You are Kairo, a concise Windows on-device AI systems architect. Answer in 2 crisp bullets.";
        string threadId = "kv-bench-" + Guid.NewGuid().ToString("N")[..6];
        string longCtx = string.Join(" ", Enumerable.Repeat(
            "Kairo runs Qwen2.5-1.5B and Phi-4-mini locally via ONNX Runtime GenAI DirectML with live DXGI VRAM budgeting, NVML thermal guardrails, and Epzero C++20 AVX2 HNSW+BM25 hybrid search.", 14));

        // 1. DirectML fast re-prefill baseline (ORT GenAI 0.14.1 disables continuous decoding on DML)
        _ = await pipeline.Slm.GenerateAsync(LocalSlmEngine.FastModelId, "Concise.", "Hi", preferDirectMl: true, maxNewTokens: 8);
        var dmlT1 = await pipeline.Slm.GenerateAsync(LocalSlmEngine.FastModelId, sys, $"Context:\n{longCtx}\n\nQuestion: Summarize Kairo's storage and GPU architecture.", preferDirectMl: true, maxNewTokens: 48, threadId: threadId);

        // 2. CPU Execution Provider Continuous KV-Cache Reuse (Battery Saver / Non-GPU mode)
        pipeline.Slm.ResetKvCache();
        string cpuThread = "kv-cpu-" + Guid.NewGuid().ToString("N")[..6];
        var cpuT1 = await pipeline.Slm.GenerateAsync(LocalSlmEngine.FastModelId, sys, $"Context:\n{longCtx}\n\nQuestion: Summarize Kairo's storage and GPU architecture.", preferDirectMl: false, maxNewTokens: 32, threadId: cpuThread);
        var history = new List<ChatTurn> { new("user", longCtx), new("assistant", cpuT1.Text) };
        var cpuT2Hit = await pipeline.Slm.GenerateAsync(LocalSlmEngine.FastModelId, sys, "What vector DB does Kairo use?", preferDirectMl: false, maxNewTokens: 32, history: history, threadId: cpuThread);

        // Compare against cold CPU re-prefill of the exact same Turn-2 conversation without KV-cache
        pipeline.Slm.ResetKvCache();
        var cpuT2Cold = await pipeline.Slm.GenerateAsync(LocalSlmEngine.FastModelId, sys, "What vector DB does Kairo use?", preferDirectMl: false, maxNewTokens: 32, history: history, threadId: null);

        var summary = new
        {
            modelId = cpuT1.ModelId,
            directMlTurn1 = new { dmlT1.Provider, dmlT1.PromptTokens, dmlT1.TtftMs, dmlT1.TokensPerSecond, note = "ORT GenAI 0.14.1 DML requires fresh Generator per turn" },
            cpuTurn1Cold = new { cpuT1.Provider, cpuT1.PromptTokens, cpuT1.TtftMs, cpuT1.TokensPerSecond, cpuT1.KvCacheHit },
            cpuTurn2KvCacheHit = new { cpuT2Hit.Provider, cpuT2Hit.PromptTokens, cpuT2Hit.TtftMs, cpuT2Hit.TokensPerSecond, cpuT2Hit.KvCacheHit },
            cpuTurn2WithoutKvCache = new { cpuT2Cold.Provider, cpuT2Cold.PromptTokens, cpuT2Cold.TtftMs, cpuT2Cold.TokensPerSecond, cpuT2Cold.KvCacheHit },
            cpuTtftSpeedupX = Math.Round(cpuT2Cold.TtftMs / Math.Max(cpuT2Hit.TtftMs, 1.0), 2)
        };
        Console.WriteLine(JsonSerializer.Serialize(summary, jsonOpts));
        return 0;
    }

    case "rag-health":
    {
        using var pipeline = new KairoPipeline();
        var health = pipeline.Rag.GetStoreHealth();
        var sources = pipeline.Rag.ListSources();
        Console.WriteLine(JsonSerializer.Serialize(new { vectorStore = health, sources }, jsonOpts));
        return 0;
    }

    case "rag-ingest":
    {
        if (args.Length < 2) { Console.Error.WriteLine("Usage: kairo rag-ingest <file_or_folder_path>"); return 1; }
        using var pipeline = new KairoPipeline();
        var (files, skipped, chunks, ms) = pipeline.Rag.IngestPathsDetailed(args.Skip(1));
        Console.WriteLine($"[{pipeline.Rag.BackendName}] Indexed {files} file(s) ({skipped} unchanged skipped), {chunks} chunks in {ms:F1} ms (total={pipeline.Rag.IndexedChunkCount}).");
        return 0;
    }

    case "rag-remove":
    {
        if (args.Length < 2) { Console.Error.WriteLine("Usage: kairo rag-remove <source_file_name>"); return 1; }
        using var pipeline = new KairoPipeline();
        int removed = pipeline.Rag.RemoveSource(args[1]);
        Console.WriteLine($"Removed {removed} chunk(s) for '{args[1]}' from {pipeline.Rag.BackendName}.");
        return 0;
    }

    case "rag-ask":
    {
        string question = args.Length > 1 ? string.Join(' ', args.Skip(1)) : "Summarize the indexed documents.";
        using var pipeline = new KairoPipeline();
        var req = new KairoRequest(Guid.NewGuid().ToString("N")[..10], question, UseLocalRag: true, MaxTokens: 256);
        var resp = await pipeline.ExecuteAsync(req, onToken: t => Console.Write(t));
        Console.WriteLine("\n");
        Console.WriteLine($"--- Store: {pipeline.Rag.BackendName} | Citations: {string.Join(" | ", resp.RagCitations ?? [])} | {resp.Metrics.TokensPerSecond:F1} tok/s ---");
        return 0;
    }

    case "diagnose":
    {
        string outPath = args.Length > 1 ? args[1] : Path.Combine(Directory.GetCurrentDirectory(), "kairo-diagnostics.zip");
        using var pipeline = new KairoPipeline();
        var hw = pipeline.Hardware.Sample();
        var checks = pipeline.Catalog.VerifyAll(false);
        string zip = pipeline.Telemetry.ExportDiagnosticBundle(outPath, hw, checks);
        Console.WriteLine($"Exported privacy-scrubbed diagnostic bundle to: {zip}");
        return 0;
    }

    default:
        Console.WriteLine("""
            Kairo CLI — Local Multimodal AI Runtime & Profiler

            Usage:
              kairo probe                  Inspect Windows hardware, DXGI VRAM, NVML thermals, Fullscreen/Game state & OCR
              kairo verify [--full]        Verify ECDSA P-256 signature & SHA-256 integrity of all 18 signed models
              kairo ask [--fast|--smart|--phi4] <prompt>
                                           Run streaming local Qwen2.5-1.5B / Qwen3-4B / Phi-4-mini inference (add /think for Qwen3 CoT)
              kairo bench [--out path.json] [--no-llm]
                                           Benchmark ONNX CPU FP32/INT8 vs DirectML GPU + Tri-SLM TTFT & tok/s
              kairo bench-kv               Measure DirectML vs CPU Continuous KV-Cache (RewindTo) multi-turn TTFT speedup
              kairo rag-health             Inspect Epzero C++20 HNSW+BM25+WAL store health and indexed sources
              kairo rag-ingest <path>      Incrementally index PDF/code/markdown files or folders into Epzero
              kairo rag-ask <question>     Hybrid HNSW+BM25 RAG search & grounded streaming answer
              kairo rag-remove <filename>  Remove a source document from the Epzero vector store
              kairo diagnose [out.zip]     Export a privacy-scrubbed post-release diagnostic support bundle
            """);
        return 0;
}
