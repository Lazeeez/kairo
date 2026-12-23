using System.IO.Pipes;
using System.Security.AccessControl;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using System.Text.Json;
using Kairo.Core;
using Kairo.Daemon;
using Kairo.Inference;
using Xunit;

namespace Kairo.Tests;

internal static class Temp
{
    public static string Dir()
    {
        string path = Path.Combine(Path.GetTempPath(), "kairo-test-" + Guid.NewGuid().ToString("N")[..10]);
        Directory.CreateDirectory(path);
        return path;
    }
}

public sealed class PrivacyRedactionTests
{
    private static readonly PrivacyGuard Guard = new();

    [Theory]
    [InlineData("電話は09012345678です", "PHONE", "09012345678")]
    [InlineData("call 08012345678 today", "PHONE", "08012345678")]
    [InlineData("携帯：０９０－１２３４－５６７８", "PHONE", "１２３４")]
    [InlineData("call +819012345678", "PHONE", "9012345678")]
    [InlineData("代表0312345678まで", "PHONE", "0312345678")]
    [InlineData("番号は123456789018です", "JP_MYNUMBER", "123456789018")]
    [InlineData("連絡先はkenji@example.co.jpです", "EMAIL", "kenji@example.co.jp")]
    [InlineData("token github_pat_11ABCDEFG0aBcDeFgHiJkL_mNoPqRsTuVwXyZ0123456789", "API_KEY", "github_pat_")]
    [InlineData("gho_16C7e42F292c6912E7710c838347Ae178B4a", "API_KEY", "gho_")]
    [InlineData("SLACK=xoxb-123456789012-abcdefGHIJKL", "API_KEY", "xoxb-")]
    [InlineData("aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "AWS_SECRET_KEY", "wJalrXUtnFEMI")]
    [InlineData("{\"SecretAccessKey\": \"wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\"}", "AWS_SECRET_KEY", "wJalrXUtnFEMI")]
    [InlineData("-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBg\n-----END PRIVATE KEY-----", "PRIVATE_KEY_HEADER", "MIIEvQ")]
    public void SecretsAndPersonalDataAreRedactedAndBlockCloud(string prompt, string rule, string leaked)
    {
        var res = Guard.Assess(prompt, strictLocalOnly: false);
        Assert.Contains(rule, res.DetectedPatterns);
        Assert.DoesNotContain(leaked, res.RedactedPrompt);
        Assert.Equal(SensitivityTier.SensitivePii, res.Tier);
        Assert.False(res.CloudPermitted);
    }

    [Theory]
    [InlineData("Compare the 2019-2023 roadmaps of Raft and Paxos research")]
    [InlineData("Explain commit 3f786850e387550fdab836ed7e6dc881de23001b")]
    [InlineData("Why is 1700000000 a Unix timestamp? π is 3.14159265358979")]
    [InlineData("日本語の文章を要約してください。")]
    public void OrdinaryPromptsAreLeftAlone(string prompt)
    {
        var res = Guard.Assess(prompt, strictLocalOnly: false);
        Assert.Empty(res.DetectedPatterns);
        Assert.Equal(prompt, res.RedactedPrompt);
    }

    [Fact]
    public void OnlyTheMatchedTextIsReplaced() =>
        Assert.Equal("Ａ社：[REDACTED_PHONE]、[REDACTED_EMAIL]まで",
            Guard.Assess("Ａ社：０９０－１２３４－５６７８、a@example.comまで").RedactedPrompt);

    [Fact]
    public void SecretsInInstructionsOrEarlierTurnsKeepTheRequestLocal()
    {
        var clean = Guard.Assess("Compare consensus protocols", strictLocalOnly: false);
        Assert.True(clean.CloudPermitted);
        Assert.True(Guard.IncludeSurroundingText(clean, ["You are concise.", null, "Earlier answer"]).CloudPermitted);

        var blocked = Guard.IncludeSurroundingText(clean, ["Sign as kenji@example.co.jp"]);
        Assert.False(blocked.CloudPermitted);
        Assert.Contains("EMAIL", blocked.DetectedPatterns);
        Assert.Equal(clean.RedactedPrompt, blocked.RedactedPrompt);
    }
}

public sealed class SourceKeyTests
{
    private static RagSourceInfo Doc(string key, string path, string sha = "a", string type = "doc") => new(key, path, type, sha, 1, "");

    [Fact]
    public void SameNamedFilesInDifferentFoldersGetDifferentKeys()
    {
        List<RagSourceInfo> known = [Doc("README.md", @"C:\a\README.md")];
        Assert.Equal("README.md", LocalRagEngine.ResolveSourceKey(known, @"c:\A\readme.md", "doc", "new"));

        string second = LocalRagEngine.ResolveSourceKey(known, @"C:\b\README.md", "doc", "b");
        Assert.Equal("b/README.md", second);
        known.Add(Doc(second, @"C:\b\README.md"));
        Assert.Equal("x/b/README.md", LocalRagEngine.ResolveSourceKey(known, @"C:\x\b\README.md", "doc", "c"));
        Assert.Equal("b/README.md", LocalRagEngine.ResolveSourceKey(known, @"C:\b\README.md", "doc", "changed"));
    }

    [Fact]
    public void MovedFilesKeepTheirKeyAndMeetingsNeverReplaceDocuments()
    {
        List<RagSourceInfo> known = [Doc("notes.md", @"C:\gone-" + Guid.NewGuid() + @"\notes.md", "same")];
        Assert.Equal("notes.md", LocalRagEngine.ResolveSourceKey(known, @"C:\new\notes.md", "doc", "same"));
        Assert.Equal("new/notes.md", LocalRagEngine.ResolveSourceKey(known, @"C:\new\notes.md", "doc", "different"));
        Assert.Equal("notes.md (2)", LocalRagEngine.ResolveSourceKey(known, "notes.md", "meeting", "same"));
    }
}

public sealed class VectorStoreTests
{
    private static List<RagChunkPayload> Chunks(string text, int n)
    {
        var rng = new Random(text.Length + n);
        return Enumerable.Range(0, n).Select(i =>
        {
            var v = Enumerable.Range(0, 384).Select(_ => (float)rng.NextDouble() - 0.5f).ToArray();
            float norm = MathF.Sqrt(v.Sum(x => x * x));
            return new RagChunkPayload(i, $"{text} {i}", v.Select(x => x / norm).ToArray());
        }).ToList();
    }

    private static void TwoWriters(IVectorStore a, IVectorStore b)
    {
        Parallel.Invoke(
            () => { for (int i = 0; i < 5; i++) Assert.Equal(8, a.UpsertSource($"a{i}.md", $@"C:\a{i}.md", "doc", "x", Chunks("alpha", 8)).Added); },
            () => { for (int i = 0; i < 5; i++) Assert.Equal(8, b.UpsertSource($"b{i}.md", $@"C:\b{i}.md", "doc", "x", Chunks("bravo", 8)).Added); });
        Assert.Equal(80, a.ChunkCount);
        Assert.Equal(80, b.ChunkCount);
        Assert.Equal(10, a.ListSources().Count);
        Assert.All(a.Search(null, "bravo", 5, "keyword").Hits, h => Assert.StartsWith("b", h.SourceFile));
        Assert.Equal(8, a.RemoveSource("b0.md"));
        Assert.Equal(72, b.ChunkCount);
    }

    [Fact]
    public void FallbackStore_TwoInstancesKeepEachOthersDocuments()
    {
        string dir = Temp.Dir();
        using var a = new InMemorySimdVectorStore(dir);
        using var b = new InMemorySimdVectorStore(dir);
        TwoWriters(a, b);
    }

    [Fact]
    public void FallbackStore_KeepsAnUnreadableIndexFileForRecovery()
    {
        string dir = Temp.Dir();
        File.WriteAllText(Path.Combine(dir, "rag_index_fallback.json"), "[{\"broken\":");
        using var store = new InMemorySimdVectorStore(dir);
        Assert.Equal(0, store.ChunkCount);
        store.UpsertSource("new.md", @"C:\new.md", "doc", "x", Chunks("new", 2));
        string kept = Assert.Single(Directory.GetFiles(dir, "*.corrupt-*"));
        Assert.Equal("[{\"broken\":", File.ReadAllText(kept));
    }

    [RequiresEpzeroFact]
    public void EpzeroStore_TwoProcessesKeepEachOthersDocuments()
    {
        string dir = Temp.Dir();
        using var a = new EpzeroVectorStore(dir);
        using var b = new EpzeroVectorStore(dir);
        Assert.True(a.IsEpzeroActive && b.IsEpzeroActive, a.StartError ?? b.StartError);
        TwoWriters(a, b);
    }

    [RequiresEpzeroFact]
    public void EpzeroStore_ReportsAFailedWriteAndKeepsTheOldVersion()
    {
        using var store = new EpzeroVectorStore(Temp.Dir());
        store.UpsertSource("a.md", @"C:\a.md", "doc", "x", Chunks("alpha", 4));
        Assert.Throws<VectorStoreException>(() =>
            store.UpsertSource("a.md", @"C:\a.md", "doc", "y", [new RagChunkPayload(0, "bad", new float[7])]));
        Assert.Equal(4, store.ChunkCount);
    }
}

public sealed class ModelTrustTests
{
    private readonly string _models = Temp.Dir();
    private readonly string _keys = Temp.Dir();
    private readonly ECDsa _key = ECDsa.Create(ECCurve.NamedCurves.nistP256);

    private static string Hash(string text) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text))).ToLowerInvariant();

    private void WriteCatalog(bool sign = true, string newline = "\r\n")
    {
        Directory.CreateDirectory(Path.Combine(_models, "llm"));
        File.WriteAllText(Path.Combine(_models, "llm", "model.onnx"), "graph");
        File.WriteAllText(Path.Combine(_models, "llm", "model.onnx.data"), "weights");
        File.WriteAllText(Path.Combine(_models, "llm", "genai_config.json"), """{"model":{"decoder":{"filename":"model.onnx"}}}""");
        string json = JsonSerializer.Serialize(new
        {
            catalog_version = "test",
            models = new[] { new { id = "m", file = "llm/model.onnx", directory = "llm", sha256 = Hash("graph"), weights_sha256 = Hash("weights") } }
        }, new JsonSerializerOptions { WriteIndented = true }).ReplaceLineEndings(newline);
        File.WriteAllText(Path.Combine(_models, "manifest.json"), json);
        if (sign)
        {
            byte[] sig = _key.SignData(ModelTrust.Canonicalize(Encoding.UTF8.GetBytes(json)), HashAlgorithmName.SHA256, DSASignatureFormat.Rfc3279DerSequence);
            File.WriteAllText(Path.Combine(_models, "manifest.sig"), Convert.ToBase64String(sig));
        }
    }

    private ModelCatalog Open(bool allowUnsigned = false) => new(_models, _keys, allowUnsigned);

    private void TrustKey()
    {
        string pem = Path.Combine(_models, "pub.pem");
        File.WriteAllText(pem, _key.ExportSubjectPublicKeyInfoPem());
        ModelTrust.TrustKey(pem, _keys);
    }

    [Theory]
    [InlineData("\r\n")]
    [InlineData("\n")]
    public void CommittedManifestIsSignedByThePinnedReleaseKey(string newline)
    {
        string root = ModelCatalog.ResolveModelsRoot();
        string json = File.ReadAllText(Path.Combine(root, "manifest.json")).ReplaceLineEndings(newline);
        string sig = File.ReadAllText(Path.Combine(root, "manifest.sig"));
        var (trust, detail) = ModelTrust.Evaluate(Encoding.UTF8.GetBytes(json), sig, _keys, allowUnsigned: false);
        Assert.True(trust == ManifestTrust.ReleaseKey, detail);
        Assert.Equal(ModelTrust.ReleasePublicKeyPem.ReplaceLineEndings("\n").Trim(),
            File.ReadAllText(Path.Combine(root, "manifest_pubkey.pem")).ReplaceLineEndings("\n").Trim());
    }

    [Fact]
    public void CatalogBuiltOnThisPcIsUsedInsteadOfThePublishedOneAndStillNeedsATrustedKey()
    {
        WriteCatalog();
        foreach (string ext in new[] { ".json", ".sig" })
            File.Move(Path.Combine(_models, "manifest" + ext), Path.Combine(_models, "manifest.local" + ext));
        File.WriteAllText(Path.Combine(_models, "manifest.json"), """{"catalog_version":"published","models":[]}""");
        using (var untrusted = Open())
        {
            Assert.Equal("test", untrusted.Manifest.CatalogVersion);
            Assert.Throws<ModelTrustException>(() => untrusted.EnsureTrusted("m"));
        }
        TrustKey();
        using (var trusted = Open())
        {
            Assert.Equal(ManifestTrust.LocalKey, trusted.Trust);
            trusted.EnsureTrusted("m");
        }
        File.AppendAllText(Path.Combine(_models, "manifest.local.json"), " ");
        using var changed = Open();
        Assert.Throws<ModelTrustException>(() => changed.EnsureTrusted("m"));
    }

    [Fact]
    public void ReplacingManifestSignatureAndPublicKeyTogetherIsRefused()
    {
        WriteCatalog();
        File.WriteAllText(Path.Combine(_models, "manifest_pubkey.pem"), _key.ExportSubjectPublicKeyInfoPem());
        using var catalog = Open();
        Assert.Equal(ManifestTrust.Untrusted, catalog.Trust);
        Assert.Throws<ModelTrustException>(() => catalog.EnsureTrusted("m"));
        Assert.Throws<ModelTrustException>(() => catalog.GetOrCreateSession("m", preferDirectMl: false));
        Assert.Throws<ModelTrustException>(() => new LocalSlmEngineProbe(_models, catalog).Load());
    }

    private sealed class LocalSlmEngineProbe(string models, ModelCatalog catalog)
    {
        public void Load()
        {
            string dir = Path.Combine(models, "qwen2.5-1.5b-directml-int4");
            Directory.CreateDirectory(dir);
            foreach (string f in new[] { "genai_config.json", "model.onnx", "model.onnx.data" }) File.WriteAllText(Path.Combine(dir, f), "{}");
            using var slm = new LocalSlmEngine(models, catalog.EnsureTrusted);
            slm.EnsureLoaded(LocalSlmEngine.FastModelId, preferDirectMl: false);
        }
    }

    [Theory]
    [InlineData("\r\n")]
    [InlineData("\n")]
    public void KeyTrustedOnThisPcIsAccepted(string newline)
    {
        WriteCatalog(newline: newline);
        TrustKey();
        using var catalog = Open();
        Assert.Equal(ManifestTrust.LocalKey, catalog.Trust);
        catalog.EnsureTrusted("m");
    }

    [Theory]
    [InlineData("model.onnx", "graph!")]
    [InlineData("model.onnx.data", "weightz")]
    [InlineData("genai_config.json", """{"model":{"decoder":{"filename":"../evil.onnx"}}}""")]
    public void ChangedFilesAreRefusedEvenAfterAnEarlierPass(string file, string content)
    {
        WriteCatalog();
        TrustKey();
        using var catalog = Open();
        catalog.EnsureTrusted("m");
        string path = Path.Combine(_models, "llm", file);
        File.WriteAllText(path, content);
        File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddSeconds(5));
        Assert.Throws<ModelTrustException>(() => catalog.EnsureTrusted("m"));
    }

    [Fact]
    public void UnsignedCatalogNeedsAnExplicitOptInAndStillChecksHashes()
    {
        WriteCatalog(sign: false);
        using (var refused = Open()) Assert.Equal(ManifestTrust.Untrusted, refused.Trust);
        using var catalog = Open(allowUnsigned: true);
        Assert.Equal(ManifestTrust.UnsignedAllowed, catalog.Trust);
        Assert.False(catalog.VerifyManifestSignature().Valid);
        catalog.EnsureTrusted("m");
        File.WriteAllText(Path.Combine(_models, "llm", "model.onnx"), "tampered");
        Assert.Throws<ModelTrustException>(() => catalog.EnsureTrusted("m"));
    }

    [Fact]
    public void PrivateKeysAreNotAcceptedAsTrustedKeys()
    {
        string pem = Path.Combine(_models, "priv.pem");
        File.WriteAllText(pem, _key.ExportPkcs8PrivateKeyPem());
        Assert.Throws<ArgumentException>(() => ModelTrust.TrustKey(pem, _keys));
        Assert.Empty(Directory.GetFiles(_keys));
    }

    [Fact]
    public void RollbackRestoresTheMatchingSignature()
    {
        WriteCatalog();
        TrustKey();
        ModelCatalog.StageAndPromoteManifest(_models, """{"catalog_version":"2","models":[{"id":"x"}]}""", "AAAA");
        using (var promoted = Open()) Assert.Equal(ManifestTrust.Untrusted, promoted.Trust);
        Assert.True(ModelCatalog.RollbackManifest(_models));
        using var restored = Open();
        Assert.Equal(ManifestTrust.LocalKey, restored.Trust);
    }
}

public sealed class PipeSecurityTests
{
    private static string NewName() => "Kairo.Test." + Guid.NewGuid().ToString("N");

    [Fact]
    public async Task PipeAdmitsOnlyTheCurrentUserAndTheClientAcceptsIt()
    {
        string name = NewName();
        await using var server = KairoPipeServer.CreateSecuredPipeServer(name, firstInstance: true);
        var acl = server.GetAccessControl();
        var me = WindowsIdentity.GetCurrent().User!;
        Assert.Equal(me, acl.GetOwner(typeof(SecurityIdentifier)));
        var rule = Assert.Single(acl.GetAccessRules(true, true, typeof(SecurityIdentifier)).Cast<PipeAccessRule>());
        Assert.Equal(me, rule.IdentityReference);
        Assert.Equal(AccessControlType.Allow, rule.AccessControlType);

        var serving = Task.Run(async () =>
        {
            await server.WaitForConnectionAsync();
            using var reader = new StreamReader(server, leaveOpen: true);
            await reader.ReadLineAsync();
            await using var writer = new StreamWriter(server, leaveOpen: true);
            await writer.WriteLineAsync(JsonSerializer.Serialize(new IpcReply("1", true, "pong")));
        });
        var reply = await new KairoPipeClient(name).SendSingleAsync(new IpcEnvelope("health", "1"), 5000);
        Assert.Equal("pong", reply!.PayloadJson);
        await serving;
    }

    [Fact]
    public void ASecondDaemonCannotShareThePipeName()
    {
        string name = NewName();
        using var first = KairoPipeServer.CreateSecuredPipeServer(name, firstInstance: true);
        using var next = KairoPipeServer.CreateSecuredPipeServer(name, firstInstance: false);
        Assert.ThrowsAny<Exception>(() => KairoPipeServer.CreateSecuredPipeServer(name, firstInstance: true).Dispose());
    }

    [Theory]
    [InlineData("bundle.zip", true)]
    [InlineData("\"bundle.zip\"", true)]
    [InlineData(null, true)]
    [InlineData(@"..\bundle.zip", false)]
    [InlineData(@"C:\Windows\bundle.zip", false)]
    [InlineData(@"sub\bundle.zip", false)]
    [InlineData("settings.json", false)]
    [InlineData("log.txt:x.zip", false)]
    public void DiagnosticsStayInTheLogFolder(string? requested, bool allowed)
    {
        string root = Path.Combine(Path.GetTempPath(), "kairo-logs");
        if (allowed)
            Assert.Equal(root, Path.GetDirectoryName(KairoPipeServer.ResolveDiagnosticsPath(root, requested)));
        else
            Assert.Throws<ArgumentException>(() => KairoPipeServer.ResolveDiagnosticsPath(root, requested));
    }
}
