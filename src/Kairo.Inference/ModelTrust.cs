using System.Security.Cryptography;
using Kairo.Core;

namespace Kairo.Inference;

public enum ManifestTrust
{
    /// <summary>No acceptable signature. Models listed in this manifest are not loaded.</summary>
    Untrusted,
    /// <summary>Signed by the Kairo release key that is compiled into this binary.</summary>
    ReleaseKey,
    /// <summary>Signed by a key the user explicitly trusted on this PC (<c>kairo trust-key</c>).</summary>
    LocalKey,
    /// <summary>Not verified; allowed because <c>KAIRO_ALLOW_UNSIGNED_MODELS=1</c> is set.</summary>
    UnsignedAllowed
}

/// <summary>A model file or its manifest failed verification, so the model was not loaded.</summary>
public sealed class ModelTrustException(string message) : Exception(message);

/// <summary>
/// Decides whether a model manifest may be used. The deciding keys live outside the models folder:
/// whoever can replace the models could also replace a public key stored next to them.
/// </summary>
public static class ModelTrust
{
    public const string AllowUnsignedVariable = "KAIRO_ALLOW_UNSIGNED_MODELS";

    /// <summary>Same key as <c>models/manifest_pubkey.pem</c>, which is only there for other tools.</summary>
    public const string ReleasePublicKeyPem = """
        -----BEGIN PUBLIC KEY-----
        MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEhNynhPNWAsMSoCUeIhzlqqycDI8e
        B4N+2pxUbYl5e0ICCTdC5u/w3fzi0jez4WpMH5pFy54qNyvrYh6Xj4I/NA==
        -----END PUBLIC KEY-----
        """;

    public static string DefaultTrustedKeysDirectory => Path.Combine(KairoPaths.DataDirectory, "trusted-keys");

    public static (ManifestTrust Trust, string Detail) Evaluate(
        byte[] manifest, string? signatureBase64, string? trustedKeysDirectory = null, bool? allowUnsigned = null)
    {
        var (trust, detail) = CheckSignature(manifest, signatureBase64, trustedKeysDirectory ?? DefaultTrustedKeysDirectory);
        if (trust != ManifestTrust.Untrusted) return (trust, detail);

        bool allow = allowUnsigned ?? Environment.GetEnvironmentVariable(AllowUnsignedVariable) == "1";
        return allow
            ? (ManifestTrust.UnsignedAllowed, $"{detail} Allowed anyway because {AllowUnsignedVariable}=1.")
            : (ManifestTrust.Untrusted, detail);
    }

    private static (ManifestTrust, string) CheckSignature(byte[] manifest, string? signatureBase64, string keysDirectory)
    {
        if (string.IsNullOrWhiteSpace(signatureBase64))
            return (ManifestTrust.Untrusted, "The model manifest is not signed (its .sig file is missing).");

        byte[] signature;
        try { signature = Convert.FromBase64String(signatureBase64.Trim()); }
        catch (FormatException) { return (ManifestTrust.Untrusted, "The manifest signature is not valid Base64."); }

        byte[] canonical = Canonicalize(manifest);
        if (Verifies(ReleasePublicKeyPem, canonical, signature))
            return (ManifestTrust.ReleaseKey, "ECDSA P-256 signature valid (Kairo release key)");

        if (Directory.Exists(keysDirectory))
        {
            foreach (string file in Directory.EnumerateFiles(keysDirectory, "*.pem"))
            {
                if (Verifies(File.ReadAllText(file), canonical, signature))
                    return (ManifestTrust.LocalKey, $"ECDSA P-256 signature valid (key trusted on this PC: {Path.GetFileName(file)})");
            }
        }
        return (ManifestTrust.Untrusted,
            "The manifest signature does not match the Kairo release key or any key trusted on this PC. " +
            "If you built these models yourself, run: kairo trust-key models/manifest_pubkey.local.pem");
    }

    /// <summary>Adds a public key to the keys trusted on this PC. Returns the stored file.</summary>
    public static string TrustKey(string pemPath, string? trustedKeysDirectory = null)
    {
        string pem = File.ReadAllText(pemPath);
        if (pem.Contains("PRIVATE KEY", StringComparison.Ordinal))
            throw new ArgumentException("That file holds a private key. Pass the public key instead.");
        using var ecdsa = ECDsa.Create();
        try { ecdsa.ImportFromPem(pem); }
        catch (Exception ex) when (ex is ArgumentException or CryptographicException)
        {
            throw new ArgumentException($"Not an ECDSA public key in PEM format: {pemPath}", ex);
        }

        string dir = trustedKeysDirectory ?? DefaultTrustedKeysDirectory;
        Directory.CreateDirectory(dir);
        string fingerprint = Convert.ToHexString(SHA256.HashData(ecdsa.ExportSubjectPublicKeyInfo()))[..16].ToLowerInvariant();
        string target = Path.Combine(dir, $"{fingerprint}.pem");
        File.WriteAllText(target, ecdsa.ExportSubjectPublicKeyInfoPem());
        return target;
    }

    /// <summary>
    /// Signatures cover the text with CRLF line endings, so Git's line-ending conversion does not
    /// break them. (A raw line break cannot occur inside a JSON string, so the meaning is the same.)
    /// </summary>
    public static byte[] Canonicalize(byte[] text)
    {
        var result = new List<byte>(text.Length + 1024);
        for (int i = 0; i < text.Length; i++)
        {
            if (text[i] == '\n' && (i == 0 || text[i - 1] != '\r')) result.Add((byte)'\r');
            result.Add(text[i]);
        }
        return [.. result];
    }

    private static bool Verifies(string publicKeyPem, byte[] data, byte[] signature)
    {
        try
        {
            using var ecdsa = ECDsa.Create();
            ecdsa.ImportFromPem(publicKeyPem);
            return ecdsa.VerifyData(data, signature, HashAlgorithmName.SHA256, DSASignatureFormat.Rfc3279DerSequence);
        }
        catch (Exception ex) when (ex is ArgumentException or CryptographicException)
        {
            return false;
        }
    }
}
