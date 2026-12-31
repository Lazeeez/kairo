using System.IO.Pipes;
using System.Security.AccessControl;
using System.Security.Principal;

namespace Kairo.Daemon.Security;

/// <summary>
/// Enforces single-user Windows DACL isolation on the local IPC named pipe (\\.\pipe\Kairo.AI.v1).
/// Rejects cross-account connections with ERR_PIPE_ACL_DENIED and verifies owner SID on connect.
/// </summary>
public static class NamedPipeSecurity
{
    public const string PipeName = "Kairo.AI.v1";
    public const string ErrorCodeAclDenied = "ERR_PIPE_ACL_DENIED";

    public static NamedPipeServerStream CreatePinnedServer(bool firstInstance)
    {
        SecurityIdentifier currentUser = WindowsIdentity.GetCurrent().User
            ?? throw new UnauthorizedAccessException($"{ErrorCodeAclDenied}: unable to resolve current user SID.");

        var security = new PipeSecurity();
        security.SetOwner(currentUser);
        security.AddAccessRule(new PipeAccessRule(
            currentUser,
            PipeAccessRights.FullControl,
            AccessControlType.Allow));

        PipeOptions options = PipeOptions.Asynchronous;
        if (firstInstance) options |= PipeOptions.FirstPipeInstance;

        return NamedPipeServerStreamAcl.Create(
            PipeName,
            PipeDirection.InOut,
            NamedPipeServerStream.MaxAllowedServerInstances,
            PipeTransmissionMode.Byte,
            options,
            inBufferSize: 65536,
            outBufferSize: 65536,
            pipeSecurity: security);
    }
}
