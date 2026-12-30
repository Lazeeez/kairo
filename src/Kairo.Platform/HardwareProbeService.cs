using System.Diagnostics;
using System.Net.NetworkInformation;
using System.Runtime.InteropServices;
using Kairo.Core;

namespace Kairo.Platform;

public sealed class HardwareProbeService
{
    [StructLayout(LayoutKind.Sequential)]
    private struct SystemPowerStatus
    {
        public byte ACLineStatus;
        public byte BatteryFlag;
        public byte BatteryLifePercent;
        public byte SystemStatusFlag;
        public int BatteryLifeTime;
        public int BatteryFullLifeTime;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
    private struct MemoryStatusEx
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct DxgiAdapterDesc1
    {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst = 128)]
        public string Description;
        public uint VendorId;
        public uint DeviceId;
        public uint SubSysId;
        public uint Revision;
        public UIntPtr DedicatedVideoMemory;
        public UIntPtr DedicatedSystemMemory;
        public UIntPtr SharedSystemMemory;
        public long AdapterLuid;
        public uint Flags;
    }

    [ComImport, Guid("770aae78-f26f-4dba-a829-253c83d1b387"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDxgiFactory1
    {
        void SetPrivateData();
        void SetPrivateDataInterface();
        void GetPrivateData();
        void GetParent();
        [PreserveSig] int EnumAdapters(uint adapter, out IntPtr ppAdapter);
        void MakeWindowAssociation();
        void GetWindowAssociation();
        void CreateSwapChain();
        void CreateSoftwareAdapter();
        [PreserveSig] int EnumAdapters1(uint adapter, out IntPtr ppAdapter);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct DxgiQueryVideoMemoryInfo
    {
        public ulong Budget;
        public ulong CurrentUsage;
        public ulong AvailableForReservation;
        public ulong CurrentReservation;
    }

    [ComImport, Guid("645967a4-1392-4310-a798-8053ce3e93fd"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IDxgiAdapter3
    {
        // IDXGIObject (4)
        void SetPrivateData();
        void SetPrivateDataInterface();
        void GetPrivateData();
        void GetParent();
        // IDXGIAdapter (3)
        void EnumOutputs();
        void GetDesc();
        void CheckInterfaceSupport();
        // IDXGIAdapter1 (1)
        [PreserveSig] int GetDesc1(out DxgiAdapterDesc1 pDesc);
        // IDXGIAdapter2 (1)
        void GetDesc2();
        // IDXGIAdapter3 (5)
        void RegisterHardwareContentProtectionTeardownStatusEvent();
        void UnregisterHardwareContentProtectionTeardownStatus();
        [PreserveSig] int QueryVideoMemoryInfo(uint nodeIndex, uint memorySegmentGroup, out DxgiQueryVideoMemoryInfo pVideoMemoryInfo);
        void SetVideoMemoryReservation();
        void RegisterVideoMemoryBudgetChangeNotificationEvent();
    }

    [DllImport("kernel32.dll")]
    private static extern bool GetSystemPowerStatus(out SystemPowerStatus status);

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    private static extern bool GlobalMemoryStatusEx(ref MemoryStatusEx buffer);

    [DllImport("dxgi.dll")]
    private static extern int CreateDXGIFactory1(ref Guid riid, out IDxgiFactory1 factory);

    private enum QueryUserNotificationState
    {
        NotPresent = 1,
        Busy = 2,
        RunningD3DFullScreen = 3,
        PresentationMode = 4,
        AcceptsNotifications = 5,
        QuietTime = 6,
        App = 7
    }

    [DllImport("shell32.dll")]
    private static extern int SHQueryUserNotificationState(out QueryUserNotificationState pquns);

    private readonly ThermalTelemetryProvider _thermal = new();

    public HardwareSnapshot Sample()
    {
        bool onAc = true;
        int battery = 100;
        bool saver = false;
        if (GetSystemPowerStatus(out var pwr))
        {
            onAc = pwr.ACLineStatus != 0;
            battery = pwr.BatteryLifePercent <= 100 ? pwr.BatteryLifePercent : 100;
            saver = pwr.SystemStatusFlag == 1;
        }

        double totalRam = 16384, availRam = 8192;
        var mem = new MemoryStatusEx { dwLength = (uint)Marshal.SizeOf<MemoryStatusEx>() };
        if (GlobalMemoryStatusEx(ref mem))
        {
            totalRam = Math.Round(mem.ullTotalPhys / (1024.0 * 1024.0), 1);
            availRam = Math.Round(mem.ullAvailPhys / (1024.0 * 1024.0), 1);
        }

        var (gpuName, vendorId, vramMb, vramBudgetMb, vramUsageMb, availVramMb, dmlOk, npuOk) = ProbeDxgi();
        var therm = _thermal.Sample();

        bool online = false;
        try { online = NetworkInterface.GetIsNetworkAvailable(); } catch { }

        double wsMb = Math.Round(Process.GetCurrentProcess().WorkingSet64 / (1024.0 * 1024.0), 2);

        // Multi-silicon Execution Provider capability discovery
        var eps = new List<string>();
        string arch = RuntimeInformation.ProcessArchitecture.ToString();
        if (npuOk && arch.Equals("Arm64", StringComparison.OrdinalIgnoreCase))
            eps.Add("QnnExecutionProvider");
        if (npuOk && arch.Equals("X64", StringComparison.OrdinalIgnoreCase))
            eps.Add("OpenVINOExecutionProvider");
        if (dmlOk)
            eps.Add("DmlExecutionProvider");
        eps.Add("CPUExecutionProvider");

        var (isFullscreen, fsLabel) = ProbeFullscreenState();

        return new HardwareSnapshot(
            Environment.OSVersion.VersionString,
            arch,
            Environment.ProcessorCount,
            totalRam,
            availRam,
            gpuName,
            vendorId,
            vramMb,
            dmlOk,
            npuOk,
            onAc,
            battery,
            saver,
            online,
            wsMb,
            DateTimeOffset.UtcNow,
            vramBudgetMb,
            vramUsageMb,
            availVramMb,
            therm.TemperatureCelsius,
            therm.PowerWatts,
            therm.UtilizationPercent,
            eps,
            isFullscreen,
            fsLabel);
    }

    private static (bool IsFullscreen, string Label) ProbeFullscreenState()
    {
        try
        {
            if (SHQueryUserNotificationState(out var state) == 0)
            {
                return state switch
                {
                    QueryUserNotificationState.RunningD3DFullScreen => (true, "Direct3D Fullscreen / Game"),
                    QueryUserNotificationState.Busy => (true, "Fullscreen / Busy App"),
                    QueryUserNotificationState.PresentationMode => (true, "Presentation Mode"),
                    QueryUserNotificationState.QuietTime => (false, "Quiet Hours"),
                    QueryUserNotificationState.NotPresent => (false, "User Away / Locked"),
                    _ => (false, "Desktop")
                };
            }
        }
        catch { }
        return (false, "Desktop");
    }

    private static (string GpuName, uint VendorId, double VramMb, double BudgetMb, double UsageMb, double AvailMb, bool DmlOk, bool NpuOk) ProbeDxgi()
    {
        string bestName = "CPU-Only (No Hardware DXGI Adapter)";
        uint bestVendor = 0;
        double bestVram = 0, bestBudget = 0, bestUsage = 0, bestAvail = 0;
        bool hasGpu = false;
        bool npu = false;

        try
        {
            var guid = new Guid("770aae78-f26f-4dba-a829-253c83d1b387");
            if (CreateDXGIFactory1(ref guid, out var factory) == 0 && factory != null)
            {
                try
                {
                    var iidAdapter3 = new Guid("645967a4-1392-4310-a798-8053ce3e93fd");
                    for (uint i = 0; i < 8; i++)
                    {
                        if (factory.EnumAdapters1(i, out IntPtr adapterPtr) != 0 || adapterPtr == IntPtr.Zero)
                            break;
                        try
                        {
                            if (Marshal.QueryInterface(adapterPtr, ref iidAdapter3, out IntPtr adapter3Ptr) == 0 && adapter3Ptr != IntPtr.Zero)
                            {
                                try
                                {
                                    var adapter3 = (IDxgiAdapter3)Marshal.GetObjectForIUnknown(adapter3Ptr);
                                    try
                                    {
                                        if (adapter3.GetDesc1(out var desc) == 0)
                                        {
                                            bool software = (desc.Flags & 2u) != 0;
                                            string name = desc.Description?.Trim() ?? "Unknown GPU";
                                            if (name.Contains("NPU", StringComparison.OrdinalIgnoreCase) ||
                                                name.Contains("AI Boost", StringComparison.OrdinalIgnoreCase))
                                                npu = true;

                                            if (!software)
                                            {
                                                double vram = Math.Round(desc.DedicatedVideoMemory.ToUInt64() / (1024.0 * 1024.0), 1);
                                                double budget = vram, usage = 0, avail = vram;
                                                if (adapter3.QueryVideoMemoryInfo(0, 0 /* LOCAL */, out var memInfo) == 0)
                                                {
                                                    budget = Math.Round(memInfo.Budget / (1024.0 * 1024.0), 1);
                                                    usage = Math.Round(memInfo.CurrentUsage / (1024.0 * 1024.0), 1);
                                                    avail = Math.Round(Math.Max(0, budget - usage), 1);
                                                }

                                                if (!hasGpu || vram > bestVram)
                                                {
                                                    hasGpu = true;
                                                    bestName = name;
                                                    bestVendor = desc.VendorId;
                                                    bestVram = vram;
                                                    bestBudget = budget;
                                                    bestUsage = usage;
                                                    bestAvail = avail;
                                                }
                                            }
                                        }
                                    }
                                    finally { Marshal.ReleaseComObject(adapter3); }
                                }
                                finally { Marshal.Release(adapter3Ptr); }
                            }
                        }
                        finally { Marshal.Release(adapterPtr); }
                    }
                }
                finally { Marshal.ReleaseComObject(factory); }
            }
        }
        catch { }

        return (bestName, bestVendor, bestVram, bestBudget, bestUsage, bestAvail, hasGpu, npu);
    }
}
