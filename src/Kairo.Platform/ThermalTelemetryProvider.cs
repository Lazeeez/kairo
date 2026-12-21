using System.Runtime.InteropServices;

namespace Kairo.Platform;

public sealed record GpuThermalSnapshot(
    bool Available,
    double TemperatureCelsius,
    double PowerWatts,
    int UtilizationPercent,
    string Source);

/// <summary>
/// Reads live GPU temperature (°C), power draw (W), and compute utilization (%) directly
/// from NVIDIA Management Library (nvml.dll) via P/Invoke, with graceful non-NVIDIA fallback.
/// </summary>
public sealed class ThermalTelemetryProvider
{
    private const uint NvmlTemperatureGpu = 0;

    [StructLayout(LayoutKind.Sequential)]
    private struct NvmlUtilization
    {
        public uint Gpu;
        public uint Memory;
    }

    [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvmlInit_v2();

    [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvmlDeviceGetHandleByIndex_v2(uint index, out IntPtr device);

    [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvmlDeviceGetTemperature(IntPtr device, uint sensorType, out uint temp);

    [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvmlDeviceGetPowerUsage(IntPtr device, out uint milliWatts);

    [DllImport("nvml.dll", CallingConvention = CallingConvention.Cdecl)]
    private static extern int nvmlDeviceGetUtilizationRates(IntPtr device, out NvmlUtilization utilization);

    private static bool _initialized;
    private static bool _initFailed;
    private static readonly object InitLock = new();

    public GpuThermalSnapshot Sample()
    {
        if (_initFailed)
            return new GpuThermalSnapshot(false, 0, 0, 0, "Unavailable");

        try
        {
            if (!_initialized)
            {
                lock (InitLock)
                {
                    if (!_initialized && !_initFailed)
                    {
                        if (nvmlInit_v2() == 0) _initialized = true;
                        else { _initFailed = true; return new GpuThermalSnapshot(false, 0, 0, 0, "NVML init failed"); }
                    }
                }
            }

            if (nvmlDeviceGetHandleByIndex_v2(0, out IntPtr dev) != 0 || dev == IntPtr.Zero)
                return new GpuThermalSnapshot(false, 0, 0, 0, "No NVML GPU");

            double tempC = 0;
            if (nvmlDeviceGetTemperature(dev, NvmlTemperatureGpu, out uint t) == 0)
                tempC = t;

            double watts = 0;
            if (nvmlDeviceGetPowerUsage(dev, out uint mw) == 0)
                watts = Math.Round(mw / 1000.0, 1);

            int util = 0;
            if (nvmlDeviceGetUtilizationRates(dev, out var u) == 0)
                util = (int)u.Gpu;

            return new GpuThermalSnapshot(true, tempC, watts, util, "NVML");
        }
        catch (DllNotFoundException)
        {
            _initFailed = true;
            return new GpuThermalSnapshot(false, 0, 0, 0, "Non-NVIDIA GPU");
        }
        catch
        {
            return new GpuThermalSnapshot(false, 0, 0, 0, "Telemetry unavailable");
        }
    }
}
