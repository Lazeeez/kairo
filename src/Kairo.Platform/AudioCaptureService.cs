using System.Runtime.InteropServices;

namespace Kairo.Platform;

/// <summary>
/// Captures real 16 kHz mono PCM microphone audio via Windows WinMM (waveIn)
/// for both local Whisper transcription (float[] normalized PCM) and ONNX VAD CNN (40x48 log-mel).
/// Supports interactive Start/Stop recording for consumer usability.
/// </summary>
public sealed class AudioCaptureService : IDisposable
{
    public const int SampleRate = 16000;

    [StructLayout(LayoutKind.Sequential)]
    private struct WaveFormatEx
    {
        public ushort wFormatTag;
        public ushort nChannels;
        public uint nSamplesPerSec;
        public uint nAvgBytesPerSec;
        public ushort nBlockAlign;
        public ushort wBitsPerSample;
        public ushort cbSize;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WaveHdr
    {
        public IntPtr lpData;
        public uint dwBufferLength;
        public uint dwBytesRecorded;
        public IntPtr dwUser;
        public uint dwFlags;
        public uint dwLoops;
        public IntPtr lpNext;
        public IntPtr reserved;
    }

    [DllImport("winmm.dll")] private static extern uint waveInGetNumDevs();
    [DllImport("winmm.dll")] private static extern uint waveInOpen(out IntPtr hWaveIn, uint uDeviceID, ref WaveFormatEx lpFormat, IntPtr dwCallback, IntPtr dwInstance, uint fdwOpen);
    [DllImport("winmm.dll")] private static extern uint waveInPrepareHeader(IntPtr hWaveIn, ref WaveHdr lpWaveInHdr, uint uSize);
    [DllImport("winmm.dll")] private static extern uint waveInAddBuffer(IntPtr hWaveIn, ref WaveHdr lpWaveInHdr, uint uSize);
    [DllImport("winmm.dll")] private static extern uint waveInStart(IntPtr hWaveIn);
    [DllImport("winmm.dll")] private static extern uint waveInStop(IntPtr hWaveIn);
    [DllImport("winmm.dll")] private static extern uint waveInReset(IntPtr hWaveIn);
    [DllImport("winmm.dll")] private static extern uint waveInUnprepareHeader(IntPtr hWaveIn, ref WaveHdr lpWaveInHdr, uint uSize);
    [DllImport("winmm.dll")] private static extern uint waveInClose(IntPtr hWaveIn);

    private IntPtr _hWaveIn = IntPtr.Zero;
    private short[]? _buffer;
    private GCHandle _pin;
    private WaveHdr _hdr;
    private bool _recording;
    private DateTime _recordStartUtc;

    public bool HasMicrophone()
    {
        try { return waveInGetNumDevs() > 0; }
        catch { return false; }
    }

    public bool IsRecording => _recording;
    public double ElapsedSeconds => _recording ? (DateTime.UtcNow - _recordStartUtc).TotalSeconds : 0;

    /// <summary>
    /// Samples the latest ~64 ms (1024 samples) of the active recording buffer for real-time
    /// waveform metering and automatic silence end-pointing without stopping WinMM capture.
    /// </summary>
    public (double TailRms, float[] TailPcm512) SampleLiveTail()
    {
        if (!_recording || _buffer == null) return (0, Array.Empty<float>());
        int approxIdx = Math.Clamp((int)((DateTime.UtcNow - _recordStartUtc).TotalSeconds * SampleRate), 0, _buffer.Length);
        int start = Math.Max(0, approxIdx - 512);
        int count = Math.Min(512, approxIdx - start);
        if (count < 64) return (0, Array.Empty<float>());

        var tail = new float[512];
        double sumSq = 0;
        for (int i = 0; i < count; i++)
        {
            float v = _buffer[start + i] / 32768f;
            tail[i] = v;
            sumSq += v * v;
        }
        return (Math.Sqrt(sumSq / count), tail);
    }

    /// <summary>
    /// Returns a non-destructive PCM float snapshot of audio captured so far for live rolling captions.
    /// </summary>
    public float[] SnapshotRecordedPcmSoFar()
    {
        if (!_recording || _buffer == null) return Array.Empty<float>();
        int count = Math.Clamp((int)((DateTime.UtcNow - _recordStartUtc).TotalSeconds * SampleRate), 0, _buffer.Length);
        if (count < SampleRate / 2) return Array.Empty<float>();
        var result = new float[count];
        for (int i = 0; i < count; i++) result[i] = _buffer[i] / 32768f;
        return result;
    }

    public bool StartRecording(int maxSeconds = 20)
    {
        if (_recording || !HasMicrophone()) return false;

        var fmt = new WaveFormatEx
        {
            wFormatTag = 1,
            nChannels = 1,
            nSamplesPerSec = SampleRate,
            wBitsPerSample = 16,
            nBlockAlign = 2,
            nAvgBytesPerSec = SampleRate * 2,
            cbSize = 0
        };

        if (waveInOpen(out _hWaveIn, uint.MaxValue, ref fmt, IntPtr.Zero, IntPtr.Zero, 0) != 0 || _hWaveIn == IntPtr.Zero)
            return false;

        _buffer = new short[SampleRate * maxSeconds];
        _pin = GCHandle.Alloc(_buffer, GCHandleType.Pinned);
        _hdr = new WaveHdr
        {
            lpData = _pin.AddrOfPinnedObject(),
            dwBufferLength = (uint)(_buffer.Length * sizeof(short))
        };

        uint sz = (uint)Marshal.SizeOf<WaveHdr>();
        if (waveInPrepareHeader(_hWaveIn, ref _hdr, sz) != 0 ||
            waveInAddBuffer(_hWaveIn, ref _hdr, sz) != 0 ||
            waveInStart(_hWaveIn) != 0)
        {
            CleanupHandles();
            return false;
        }

        _recordStartUtc = DateTime.UtcNow;
        _recording = true;
        return true;
    }

    public (float[] PcmFloat16k, float[] MelSpec40x48, double RmsLevel) StopRecording()
    {
        if (!_recording || _buffer == null)
            return (Array.Empty<float>(), new float[40 * 48], 0);

        _recording = false;
        uint recordedBytes = 0;
        try
        {
            waveInStop(_hWaveIn);
            waveInReset(_hWaveIn);
            recordedBytes = _hdr.dwBytesRecorded;
            waveInUnprepareHeader(_hWaveIn, ref _hdr, (uint)Marshal.SizeOf<WaveHdr>());
        }
        catch { }

        int sampleCount = (int)(recordedBytes / sizeof(short));
        if (sampleCount <= 0)
        {
            double elapsedSec = Math.Clamp((DateTime.UtcNow - _recordStartUtc).TotalSeconds, 0.25, _buffer.Length / (double)SampleRate);
            sampleCount = Math.Min(_buffer.Length, (int)(elapsedSec * SampleRate));
        }

        var pcmShort = new short[sampleCount];
        Array.Copy(_buffer, pcmShort, sampleCount);
        CleanupHandles();

        var pcmFloat = new float[sampleCount];
        double sumSq = 0;
        for (int i = 0; i < sampleCount; i++)
        {
            float v = pcmShort[i] / 32768f;
            pcmFloat[i] = v;
            sumSq += v * v;
        }
        double rms = sampleCount > 0 ? Math.Sqrt(sumSq / sampleCount) : 0;
        float[] mel = ComputeMelSpectrogram40x48(pcmShort);
        return (pcmFloat, mel, rms);
    }

    public static float[] ComputeMelSpectrogram40x48(short[] pcm)
    {
        const int bins = 40, frames = 48;
        var spec = new float[bins * frames];
        if (pcm.Length < frames) return spec;

        int step = Math.Max(1, pcm.Length / frames);
        int win = Math.Min(256, Math.Max(64, step));
        float maxVal = 1e-5f;

        for (int f = 0; f < frames; f++)
        {
            int start = Math.Min(f * step, pcm.Length - win);
            for (int b = 0; b < bins; b++)
            {
                double melMin = 2595.0 * Math.Log10(1.0 + 120.0 / 700.0);
                double melMax = 2595.0 * Math.Log10(1.0 + 7000.0 / 700.0);
                double mel = melMin + (melMax - melMin) * (b / (double)(bins - 1));
                double freq = 700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0);
                double omega = 2.0 * Math.PI * freq / SampleRate;

                double re = 0, im = 0;
                for (int n = 0; n < win; n++)
                {
                    double w = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * n / (win - 1));
                    double s = (pcm[start + n] / 32768.0) * w;
                    re += s * Math.Cos(omega * n);
                    im -= s * Math.Sin(omega * n);
                }
                float mag = (float)Math.Log(1.0 + Math.Sqrt(re * re + im * im));
                spec[b * frames + f] = mag;
                if (mag > maxVal) maxVal = mag;
            }
        }

        for (int i = 0; i < spec.Length; i++)
            spec[i] = Math.Clamp(spec[i] / maxVal, 0f, 1f);
        return spec;
    }

    private void CleanupHandles()
    {
        if (_hWaveIn != IntPtr.Zero)
        {
            try { waveInClose(_hWaveIn); } catch { }
            _hWaveIn = IntPtr.Zero;
        }
        if (_pin.IsAllocated) _pin.Free();
        _buffer = null;
    }

    public void Dispose()
    {
        if (_recording) StopRecording();
        else CleanupHandles();
    }
}
