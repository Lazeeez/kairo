using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace Kairo.Platform;

/// <summary>
/// Dual-Channel WASAPI Loopback + Microphone Audio Capture with per-channel
/// speech-pause utterance endpointing:
///   - Channel 1 ("Meeting"): Windows System Audio (Teams, Zoom, Meet, Browser)
///   - Channel 2 ("You"): Local Microphone
/// Instead of blindly slicing mid-word every N seconds, each channel runs an independent
/// pre-roll + silence-pause endpointer and emits complete spoken utterances cleanly tagged
/// as "You" or "Meeting" for Silero VAD v5 + Whisper EN/JA transcription.
/// </summary>
public sealed class WasapiLoopbackService : IDisposable
{
    public const int TargetSampleRate = 16000;
    private const int PollIntervalMs = 250;
    private const int SilenceEndpointMs = 750;
    private const int MaxUtteranceSamples = TargetSampleRate * 10; // 10 s cap for monologues
    private const int MinUtteranceSamples = TargetSampleRate / 2;  // 0.5 s minimum
    private const int PreRollSamples = TargetSampleRate / 3;       // 0.33 s pre-roll so word onset isn't clipped
    private const double SpeechRmsThreshold = 0.008;

    private sealed class ChannelEndpointState
    {
        public required string Label { get; init; }
        public readonly object Lock = new();
        public readonly List<float> Incoming = [];
        public readonly List<float> Utterance = [];
        public readonly Queue<float> PreRoll = new();
        public bool InSpeech;
        public int TrailingSilenceMs;
    }

    private WasapiLoopbackCapture? _loopback;
    private WasapiCapture? _mic;
    private readonly ChannelEndpointState _loopbackState = new() { Label = "Meeting" };
    private readonly ChannelEndpointState _micState = new() { Label = "You" };
    private Timer? _pollTimer;
    private int _polling;
    private volatile bool _running;

    public bool IsRunning => _running;
    public event Action<float[], double, string>? OnAudioChunkReady; // (pcm16k, rms, speakerLabel)

    private static readonly Guid MediaSubtypeIeeeFloat = new("00000003-0000-0010-8000-00aa00389b71");

    public static bool IsIeeeFloatFormat(WaveFormat format)
    {
        if (format.Encoding == WaveFormatEncoding.IeeeFloat)
            return true;
        if (format is WaveFormatExtensible ext)
            return ext.SubFormat == MediaSubtypeIeeeFloat;
        return false;
    }

    public (bool Started, string StatusMessage) Start(bool includeMicrophone = true, int chunkSeconds = 5)
    {
        if (_running) return (true, "Meeting capture already active.");

        try
        {
            ResetState(_loopbackState);
            ResetState(_micState);

            _loopback = new WasapiLoopbackCapture();
            int lbRate = _loopback.WaveFormat.SampleRate;
            int lbCh = _loopback.WaveFormat.Channels;
            bool lbFloat = IsIeeeFloatFormat(_loopback.WaveFormat);

            _loopback.DataAvailable += (_, e) =>
            {
                if (e.BytesRecorded <= 0) return;
                var mono16 = ConvertToMono16k(e.Buffer, e.BytesRecorded, lbRate, lbCh, lbFloat);
                lock (_loopbackState.Lock) _loopbackState.Incoming.AddRange(mono16);
            };
            _loopback.StartRecording();

            string micNote = "System audio [Meeting] only";
            if (includeMicrophone)
            {
                try
                {
                    _mic = new WasapiCapture();
                    int mRate = _mic.WaveFormat.SampleRate;
                    int mCh = _mic.WaveFormat.Channels;
                    bool mFloat = IsIeeeFloatFormat(_mic.WaveFormat);
                    _mic.DataAvailable += (_, e) =>
                    {
                        if (e.BytesRecorded <= 0) return;
                        var mono16 = ConvertToMono16k(e.Buffer, e.BytesRecorded, mRate, mCh, mFloat);
                        lock (_micState.Lock) _micState.Incoming.AddRange(mono16);
                    };
                    _mic.StartRecording();
                    micNote = "Dual-Channel [Meeting] Loopback + [You] Mic with pause endpointing";
                }
                catch
                {
                    _mic?.Dispose();
                    _mic = null;
                    micNote = "System audio [Meeting] (no mic detected)";
                }
            }

            _running = true;
            _pollTimer = new Timer(_ => PollChannels(), null, PollIntervalMs, PollIntervalMs);
            return (true, $"Recording locally: {micNote}");
        }
        catch (Exception ex)
        {
            Stop();
            return (false, $"WASAPI Loopback init failed: {ex.Message}");
        }
    }

    public void Stop()
    {
        _running = false;
        var timer = Interlocked.Exchange(ref _pollTimer, null);
        if (timer != null)
        {
            try
            {
                using var waitHandle = new ManualResetEvent(false);
                if (timer.Dispose(waitHandle))
                    waitHandle.WaitOne(1000);
            }
            catch
            {
                try { timer.Dispose(); } catch { }
            }
        }

        try { _loopback?.StopRecording(); _loopback?.Dispose(); } catch { }
        try { _mic?.StopRecording(); _mic?.Dispose(); } catch { }
        _loopback = null;
        _mic = null;

        FlushRemaining(_loopbackState);
        FlushRemaining(_micState);
    }

    private void PollChannels()
    {
        if (!_running) return;
        if (Interlocked.Exchange(ref _polling, 1) == 1) return;
        try
        {
            ProcessChannel(_loopbackState);
            ProcessChannel(_micState);
        }
        finally
        {
            Volatile.Write(ref _polling, 0);
        }
    }

    private void ProcessChannel(ChannelEndpointState ch)
    {
        float[]? toEmit = null;
        double emitRms = 0;

        lock (ch.Lock)
        {
            if (ch.Incoming.Count == 0) return;
            var slice = ch.Incoming.ToArray();
            ch.Incoming.Clear();

            double rms = ComputeRms(slice);
            bool isSpeech = rms >= SpeechRmsThreshold;

            if (isSpeech)
            {
                if (!ch.InSpeech)
                {
                    ch.InSpeech = true;
                    ch.TrailingSilenceMs = 0;
                    // Prepend pre-roll so the start of the first syllable is preserved
                    while (ch.PreRoll.Count > 0) ch.Utterance.Add(ch.PreRoll.Dequeue());
                }
                ch.Utterance.AddRange(slice);
                ch.TrailingSilenceMs = 0;

                if (ch.Utterance.Count >= MaxUtteranceSamples)
                    (toEmit, emitRms) = TakeUtteranceLocked(ch);
            }
            else if (ch.InSpeech)
            {
                ch.Utterance.AddRange(slice);
                ch.TrailingSilenceMs += (int)(slice.Length * 1000.0 / TargetSampleRate);
                if (ch.TrailingSilenceMs >= SilenceEndpointMs || ch.Utterance.Count >= MaxUtteranceSamples)
                    (toEmit, emitRms) = TakeUtteranceLocked(ch);
            }
            else
            {
                // Keep rolling pre-roll buffer during silence
                foreach (float s in slice)
                {
                    ch.PreRoll.Enqueue(s);
                    while (ch.PreRoll.Count > PreRollSamples) ch.PreRoll.Dequeue();
                }
            }
        }

        if (toEmit != null)
            OnAudioChunkReady?.Invoke(toEmit, emitRms, ch.Label);
    }

    private void FlushRemaining(ChannelEndpointState ch)
    {
        float[]? toEmit = null;
        double emitRms = 0;

        lock (ch.Lock)
        {
            if (ch.Incoming.Count > 0)
            {
                ch.Utterance.AddRange(ch.Incoming);
                ch.Incoming.Clear();
            }

            if (ch.InSpeech && ch.Utterance.Count >= MinUtteranceSamples)
            {
                (toEmit, emitRms) = TakeUtteranceLocked(ch);
            }
            else
            {
                ch.Utterance.Clear();
                ch.PreRoll.Clear();
                ch.InSpeech = false;
                ch.TrailingSilenceMs = 0;
            }
        }

        if (toEmit != null)
            OnAudioChunkReady?.Invoke(toEmit, emitRms, ch.Label);
    }

    private static (float[]? Pcm, double Rms) TakeUtteranceLocked(ChannelEndpointState ch)
    {
        var pcm = ch.Utterance.ToArray();
        ch.Utterance.Clear();
        ch.InSpeech = false;
        ch.TrailingSilenceMs = 0;

        if (pcm.Length < MinUtteranceSamples) return (null, 0);
        return (pcm, ComputeRms(pcm));
    }

    private static void ResetState(ChannelEndpointState ch)
    {
        lock (ch.Lock)
        {
            ch.Incoming.Clear();
            ch.Utterance.Clear();
            ch.PreRoll.Clear();
            ch.InSpeech = false;
            ch.TrailingSilenceMs = 0;
        }
    }

    private static double ComputeRms(float[] samples)
    {
        if (samples.Length == 0) return 0;
        double sumSq = 0;
        for (int i = 0; i < samples.Length; i++) sumSq += samples[i] * samples[i];
        return Math.Sqrt(sumSq / samples.Length);
    }

    private static float[] ConvertToMono16k(byte[] buffer, int bytesRecorded, int srcRate, int channels, bool isFloat)
    {
        int bytesPerSample = isFloat ? 4 : 2;
        int frameBytes = bytesPerSample * Math.Max(1, channels);
        int frames = bytesRecorded / frameBytes;
        if (frames <= 0) return Array.Empty<float>();

        var mono = new float[frames];
        for (int f = 0; f < frames; f++)
        {
            float sum = 0;
            for (int c = 0; c < channels; c++)
            {
                int offset = f * frameBytes + c * bytesPerSample;
                sum += isFloat
                    ? BitConverter.ToSingle(buffer, offset)
                    : BitConverter.ToInt16(buffer, offset) / 32768f;
            }
            mono[f] = sum / channels;
        }

        if (srcRate == TargetSampleRate) return mono;

        double ratio = srcRate / (double)TargetSampleRate;
        int outLen = Math.Max(1, (int)(frames / ratio));
        var resampled = new float[outLen];
        for (int i = 0; i < outLen; i++)
        {
            double pos = i * ratio;
            int idx = (int)pos;
            double frac = pos - idx;
            float s0 = mono[Math.Min(idx, frames - 1)];
            float s1 = mono[Math.Min(idx + 1, frames - 1)];
            resampled[i] = (float)(s0 + (s1 - s0) * frac);
        }
        return resampled;
    }

    public void Dispose() => Stop();
}
