// Measurement logic for the engine check (Phase 6 step 1, which replaces the Phase 5 gate).
// It has no Flutter or plugin calls besides the option objects, and takes a clock, so it can be tested.
// The stream classes come from our fixed copy (lib/whisper_stream.dart), not from the plugin.
import 'dart:math' as math;

import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart'
    hide WhisperStreamConfig, WhisperStreamTask, WhisperStreamUpdate;

import 'latency_log.dart';
import 'whisper_stream.dart';

/// The decoding used for every Phase 4 whisper.cpp number (model/export/scripts/export.py, CLI_DECODING
/// `-l id -bs 1 -bo 1 -nf -sns -nt`): Indonesian forced, greedy with one candidate, temperature 0 and no
/// fallback to higher temperatures (`-nf` sets the increment to 0), non-speech tokens suppressed, no timestamps.
const phase4Options = TranscribeOptions(
  language: 'id',
  strategy: WhisperSamplingStrategy.greedy,
  greedyBestOf: 1,
  temperature: 0,
  temperatureIncrement: 0,
  suppressNonSpeechTokens: true,
  noTimestamps: true,
  tokenTimestamps: false,
  threads: 4,
);

/// Options for one live decoding pass. They copy what WhisperEngine does for its own streams
/// (whisper_engine.dart `_transcribeInternal(streaming: true)` in plugin 0.5.1): timestamps on (the stream
/// needs them to line passes up), no context, multi-segment, and the already-confirmed text as the prompt.
TranscribeOptions streamPassOptions(String? contextPrompt) => phase4Options.copyWith(
      tokenTimestamps: true,
      noTimestamps: false,
      singleSegment: false,
      noContext: true,
      initialPrompt: contextPrompt,
    );

/// The plugin's default live settings, kept explicit so the record states them. Used with our fixed copy of
/// the plugin's stream (lib/whisper_stream.dart).
const streamConfig = WhisperStreamConfig(
  updateInterval: Duration(seconds: 2),
  windowDuration: Duration(seconds: 30),
  confirmationLag: Duration(seconds: 4),
);

/// One decoding pass of the live stream.
class Pass {
  Pass(this.startS, this.windowS, this.audioAtStartS, this.lastChunkAtS);
  final double startS; // seconds since Start was pressed
  final double windowS; // audio decoded in this pass (at most 30 s)
  final double audioAtStartS; // audio received so far when the pass began
  final double lastChunkAtS; // when the newest audio in the window arrived
  double endS = 0;
  double processingS = 0; // whisper.cpp's own processing time for the pass

  // Diagnostics (counts and times only, never text): what the pass returned and what the stream kept.
  List<List<double>> segments = const []; // [start, end] of each segment, seconds from the window start
  int? confirmedWords; // words confirmed so far, after this pass
  double? confirmedEndS; // end of the last confirmed segment, seconds of audio
  int? partialWords; // words still provisional after this pass

  /// Where the window began in the audio. The stream decodes its whole buffer (up to 30 s), so the window ends
  /// at the newest audio; audio before this point was dropped by the stream.
  double get windowStartS => audioAtStartS - windowS;

  /// From the newest audio in the window arriving to its text being ready: how stale the shown text is.
  double get displayDelayS => endS - lastChunkAtS;

  Map<String, Object?> toJson() => {
        'start_s': round3(startS),
        'end_s': round3(endS),
        'window_s': round3(windowS),
        'audio_at_start_s': round3(audioAtStartS),
        'processing_s': round3(processingS),
        'display_delay_s': round3(displayDelayS),
        'window_start_s': round3(windowStartS),
        'segments': segments,
        'confirmed_words': confirmedWords,
        'confirmed_end_s': confirmedEndS,
        'partial_words': partialWords,
      };
}

/// Collects the live measurements. All times are seconds since Start, from [clock].
class LiveMeter {
  LiveMeter(this.clock);

  final Duration Function() clock;
  static const sampleRate = 16000;

  double audioS = 0;
  double? _lastChunkAtS;
  double? firstTextS;
  double? stopPressedS;
  double? finalS;
  double peakFootprintMb = 0;
  final passes = <Pass>[];
  final memory = <List<double>>[]; // [seconds, MB]

  double now() => clock().inMicroseconds / 1e6;

  void chunk(int samples, int rate) {
    audioS += samples / rate;
    _lastChunkAtS = now();
  }

  /// Loudness of the incoming audio, one entry per second of audio: [audio seconds, RMS dBFS, peak dBFS].
  /// Only these numbers are kept, never the audio. Whisper writes text such as "Terima kasih." when it gets
  /// silence, so this shows whether the microphone heard speech. 0 dBFS is full scale; quiet rooms are
  /// around -60 dBFS and normal speech near the phone roughly -40 to -20 dBFS.
  final levels = <List<double>>[];
  double _sumSquares = 0, _peak = 0;
  int _levelSamples = 0;
  double lastRmsDbfs = double.negativeInfinity;

  void level(List<double> samples) {
    for (final x in samples) {
      _sumSquares += x * x;
      if (x.abs() > _peak) _peak = x.abs();
      if (++_levelSamples == sampleRate) {
        lastRmsDbfs = dbfs(math.sqrt(_sumSquares / sampleRate));
        levels.add([round3(audioS), round3(lastRmsDbfs), round3(dbfs(_peak))]);
        _sumSquares = 0;
        _peak = 0;
        _levelSamples = 0;
      }
    }
  }

  Pass passStart(int windowSamples) {
    final t = now();
    return Pass(t, windowSamples / sampleRate, audioS, _lastChunkAtS ?? t);
  }

  void passEnd(Pass p, Duration processing, {List<List<double>> segments = const []}) {
    p.endS = now();
    p.processingS = processing.inMicroseconds / 1e6;
    p.segments = segments;
    passes.add(p);
  }

  /// Called with each stream update: records on the latest pass how much text the stream has kept.
  void kept({required int confirmedWords, required double confirmedEndS, required int partialWords}) {
    if (passes.isEmpty) return;
    passes.last
      ..confirmedWords = confirmedWords
      ..confirmedEndS = round3(confirmedEndS)
      ..partialWords = partialWords;
  }

  /// Called with each update's full text; the first non-empty one sets the time to first partial.
  void update(String text) {
    if (firstTextS == null && text.trim().isNotEmpty) firstTextS = now();
  }

  void stopPressed() => stopPressedS = now();
  void finished() => finalS = now();

  /// For a file stream, which ends by itself without Stop.
  double? sourceEndedS;
  void sourceEnded() => sourceEndedS ??= now();

  /// When input stopped: Stop pressed, or the file ran out.
  double? get inputEndS => stopPressedS ?? sourceEndedS;

  /// Passes that ran while audio was still coming in. Passes after the input ended decode what is left and
  /// belong to the finalization delay, not to the live display delay.
  List<Pass> get livePasses {
    final end = inputEndS;
    return end == null ? passes : passes.where((p) => p.startS < end).toList();
  }

  void memorySample(double footprintMb) {
    memory.add([round3(now()), round3(footprintMb)]);
    if (footprintMb > peakFootprintMb) peakFootprintMb = footprintMb;
  }

  /// A pass whose window is the full 30 s means more than 30 s of audio was waiting: the engine fell behind.
  int get fullWindowPasses => livePasses.where((p) => p.windowS >= streamConfig.windowDuration.inSeconds - 0.01).length;

  double get processingS => passes.fold(0.0, (s, p) => s + p.processingS);

  /// Largest display delay in each minute of the run, to see whether it grows over the 10 minutes.
  List<double> maxDelayPerMinute() {
    final out = <double>[];
    for (final p in livePasses) {
      final m = p.startS ~/ 60;
      while (out.length <= m) {
        out.add(0);
      }
      if (p.displayDelayS > out[m]) out[m] = p.displayDelayS;
    }
    return out.map(round3).toList();
  }

  Map<String, Object?> summary() {
    final live = livePasses;
    final delays = live.map((p) => p.displayDelayS).toList()..sort();
    double? pct(double q) => delays.isEmpty ? null : round3(delays[((delays.length - 1) * q).round()]);
    final end = inputEndS;
    // Wall time spent decoding while input was coming in (a pass running past the end is cut at the end).
    final busyS = end == null ? 0.0 : live.fold(0.0, (s, p) => s + (p.endS < end ? p.endS : end) - p.startS);
    return {
      'audio_duration_s': round3(audioS),
      'time_to_first_partial_s': firstTextS == null ? null : round3(firstTextS!),
      'finalization_delay_s': (finalS == null || end == null) ? null : round3(finalS! - end),
      'passes': passes.length,
      'passes_after_input_end': passes.length - live.length,
      'processing_time_s': round3(processingS),
      // Passes overlap (each re-decodes up to 30 s), so this is compute per second of audio, not a clip RTF.
      'stream_compute_per_audio_s': audioS == 0 ? null : round3(processingS / audioS),
      // Share of the input time the engine was busy decoding (0 to 1); close to 1 means it had no spare time.
      'busy_fraction': (end == null || end == 0) ? null : round3(busyS / end),
      'display_delay_median_s': pct(0.5),
      'display_delay_p95_s': pct(0.95),
      'display_delay_max_s': delays.isEmpty ? null : round3(delays.last),
      'max_delay_per_minute_s': maxDelayPerMinute(),
      'full_window_passes': fullWindowPasses,
      'peak_footprint_mb': round3(peakFootprintMb),
      'audio_rms_dbfs_median': _median(levels.map((l) => l[1])),
      'audio_rms_dbfs_max': levels.isEmpty ? null : levels.map((l) => l[1]).reduce(math.max),
    };
  }
}

/// Decibels relative to full scale; -120 for digital silence (log of 0 is not a number).
double dbfs(double amplitude) => amplitude <= 1e-6 ? -120 : 20 * math.log(amplitude) / math.ln10;

double? _median(Iterable<double> xs) {
  final v = xs.toList()..sort();
  return v.isEmpty ? null : v[v.length ~/ 2];
}
