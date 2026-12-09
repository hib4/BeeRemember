import 'package:beeremember/engine_check.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart';

void main() {
  test('Phase 4 decoding: Indonesian, greedy best-of 1, no fallback, non-speech suppressed', () {
    expect(phase4Options.language, 'id');
    expect(phase4Options.strategy, WhisperSamplingStrategy.greedy);
    expect(phase4Options.greedyBestOf, 1);
    expect(phase4Options.temperature, 0);
    expect(phase4Options.temperatureIncrement, 0);
    expect(phase4Options.suppressNonSpeechTokens, isTrue);
    final pass = streamPassOptions('sudah dikonfirmasi');
    expect(pass.initialPrompt, 'sudah dikonfirmasi');
    expect(pass.tokenTimestamps && !pass.noTimestamps && pass.noContext, isTrue);
    expect(pass.language, 'id');
    expect(streamPassOptions(null).initialPrompt, isNull);
  });

  test('meter: first partial, passes, delays, finalization, peak memory (fake clock)', () {
    var t = Duration.zero;
    final m = LiveMeter(() => t);
    // 1.0 s: first audio. 2.0 s: 2 s of audio in, a pass starts, takes 0.5 s.
    t = const Duration(milliseconds: 1000);
    m.chunk(16000, 16000);
    m.memorySample(300);
    t = const Duration(milliseconds: 2000);
    m.chunk(16000, 16000);
    final p1 = m.passStart(32000);
    t = const Duration(milliseconds: 2500);
    m.passEnd(p1, const Duration(milliseconds: 400));
    m.update('   '); // blank text is not a partial
    expect(m.firstTextS, isNull);
    m.update('halo');
    expect(m.firstTextS, 2.5);
    // A pass in minute 1 with a 30 s window: the engine had fallen behind.
    t = const Duration(seconds: 70);
    m.chunk(16000 * 30, 16000);
    final p2 = m.passStart(16000 * 30);
    t = const Duration(seconds: 73);
    m.passEnd(p2, const Duration(seconds: 2));
    m.memorySample(450);
    t = const Duration(seconds: 80);
    m.stopPressed();
    // The pass after Stop decodes the rest: it counts for finalization only, not for the display delay.
    final p3 = m.passStart(16000 * 5);
    t = const Duration(milliseconds: 81000);
    m.passEnd(p3, const Duration(milliseconds: 900));
    t = const Duration(milliseconds: 81200);
    m.finished();

    expect(p1.displayDelayS, closeTo(0.5, 1e-9));
    expect(p2.displayDelayS, closeTo(3.0, 1e-9));
    final s = m.summary();
    expect(s['audio_duration_s'], 32.0);
    expect(s['time_to_first_partial_s'], 2.5);
    expect(s['finalization_delay_s'], 1.2);
    expect(s['passes'], 3);
    expect(s['passes_after_input_end'], 1);
    expect(s['processing_time_s'], 3.3);
    expect(s['stream_compute_per_audio_s'], 0.103);
    expect(s['busy_fraction'], 0.044); // (0.5 s + 3 s of decoding) / 80 s of input
    expect(s['display_delay_max_s'], 3.0);
    expect(s['max_delay_per_minute_s'], [0.5, 3.0]);
    expect(s['full_window_passes'], 1);
    expect(s['peak_footprint_mb'], 450.0);
  });

  test('a file stream ends without Stop: finalization counts from the end of the file', () {
    var t = Duration.zero;
    final m = LiveMeter(() => t);
    m.chunk(16000 * 4, 16000);
    final p1 = m.passStart(16000 * 2);
    t = const Duration(seconds: 3);
    m.passEnd(p1, const Duration(seconds: 1));
    t = const Duration(seconds: 4);
    m.sourceEnded();
    final p2 = m.passStart(16000 * 4);
    t = const Duration(seconds: 9);
    m.passEnd(p2, const Duration(seconds: 5));
    m.finished();
    final s = m.summary();
    expect(s['finalization_delay_s'], 5.0);
    expect(s['display_delay_max_s'], 3.0); // only p1
    expect(s['busy_fraction'], 0.75); // p1 decoded from 0 s to 3 s, in 4 s of input
  });

  test('a run without text or Stop reports none instead of numbers', () {
    final m = LiveMeter(() => Duration.zero);
    final s = m.summary();
    expect(s['time_to_first_partial_s'], isNull);
    expect(s['finalization_delay_s'], isNull);
    expect(s['display_delay_median_s'], isNull);
    expect(s['busy_fraction'], isNull);
  });

  test('meter: audio level per second in dBFS', () {
    final m = LiveMeter(() => Duration.zero);
    final silence = List<double>.filled(16000, 0);
    final tone = List<double>.generate(16000, (i) => i.isEven ? 0.1 : -0.1); // RMS 0.1 = -20 dBFS
    m.chunk(16000, 16000);
    m.level(silence);
    m.chunk(16000, 16000);
    m.level(tone.sublist(0, 8000)); // half a second: not a full entry yet
    expect(m.levels.length, 1);
    m.level(tone.sublist(8000));
    expect(m.levels, [
      [1.0, -120.0, -120.0],
      [2.0, -20.0, -20.0],
    ]);
    expect(m.summary()['audio_rms_dbfs_median'], -20.0);
  });
}
