// Reproduces the live-stream bug seen on the iPhone on 2026-12-09 (docs/decisions.md): in
// whisper_cpp_flutter_plus 0.5.1, audio that arrives *during* a decoding pass makes the stream treat the
// window as overflowing. It then drops all but the last 4 s of audio before the words in it are
// confirmed, and starts the next pass at once. On a fast phone this happens on every pass.
//
// The fake engine needs no model: every sample's value is its own position in the stream, so a pass can
// tell which part of the audio it was given. The "speaker" says one word per second: word k lasts from
// k + 0.2 s to k + 0.8 s. A pass returns the words that lie wholly inside its window.
import 'dart:async';
import 'dart:typed_data';

import 'package:beeremember/whisper_stream.dart' as fixed;
import 'package:flutter_test/flutter_test.dart';
import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart' as plugin;
import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart'
    show RecordingChunk, WhisperResult, WhisperSegment;

const rate = 16000;
const chunkSamples = 1600; // 0.1 s, like the recorder
const words = 20; // 20 s of audio

/// Audio time runs 10 times faster than the wall clock: one 0.1 s chunk every 10 ms.
Stream<RecordingChunk> speech() async* {
  for (var i = 0; i < words * 10; i++) {
    await Future<void>.delayed(const Duration(milliseconds: 10));
    yield RecordingChunk(Float32List.fromList(List.generate(chunkSamples, (j) => (i * chunkSamples + j).toDouble())), rate);
  }
}

Duration secs(double s) => Duration(microseconds: (s * 1e6).round());

/// A pass takes 30 ms of wall clock (0.3 s of audio time, as on the iPhone), so about 3 chunks arrive during it.
Future<WhisperResult> fakeInference(Float32List window, String? _) async {
  await Future<void>.delayed(const Duration(milliseconds: 30));
  final start = window.first / rate, end = start + window.length / rate;
  final segments = [
    for (var k = 0; k < words; k++)
      if (k + 0.2 >= start && k + 0.8 <= end)
        WhisperSegment(
            text: ' w$k',
            start: secs(k + 0.2 - start),
            end: secs(k + 0.8 - start),
            tokens: const [],
            noSpeechProbability: 0,
            speakerTurnNext: false),
  ];
  return WhisperResult(
      text: segments.map((s) => s.text).join(),
      language: 'id',
      languageProbability: 1,
      segments: segments,
      processingTime: const Duration(milliseconds: 300),
      systemInfo: 'fake');
}

final expected = [for (var k = 0; k < words; k++) 'w$k'].join(' ');

void main() {
  test('plugin 0.5.1 loses words when audio arrives during a pass (the bug)', () async {
    final task = plugin.WhisperStreamTask.start(
      audio: speech(),
      config: const plugin.WhisperStreamConfig(),
      startInference: fakeInference,
      releaseEngine: () {},
    );
    final text = (await task.result).confirmedText.trim();
    // If this fails, the plugin has fixed the bug: check whether lib/whisper_stream.dart is still needed.
    expect(text, isNot(expected));
    expect(text.split(' ').length, lessThan(words));
  });

  test('our fixed copy keeps every word', () async {
    var passes = 0;
    final task = fixed.WhisperStreamTask.start(
      audio: speech(),
      config: const fixed.WhisperStreamConfig(),
      startInference: (w, p) {
        passes++;
        return fakeInference(w, p);
      },
      releaseEngine: () {},
    );
    final text = (await task.result).confirmedText.trim();
    expect(text, expected);
    // About one pass per 2 s of audio (20 s here), plus the final pass after the end: not back to back.
    expect(passes, lessThanOrEqualTo(12));
  });
}
