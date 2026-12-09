// Regression test for the "[_TT_350]" seen in the iPhone's stream text on 2026-12-09 (docs/decisions.md).
// whisper_cpp_flutter_plus 0.5.1 rebuilt a trimmed segment's text from its tokens and skipped special tokens
// only if they looked like "<|...|>", but whisper.cpp names them "[_BEG_]", "[_TT_350]" and so on (whisper.cpp
// v1.9.2, src/whisper.cpp, model loader). Before our fix, this file's stream test gave
// ' w0 … w7[_TT_300] w8 w9[_TT_300] …'. Our copy now joins passes by words (lib/stitch.dart) and no longer
// reads tokens; this test checks that it stays so.
//
// Same fake speaker as stream_overlap_test.dart (word k lasts from k + 0.2 s to k + 0.8 s), but each pass
// groups its words into segments of three, counted from the start of its window, and gives every segment
// real-looking tokens: "[_BEG_]", one token per word, and a timestamp token at the end. Because windows
// start at different places, a segment often starts before the confirmed end, which is the case above.
import 'dart:async';
import 'dart:typed_data';

import 'package:beeremember/whisper_stream.dart' as fixed;
import 'package:flutter_test/flutter_test.dart';
import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart'
    show RecordingChunk, WhisperResult, WhisperSegment, WhisperToken;

const rate = 16000;
const chunkSamples = 1600; // 0.1 s
const words = 20;

Stream<RecordingChunk> speech() async* {
  for (var i = 0; i < words * 10; i++) {
    await Future<void>.delayed(const Duration(milliseconds: 10));
    yield RecordingChunk(Float32List.fromList(List.generate(chunkSamples, (j) => (i * chunkSamples + j).toDouble())), rate);
  }
}

Duration secs(double s) => Duration(microseconds: (s * 1e6).round());

WhisperToken token(int id, String text, double start, double end) => WhisperToken(
    id: id,
    text: text,
    start: secs(start),
    end: secs(end),
    probability: 1,
    logProbability: 0,
    timestampProbability: 0,
    timestampProbabilitySum: 0,
    dtwTimestamp: secs(-0.01), // whisper.cpp gives -1 (in 10 ms units) when DTW is off
    voiceLength: 0);

Future<WhisperResult> fakeInference(Float32List window, String? _) async {
  await Future<void>.delayed(const Duration(milliseconds: 30));
  final start = window.first / rate, end = start + window.length / rate;
  final inWindow = [for (var k = 0; k < words; k++) if (k + 0.2 >= start && k + 0.8 <= end) k];
  final segments = <WhisperSegment>[];
  for (var i = 0; i < inWindow.length; i += 3) {
    final group = inWindow.sublist(i, i + 3 > inWindow.length ? inWindow.length : i + 3);
    final s = group.first + 0.2 - start, e = group.last + 0.8 - start;
    // 50363 is "[_BEG_]" and 50364 + n is "[_TT_n]" (n in 20 ms steps) in a multilingual model.
    final tt = (e / 0.02).round();
    segments.add(WhisperSegment(
        text: group.map((k) => ' w$k').join(),
        start: secs(s),
        end: secs(e),
        tokens: [
          token(50363, '[_BEG_]', s, s),
          for (final k in group) token(1000 + k, ' w$k', k + 0.2 - start, k + 0.8 - start),
          token(50364 + tt, '[_TT_$tt]', e, e),
        ],
        noSpeechProbability: 0,
        speakerTurnNext: false));
  }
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
  test('our fixed copy keeps every word and no special tokens', () async {
    final task = fixed.WhisperStreamTask.start(
        audio: speech(), config: const fixed.WhisperStreamConfig(), startInference: fakeInference, releaseEngine: () {});
    final text = (await task.result).confirmedText;
    expect(text, isNot(contains('[_')));
    expect(text.trim().split(RegExp(r'\s+')).join(' '), expected);
  });
}
