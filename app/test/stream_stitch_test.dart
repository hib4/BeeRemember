// Word stitching (lib/stitch.dart) and the stream that uses it (lib/whisper_stream.dart).
//
// The stream test mimics what the iPhone showed on 2026-12-09 with our model (docs/decisions.md): segment
// boundaries change from pass to pass, segment times are off by up to ±2 s, and a word is sometimes spelled
// a little differently. Before the change to word stitching, our copy (timestamp joining, with the overflow
// and special-token fixes) kept 35, 42, 39, 40 and 39 of the 40 words for seeds 1 to 5 (run 2026-12-09).
import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:beeremember/stitch.dart';
import 'package:beeremember/whisper_stream.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart'
    show RecordingChunk, WhisperResult, WhisperSegment;

List<String> w(String s) => s.split(' ');

const rate = 16000;
const chunkSamples = 1600; // 0.1 s
// 40 different everyday words, one per second (word k from k + 0.2 s to k + 0.8 s).
final spoken = w('pagi ini saya berjalan menuju pasar untuk membeli sayur segar dan buah mangga yang manis '
    'kemudian bertemu teman lama kami berbincang tentang sekolah keluarga pekerjaan cuaca hujan deras sore '
    'nanti malam tetangga memasak nasi goreng pedas anak bermain layangan lapangan');

Stream<RecordingChunk> speech() async* {
  for (var i = 0; i < spoken.length * 10; i++) {
    await Future<void>.delayed(const Duration(milliseconds: 10));
    yield RecordingChunk(Float32List.fromList(List.generate(chunkSamples, (j) => (i * chunkSamples + j).toDouble())), rate);
  }
}

Duration secs(double s) => Duration(microseconds: (s * 1e6).round());

/// A pass with rough timestamps: words grouped into 2 to 6 per segment at random, each segment's start and
/// end moved by up to ±2 s, and about one word in ten of 4+ letters spelled with an extra "h".
Future<WhisperResult> roughInference(Float32List window, String? _, math.Random rnd) async {
  await Future<void>.delayed(const Duration(milliseconds: 30));
  final start = window.first / rate, length = window.length / rate;
  final inWindow = [for (var k = 0; k < spoken.length; k++) if (k + 0.2 >= start && k + 0.8 <= start + length) k];
  final segments = <WhisperSegment>[];
  for (var i = 0; i < inWindow.length;) {
    final n = math.min(2 + rnd.nextInt(5), inWindow.length - i);
    final group = inWindow.sublist(i, i + n);
    i += n;
    double jitter(double t) => (t + rnd.nextDouble() * 4 - 2).clamp(0, length);
    final s = jitter(group.first + 0.2 - start), e = math.max(s, jitter(group.last + 0.8 - start));
    final text = group.map((k) => spoken[k].length >= 4 && rnd.nextInt(10) == 0 ? '${spoken[k]}h' : spoken[k]);
    segments.add(WhisperSegment(
        text: ' ${text.join(' ')}', start: secs(s), end: secs(e), tokens: const [], noSpeechProbability: 0, speakerTurnNext: false));
  }
  return WhisperResult(
      text: segments.map((s) => s.text).join(),
      language: 'id',
      languageProbability: 1,
      segments: segments,
      processingTime: const Duration(milliseconds: 300),
      systemInfo: 'fake');
}

void main() {
  test('sameWord', () {
    expect(sameWord('Pemakzulan.', 'pemakzulan'), isTrue);
    expect(sameWord('mengucap', 'mengucapkan'), isTrue);
    expect(sameWord('teka-teki', 'tekatiki'), isTrue);
    expect(sameWord('2024', '2025'), isFalse);
    expect(sameWord('chunk1', 'chunk2'), isFalse);
    expect(sameWord('dan', 'dia'), isFalse);
    expect(sameWord('makan', 'minum'), isFalse);
  });

  group('overlapEnd', () {
    test('finds the repeated start of a window', () {
      expect(overlapEnd(w('a1 b2 c3 d4'), w('c3 d4 e5 f6')), 2);
    });
    test('allows small spelling differences', () {
      expect(overlapEnd(w('ia mengucapkan sumpah jabatan.'), w('mengucap sumpah jabatan. Bagi sebagian')), 3);
      expect(overlapEnd(w('teka-teki lama.'), w('tekatiki lama. Pada masa')), 2);
    });
    test('a phrase the speaker repeats is not taken for the overlap', () {
      expect(overlapEnd(w('kata kami ya'), w('kami ya lalu kata kami ya')), 2);
    });
    test('no overlap', () {
      expect(overlapEnd(w('satu dua'), w('tiga empat')), 0);
      expect(overlapEnd(const [], w('tiga empat')), 0);
    });
  });

  test('Stitcher confirms what two passes agree on, once', () {
    final s = Stitcher();
    expect(s.add(w('pagi ini saya')), 0); // first guess: nothing confirmed yet
    expect(s.partial, w('pagi ini saya'));
    s.add(w('pagi ini saya berjalan'));
    expect(s.confirmed, w('pagi ini saya'));
    expect(s.partial, w('berjalan'));
    // The window moved on: it starts with already confirmed words, which are skipped.
    s.add(w('ini saya berjalan menuju pasar'));
    expect(s.confirmed, w('pagi ini saya berjalan'));
    expect(s.partial, w('menuju pasar'));
    s.add(w('saya berjalan menuju pasar'), commitAll: true);
    expect(s.confirmed, w('pagi ini saya berjalan menuju pasar'));
    expect(s.partial, isEmpty);
  });

  for (final seed in [1, 2, 3, 4, 5]) {
    test('stream with rough timestamps keeps every word once (seed $seed)', () async {
      final rnd = math.Random(seed);
      final task = WhisperStreamTask.start(
        audio: speech(),
        config: const WhisperStreamConfig(),
        startInference: (window, prompt) => roughInference(window, prompt, rnd),
        releaseEngine: () {},
      );
      final got = wordsOf((await task.result).confirmedText);
      expect(got.length, spoken.length, reason: got.join(' '));
      for (var i = 0; i < spoken.length; i++) {
        expect(sameWord(got[i], spoken[i]), isTrue, reason: 'word $i: ${got.join(' ')}');
      }
    });
  }
}
