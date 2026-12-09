// Replays a saved recording through the app's live-stream code on the Mac (docs/decisions.md, 2026-12-09), so
// a change to the stream can be compared on the same speech without a new reading. Only for recordings of the
// user's own voice; never participant or ASR-IndoCSC audio. Not part of `flutter test` (it lives in tool/).
//
//   REPLAY_WAV=<file.wav> REPLAY_MODEL=<ggml .bin> REPLAY_OUT=<text file> fvm flutter test tool/replay_test.dart
//
// Each pass runs whisper-cli (Homebrew whisper.cpp; its version is printed) on the pass's window, with the
// options of streamPassOptions (lib/engine_check.dart): Indonesian, greedy best-of 1, no fallback, non-speech
// tokens suppressed, timestamps on, and the stream's prompt. Timing is simulated, not measured: the audio waits
// while whisper-cli runs, then REPLAY_PASS_S seconds of audio (default 0.4, about the iPhone's median pass) are
// added "during" the pass, as on the phone. Speed numbers from this tool mean nothing.
import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:beeremember/engine_check.dart' show streamConfig;
import 'package:beeremember/wav.dart';
import 'package:beeremember/whisper_stream.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart'
    show RecordingChunk, WhisperAudio, WhisperResult, WhisperSegment;

void main() {
  final env = Platform.environment;
  final wav = env['REPLAY_WAV'], model = env['REPLAY_MODEL'], out = env['REPLAY_OUT'];
  test('replay', () async {
    final pcm = await WhisperAudio.readWav(File(wav!));
    final passS = double.parse(env['REPLAY_PASS_S'] ?? '0.4');
    final tmp = await Directory.systemTemp.createTemp('replay');
    final version = (await Process.run('whisper-cli', ['--version'])).stdout.toString().trim();

    final audio = StreamController<RecordingChunk>();
    var next = 0; // next 100 ms chunk to send
    final chunks = (pcm.length / 1600).ceil();
    void push() {
      if (next >= chunks) return;
      audio.add(RecordingChunk(pcm.sublist(next * 1600, ((next + 1) * 1600).clamp(0, pcm.length)), 16000));
      next++;
    }

    var busy = false, passes = 0;
    final windows = <String>[]; // seconds decoded per pass
    final task = WhisperStreamTask.start(
      audio: audio.stream,
      config: streamConfig,
      startInference: (window, prompt) async {
        busy = true;
        passes++;
        windows.add((window.length / 16000).toStringAsFixed(1));
        final f = File('${tmp.path}/w.wav');
        await f.writeAsBytes(encodeWav16(window, 16000));
        final r = await Process.run('whisper-cli', [
          '-m', model!, '-f', f.path, '-l', 'id', '-bs', '1', '-bo', '1', '-nf', '-sns', '-t', '4', '-np', //
          '-oj', '-of', '${tmp.path}/w', if (prompt != null) ...['--prompt', prompt],
        ]);
        if (r.exitCode != 0) throw StateError('whisper-cli failed: ${r.stderr}');
        final j = jsonDecode(await File('${tmp.path}/w.json').readAsString()) as Map<String, dynamic>;
        final segments = [
          for (final s in j['transcription'] as List)
            WhisperSegment(
              text: s['text'] as String,
              start: Duration(milliseconds: s['offsets']['from'] as int),
              end: Duration(milliseconds: s['offsets']['to'] as int),
              tokens: const [],
              noSpeechProbability: 0, // whisper-cli's JSON does not give it
              speakerTurnNext: false,
            ),
        ];
        for (var i = 0; i < (passS * 10).round(); i++) {
          push(); // audio that arrives while the phone decodes
        }
        busy = false;
        return WhisperResult(
            text: segments.map((s) => s.text).join(),
            language: 'id',
            languageProbability: 1,
            segments: segments,
            processingTime: Duration.zero,
            systemInfo: version);
      },
      releaseEngine: () {},
    );
    task.updates.listen((_) {}, onError: (_) {});

    while (next < chunks) {
      while (busy) {
        await Future<void>.delayed(const Duration(milliseconds: 5));
      }
      push();
      await Future<void>.delayed(Duration.zero);
    }
    await audio.close();
    final text = (await task.result).confirmedText;
    await File(out!).writeAsString(text);
    // ignore: avoid_print
    print('replay: $passes passes, ${text.trim().isEmpty ? 0 : text.trim().split(RegExp(r'\s+')).length} words, $version');
    // ignore: avoid_print
    print('windows (s): ${windows.join(' ')}');
    await tmp.delete(recursive: true);
  }, skip: wav == null || model == null || out == null ? 'set REPLAY_WAV, REPLAY_MODEL and REPLAY_OUT' : false,
      timeout: const Timeout(Duration(minutes: 20)));
}
