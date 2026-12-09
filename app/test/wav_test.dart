import 'dart:typed_data';

import 'package:beeremember/wav.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart' show WhisperAudio;

void main() {
  test('WAV written by encodeWav16 reads back with the plugin decoder', () {
    final pcm = Float32List.fromList([0, 0.5, -0.5, 1, -1, 0.25, 2, -2]);
    final bytes = encodeWav16(pcm, 16000);
    expect(bytes.length, 44 + pcm.length * 2);
    final back = WhisperAudio.decodeWav(bytes);
    expect(back.length, pcm.length);
    final clipped = [0, 0.5, -0.5, 1, -1, 0.25, 1, -1];
    for (var i = 0; i < pcm.length; i++) {
      expect(back[i], closeTo(clipped[i], 1 / 16000), reason: 'sample $i');
    }
  });
}
