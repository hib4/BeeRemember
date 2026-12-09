// Writes microphone audio as a WAV file (16-bit PCM, mono), for test runs of one's own voice only
// (docs/decisions.md, 2026-12-09). The file stays in the app's Documents/audio folder and is never put in git.
import 'dart:typed_data';

/// 16-bit PCM mono WAV bytes of [samples] (floats from -1 to 1, clipped outside that range).
Uint8List encodeWav16(Float32List samples, int sampleRate) {
  final dataBytes = samples.length * 2;
  final b = ByteData(44 + dataBytes);
  void ascii(int at, String s) {
    for (var i = 0; i < s.length; i++) {
      b.setUint8(at + i, s.codeUnitAt(i));
    }
  }

  ascii(0, 'RIFF');
  b.setUint32(4, 36 + dataBytes, Endian.little);
  ascii(8, 'WAVE');
  ascii(12, 'fmt ');
  b.setUint32(16, 16, Endian.little); // size of the fmt chunk
  b.setUint16(20, 1, Endian.little); // PCM
  b.setUint16(22, 1, Endian.little); // mono
  b.setUint32(24, sampleRate, Endian.little);
  b.setUint32(28, sampleRate * 2, Endian.little); // bytes per second
  b.setUint16(32, 2, Endian.little); // bytes per frame
  b.setUint16(34, 16, Endian.little); // bits per sample
  ascii(36, 'data');
  b.setUint32(40, dataBytes, Endian.little);
  for (var i = 0; i < samples.length; i++) {
    b.setInt16(44 + i * 2, (samples[i].clamp(-1.0, 1.0) * 32767).round(), Endian.little);
  }
  return b.buffer.asUint8List();
}
