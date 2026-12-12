// Reproduces the stop seen on the iPhone on 2026-12-09 (live_mic_20261209T142407, docs/decisions.md):
// "FormatException: Missing extension byte". whisper_cpp_flutter_plus 0.5.1 returns each pass as JSON that
// includes every token's own text, and decodes it with ffi's toDartString(), which is strict UTF-8. Whisper
// tokens are byte pieces, so one token can hold half of a character: here the lone first byte of "é" (0xC3),
// while the segment text, made of whole tokens, is complete.
import 'dart:convert';
import 'dart:ffi';

import 'package:beeremember/whisper_engine.dart' show decodeNativeJson;
import 'package:ffi/ffi.dart';
import 'package:flutter_test/flutter_test.dart';

/// The bytes the native bridge would return: the segment says "kafé", its tokens are " kaf", 0xC3, 0xA9.
List<int> bridgeBytes() => [
      ...utf8.encode('{"segments":[{"text":" kafé","tokens":[{"text":" kaf"},{"text":"'),
      0xC3,
      ...utf8.encode('"},{"text":"'),
      0xA9,
      ...utf8.encode('"}]}]}'),
    ];

Pointer<Utf8> native(List<int> bytes) {
  final p = calloc<Uint8>(bytes.length + 1);
  p.asTypedList(bytes.length).setAll(0, bytes);
  return p.cast<Utf8>();
}

void main() {
  test("the plugin's decoding stops on half a character", () {
    final p = native(bridgeBytes());
    expect(
        () => jsonDecode(p.toDartString()),
        throwsA(isA<FormatException>()
            .having((e) => e.message, 'message', 'Missing extension byte')));
    calloc.free(p);
  });

  test('our decoding keeps going: the half character becomes U+FFFD', () {
    final p = native(bridgeBytes());
    final j = decodeNativeJson(p.cast<Utf8>()) as Map<String, dynamic>;
    final segment = (j['segments'] as List).single as Map<String, dynamic>;
    expect(segment['text'], ' kafé');
    expect([for (final t in segment['tokens'] as List) t['text']], [' kaf', '\uFFFD', '\uFFFD']);
    calloc.free(p);
  });
}
