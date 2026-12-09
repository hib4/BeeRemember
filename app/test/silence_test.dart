import 'dart:math' as math;
import 'dart:typed_data';

import 'package:beeremember/silence.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('loudest 100 ms frame and the silence check', () {
    // 3 s: silence, a 0.1 s tone at RMS 0.01 (-40 dBFS) at 1.5 s, silence.
    final x = Float32List(48000);
    for (var i = 24000; i < 25600; i++) {
      x[i] = (i.isEven ? 1 : -1) * 0.01;
    }
    expect(loudestFrameDbfs(x, 0, 48000), closeTo(-40, 0.01));
    expect(loudestFrameDbfs(x, 0, 16000), -120);
    expect(hasSound(x, 1.0, 2.0), isTrue);
    expect(hasSound(x, 0.0, 1.0), isFalse);
    expect(hasSound(x, 1.5, 1.5), isTrue); // a 0 s segment is checked over 1 s
    // Quiet noise at about -60 dBFS is silence.
    final rnd = math.Random(1);
    final noise = Float32List.fromList(List.generate(16000, (_) => (rnd.nextDouble() * 2 - 1) * 0.0017));
    expect(hasSound(noise, 0, 1), isFalse);
  });
}
