// Silence check for live-stream segments (docs/decisions.md, 2026-12-09). On silence or quiet noise Whisper
// writes stock phrases such as "Terima kasih." or "Selamat!" (seen on the iPhone and in a replay of 20 s of
// quiet noise). A segment is kept only if the loudest 100 ms of its audio reaches [silenceDbfs].
//
// -50 dBFS sits between the levels measured on the iPhone 17 on 2026-12-09: speech near the phone at about -37
// to -45 dBFS (RMS per second) and pauses at about -55 to -60. It is a starting value: quieter speech (a
// speaker far from the phone) may need a lower one; the per-second levels are in each live run's JSON.
import 'dart:math' as math;
import 'dart:typed_data';

const silenceDbfs = -50.0;
const _frame = 1600; // 100 ms at 16 kHz

/// Decibels relative to full scale of the loudest 100 ms frame in samples [from, to); -120 if there is none.
double loudestFrameDbfs(Float32List x, int from, int to) {
  from = from.clamp(0, x.length);
  to = to.clamp(from, x.length);
  var best = 0.0;
  for (var s = from; s < to; s += _frame) {
    final e = math.min(s + _frame, to);
    var sum = 0.0;
    for (var i = s; i < e; i++) {
      sum += x[i] * x[i];
    }
    final rms = math.sqrt(sum / (e - s));
    if (rms > best) best = rms;
  }
  return best <= 1e-6 ? -120 : 20 * math.log(best) / math.ln10;
}

/// Whether the audio of a segment from [startS] to [endS] seconds (relative to [window]) holds sound above the
/// silence level. Segment times are rough, so a segment shorter than 1 s is checked over 1 s from its start.
bool hasSound(Float32List window, double startS, double endS) {
  final from = (startS * 16000).floor();
  final to = math.max((endS * 16000).ceil(), from + 16000);
  return loudestFrameDbfs(window, from, to) >= silenceDbfs;
}
