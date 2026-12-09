// Joins the text of overlapping live-stream passes by matching words, not timestamps (docs/decisions.md,
// 2026-12-09). Our fine-tuned model's timestamps are rough: on the iPhone the same words moved by seconds
// between passes, so the plugin's timestamp-based joining dropped some words and repeated others.
//
// Each pass decodes a window that starts a few seconds before the end of the confirmed text. For each pass:
//   1. overlapEnd finds where the confirmed text ends inside the new words (the start of the window repeats
//      words we already have), and those words are skipped;
//   2. the rest is this pass's guess. Words that two passes in a row agree on are confirmed ("local
//      agreement", as in Macháček et al. 2023, whisper_streaming); the others stay partial (gray);
//   3. commitAll (window full, or the final pass) confirms the whole guess.
import 'dart:math' as math;

/// Lower case, letters and digits only: "Pemakzulan." and "pemakzulan" are the same word.
String wordKey(String word) => word.toLowerCase().replaceAll(RegExp(r'[^\p{L}\p{N}]', unicode: true), '');

/// The same word, allowing a small spelling difference between passes ("mengucap" / "mengucapkan").
/// Numbers and words with digits ("2024" / "2025") must match exactly, and so must words under 4 letters.
/// Otherwise: one starts with the other (5+ letters), or at most a quarter of the letters differ.
bool sameWord(String a, String b) {
  final x = wordKey(a), y = wordKey(b);
  if (x.isEmpty || y.isEmpty) return x == y;
  if (x == y) return true;
  if (RegExp(r'\d').hasMatch(x) || RegExp(r'\d').hasMatch(y)) return false;
  // A suffix heard in one pass and not the other (-kan, -nya, -lah): "mengucap" / "mengucapkan".
  final shorter = x.length <= y.length ? x : y, other = identical(shorter, x) ? y : x;
  if (shorter.length >= 5 && other.startsWith(shorter)) return true;
  final longer = math.max(x.length, y.length);
  if (math.min(x.length, y.length) < 4) return false; // short words must match exactly
  return 1 - _editDistance(x, y) / longer >= 0.75;
}

int _editDistance(String a, String b) {
  var prev = List<int>.generate(b.length + 1, (j) => j);
  for (var i = 1; i <= a.length; i++) {
    final cur = List<int>.filled(b.length + 1, 0)..[0] = i;
    for (var j = 1; j <= b.length; j++) {
      cur[j] = math.min(math.min(cur[j - 1] + 1, prev[j] + 1), prev[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1));
    }
    prev = cur;
  }
  return prev[b.length];
}

/// How many words at the start of [window] repeat the end of [confirmed]. Aligns a tail of [confirmed] with
/// a head of [window] (a match scores +1, a different, missing or extra word -1) and takes the best. If no
/// alignment has more matches than errors, nothing overlaps and 0 is returned. On a tie the shorter overlap
/// wins, so a word is repeated rather than lost.
int overlapEnd(List<String> confirmed, List<String> window, {int maxTail = 60}) {
  final c = confirmed.length > maxTail ? confirmed.sublist(confirmed.length - maxTail) : confirmed;
  final n = c.length, m = window.length;
  if (n == 0 || m == 0) return 0;
  // d[i][j]: best score aligning some tail of c[0:i] with window[0:j]. Starting anywhere in c is free.
  final d = List.generate(n + 1, (_) => List<int>.filled(m + 1, 0));
  for (var j = 1; j <= m; j++) {
    d[0][j] = -j;
  }
  for (var i = 1; i <= n; i++) {
    d[i][0] = 0;
    for (var j = 1; j <= m; j++) {
      final diag = d[i - 1][j - 1] + (sameWord(c[i - 1], window[j - 1]) ? 1 : -1);
      d[i][j] = math.max(diag, math.max(d[i - 1][j] - 1, d[i][j - 1] - 1));
    }
  }
  var best = 0, bestScore = 0;
  for (var j = 1; j <= m; j++) {
    if (d[n][j] > bestScore) {
      bestScore = d[n][j];
      best = j;
    }
  }
  return best;
}

/// The confirmed and partial words of one live stream.
class Stitcher {
  final confirmed = <String>[];
  List<String> partial = const [];

  /// Adds the words of one pass. Returns how many of [window]'s words are now confirmed (the repeated start
  /// plus the newly confirmed words), so the caller knows which audio is done.
  int add(List<String> window, {bool commitAll = false}) {
    final skip = overlapEnd(confirmed, window);
    final guess = window.sublist(skip);
    var agreed = 0;
    if (commitAll) {
      agreed = guess.length;
    } else {
      while (agreed < guess.length && agreed < partial.length && sameWord(guess[agreed], partial[agreed])) {
        agreed++;
      }
    }
    confirmed.addAll(guess.take(agreed));
    partial = guess.sublist(agreed);
    return skip + agreed;
  }

  /// Confirms the partial words as they are (used when the stream ends with no audio left to decode).
  void commitPartial() {
    confirmed.addAll(partial);
    partial = const [];
  }
}

/// Splits segment text into words (whitespace), dropping empty ones.
List<String> wordsOf(String text) => text.split(RegExp(r'\s+')).where((w) => w.isNotEmpty).toList();
