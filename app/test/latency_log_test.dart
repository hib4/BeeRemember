import 'dart:io';

import 'package:beeremember/latency_log.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('columns are exactly the header of eval/templates/latency_template.csv', () {
    // flutter test runs in app/, so the template is one folder up.
    final header = File('../eval/templates/latency_template.csv').readAsLinesSync().first.trim();
    expect(latencyColumns.join(','), header);
  });

  test('fields with commas or quotes are quoted; unknown keys are refused', () {
    expect(csvField('a,b'), '"a,b"');
    expect(csvField('say "hi"'), '"say ""hi"""');
    expect(csvField(1.5), '1.5');
    expect(csvRow({'run_id': 'r1', 'rtf': 0.25}), ',r1,,,,,,,,,0.25,,');
    expect(() => csvRow({'text': 'x'}), throwsArgumentError);
  });

  test('appendRow writes the header once', () async {
    final dir = await Directory.systemTemp.createTemp('bee');
    final f = File('${dir.path}/latency.csv');
    await appendRow(f, {'run_id': 'a'});
    await appendRow(f, {'run_id': 'b'});
    final lines = f.readAsLinesSync();
    expect(lines.length, 3);
    expect(lines.first, latencyColumns.join(','));
    await dir.delete(recursive: true);
  });
}
