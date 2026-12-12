// Writes latency rows in the same columns as eval/templates/latency_template.csv, so a log copied off the
// phone can go into eval/results/ unchanged (test/latency_log_test.dart checks the header against the template).
import 'dart:io';

const latencyColumns = [
  'date',
  'run_id',
  'device',
  'model_file',
  'condition',
  'clip_or_session_id',
  'audio_duration_s',
  'time_to_first_partial_s',
  'finalization_delay_s',
  'processing_time_s',
  'rtf',
  'peak_ram_mb',
  'notes',
];

/// One CSV field: quoted only when it holds a comma, quote or line break.
String csvField(Object? value) {
  final s = value == null ? '' : '$value';
  if (!s.contains(RegExp(r'[",\n\r]'))) return s;
  return '"${s.replaceAll('"', '""')}"';
}

/// One CSV line in [latencyColumns] order. Keys that are not columns are an error, so nothing is lost silently.
String csvRow(Map<String, Object?> row) {
  final unknown = row.keys.where((k) => !latencyColumns.contains(k)).toList();
  if (unknown.isNotEmpty) throw ArgumentError('Not latency columns: $unknown');
  return latencyColumns.map((c) => csvField(row[c])).join(',');
}

/// Appends [row] to [file], writing the header first if the file is new.
Future<void> appendRow(File file, Map<String, Object?> row) async {
  final header = await file.exists() ? '' : '${latencyColumns.join(',')}\n';
  await file.writeAsString('$header${csvRow(row)}\n', mode: FileMode.append, flush: true);
}

/// Seconds with 3 decimals, as numbers in the CSV.
double round3(double x) => (x * 1000).roundToDouble() / 1000;
