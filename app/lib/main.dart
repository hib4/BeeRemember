// BeeRemember, Phase 6 step 1: the engine check (replaces the Phase 5 gate, docs/phases.md).
// One screen: check the model file, load it, time a fixed clip, and run live microphone transcription
// while logging latency, memory, thermal state and battery. Logs go to Documents/logs/ (copy them off
// with Finder). Nothing leaves the phone.
import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:isolate';

import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:path_provider/path_provider.dart';
// The stream classes come from our fixed copy (lib/whisper_stream.dart, docs/decisions.md 2026-12-09).
import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart'
    hide WhisperEngine, WhisperTask, WhisperStreamConfig, WhisperStreamTask, WhisperStreamUpdate;

import 'device_stats.dart';
import 'engine_check.dart';
import 'latency_log.dart';
import 'wav.dart';
import 'whisper_engine.dart';
import 'whisper_stream.dart';

/// `--dart-define=AUTOCHECK=true` (only the value true counts): load a model and run the clip and file-stream checks at start-up, printing the
/// results. For the Simulator check only; its timings are not phone numbers.
const autocheck = bool.fromEnvironment('AUTOCHECK');

const pluginVersion = '0.5.1'; // must match pubspec.yaml

/// SHA-256 of the Phase 3 files, as scored in Phase 4 (eval/results/2026-12-08_indocsc_v1.csv).
const knownModels = {
  'ggml-whisper-small-id-v1-q5_0.bin': '536cb0eb68ae8c403e3e04d34e1ddb3acc3031989867e2ae591c90f7ea48537d',
  'ggml-whisper-small-id-v1-q8_0.bin': '6fb03bcb6d1a574185b34a89d8cb277c851c255ca1dfcca1aa5ea795f43243f2',
};
const clipName = 'jfk.wav'; // whisper.cpp v1.9.6 samples/jfk.wav, copied in like the model
const liveLimit = Duration(minutes: 10);

/// The clip stream plays jfk.wav this many times in a row (5 × 11 s = 55 s), so the stream has to confirm text
/// and move its window several times. Known audio: lost words show up as a shorter text than 5 copies.
const clipStreamRepeats = 5;

/// Launch option for runs started from the Mac (`xcrun devicectl device process launch -e`):
/// BEE_RUN=stream_clip loads a model (BEE_MODEL picks it by part of its name, default q5_0) and streams the clip;
/// BEE_RUN=stream_file replays a saved recording instead (BEE_FILE, or the newest one).
final launchRun = Platform.environment['BEE_RUN'];
final launchModel = Platform.environment['BEE_MODEL'] ?? 'q5_0';
final launchFile = Platform.environment['BEE_FILE']; // BEE_RUN=stream_file: a WAV name in Documents/audio

int wordCount(String text) => text.trim().isEmpty ? 0 : text.trim().split(RegExp(r'\s+')).length;

/// The phone uses the plugin default (Metal if available, else CPU). The Simulator's Metal stand-in cannot hold
/// a model-size buffer (it crashed in MTLSimDevice newBufferWithLength on 2026-12-08), so AUTOCHECK uses the CPU.
const backend = autocheck ? WhisperBackend.cpu : WhisperBackend.automatic;

void main() => runApp(const MaterialApp(title: 'BeeRemember', home: EngineCheckPage()));

class ModelFile {
  ModelFile(this.file, this.sha256);
  final File file;
  final String sha256;
  String get name => file.uri.pathSegments.last;
  bool get known => knownModels[name] == sha256;
}

Future<String> sha256Of(String path) =>
    // In a background isolate: hashing a 170 MB file would otherwise freeze the screen.
    Isolate.run(() async => (await sha256.bind(File(path).openRead()).first).toString());

String stamp(DateTime t) => t.toIso8601String().replaceAll(RegExp(r'[-:]'), '').split('.').first;

class EngineCheckPage extends StatefulWidget {
  const EngineCheckPage({super.key});
  @override
  State<EngineCheckPage> createState() => _EngineCheckPageState();
}

class _EngineCheckPageState extends State<EngineCheckPage> {
  Directory? docs;
  List<ModelFile> models = [];
  ModelFile? loaded;
  WhisperEngine? engine;
  double? loadSeconds;
  Map<String, Object?> device = {};
  String status = 'Looking for model files…';
  bool busy = false;

  // Live run state
  WhisperStreamTask? stream;
  LiveMeter? meter;
  Timer? ticker;
  String confirmed = '', partial = '';
  final log = <String>[];
  // Off by default. Only for test runs of the user's own voice: the audio stays on the phone (Documents/audio)
  // and on the Mac, never in git, and is never participant or ASR-IndoCSC audio (docs/decisions.md, 2026-12-09).
  // BEE_SAVE_AUDIO=1 (launch from the Mac) starts with the switch on.
  bool saveAudio = Platform.environment['BEE_SAVE_AUDIO'] == '1';
  bool savingAudio = false; // the current Live run is being saved

  Directory get logs => Directory('${docs!.path}/logs');
  Directory get audioDir => Directory('${docs!.path}/audio');
  File get latencyCsv => File('${logs.path}/latency.csv');

  @override
  void initState() {
    super.initState();
    _scan();
  }

  void say(String s) {
    debugPrint('[beeremember] $s');
    setState(() => log.insert(0, s));
  }

  Future<void> _scan() async {
    docs = await getApplicationDocumentsDirectory();
    await logs.create(recursive: true);
    device = await DeviceStats.info();
    final bins = docs!.listSync().whereType<File>().where((f) => f.path.endsWith('.bin')).toList()
      ..sort((a, b) => a.path.compareTo(b.path));
    setState(() => status = 'Checking SHA-256 of ${bins.length} model file(s)…');
    final found = <ModelFile>[];
    for (final f in bins) {
      found.add(ModelFile(f, await sha256Of(f.path)));
    }
    setState(() {
      models = found;
      status = found.isEmpty
          ? 'No .bin in Documents. Copy the model in with Finder (see app/README.md).'
          : 'Choose a model to load.';
    });
    say('device: ${jsonEncode(device)}');
    if (autocheck) await _autocheck();
    if (launchRun == 'stream_clip' || launchRun == 'stream_file') await _launchStreamClip();
  }

  Future<void> _load(ModelFile m) async {
    setState(() => busy = true);
    try {
      engine?.dispose();
      engine = null;
      final sw = Stopwatch()..start();
      engine = await WhisperEngine.load(m.file.path, config: const WhisperConfig(backend: backend));
      loadSeconds = sw.elapsedMicroseconds / 1e6;
      loaded = m;
      say('loaded ${m.name} in ${loadSeconds!.toStringAsFixed(2)} s; whisper.cpp ${WhisperEngine.version}');
      say('system info: ${WhisperEngine.systemInfo}');
      setState(() => status = 'Loaded ${m.name}');
    } catch (e) {
      say('load failed for ${m.name}: $e');
      setState(() => status = 'Load failed: $e');
    } finally {
      setState(() => busy = false);
    }
  }

  /// Fields every JSON record carries.
  Future<Map<String, Object?>> _common(String runId, String kind) async => {
        'run_id': runId,
        'kind': kind,
        'date_utc': DateTime.now().toUtc().toIso8601String(),
        'device': device,
        'model_file': loaded!.name,
        'model_sha256': loaded!.sha256,
        'model_sha256_matches_phase3': loaded!.known,
        'model_load_s': loadSeconds == null ? null : round3(loadSeconds!),
        'plugin': 'whisper_cpp_flutter_plus $pluginVersion',
        'whisper_cpp_version': WhisperEngine.version,
        'whisper_cpp_system_info': WhisperEngine.systemInfo,
        'engine_config': 'WhisperConfig(backend: ${backend.name}); defaults otherwise: flash attention on, '
            'Core ML automatic (no encoder file, so not used)',
        'model_info': engine!.modelInfo,
        'build': '${kReleaseMode ? 'release' : kProfileMode ? 'profile' : 'debug'}${autocheck ? ' AUTOCHECK' : ''}',
      };

  String get deviceLabel => '${device['model_identifier']} ${device['system_name']} ${device['system_version']}';

  Future<void> _writeJson(String runId, Map<String, Object?> record) =>
      File('${logs.path}/$runId.json').writeAsString(const JsonEncoder.withIndent(' ').convert(record));

  /// Times whole-clip transcription of jfk.wav [runs] times: RTF = processing time / audio length.
  Future<void> clipBenchmark({int runs = 3}) async {
    final clip = File('${docs!.path}/$clipName');
    if (!await clip.exists()) {
      say('No $clipName in Documents; clip benchmark not run.');
      return;
    }
    setState(() => busy = true);
    try {
      final pcm = await WhisperAudio.readWav(clip);
      final audioS = pcm.length / LiveMeter.sampleRate;
      final clipSha = await sha256Of(clip.path);
      final runId = 'clip_${stamp(DateTime.now())}';
      final before = await DeviceStats.sample();
      final rows = <Map<String, Object?>>[];
      for (var i = 1; i <= runs; i++) {
        final r = await engine!.transcribe(pcm, options: phase4Options).result;
        final procS = r.processingTime.inMicroseconds / 1e6;
        final mem = await DeviceStats.sample();
        final row = {
          'date': DateTime.now().toIso8601String().substring(0, 10),
          'run_id': runId,
          'device': deviceLabel,
          'model_file': loaded!.name,
          'condition': 'clip',
          'clip_or_session_id': '$clipName #$i',
          'audio_duration_s': round3(audioS),
          'time_to_first_partial_s': 'n/a',
          'finalization_delay_s': 'n/a',
          'processing_time_s': round3(procS),
          'rtf': round3(procS / audioS),
          'peak_ram_mb': 'not run', // a footprint sample after the run, not a peak; it is in the JSON record
          'notes': 'run $i of $runs; whisper pads the ${audioS.toStringAsFixed(1)} s clip to a 30 s window',
        };
        await appendRow(latencyCsv, row);
        rows.add({...row, 'footprint_after_mb': mem['footprint_mb'], 'text': r.text});
        say('clip #$i: ${procS.toStringAsFixed(2)} s for ${audioS.toStringAsFixed(1)} s, RTF '
            '${(procS / audioS).toStringAsFixed(3)}: ${r.text.trim()}');
      }
      final after = await DeviceStats.sample();
      await _writeJson(runId, {
        ...await _common(runId, 'clip'),
        'clip': clipName,
        'clip_sha256': clipSha,
        'options': 'phase4Options (lib/engine_check.dart)',
        'device_before': before,
        'device_after': after,
        'runs': rows, // jfk.wav is public-domain English speech, so its text may be kept
      });
    } catch (e) {
      say('clip benchmark failed: $e');
    } finally {
      setState(() => busy = false);
    }
  }

  /// Live transcription from [audio] (the microphone, or a file played at real-time pace in AUTOCHECK).
  /// The stream is the plugin's own WhisperStreamTask; we only wrap each pass to time it.
  Future<void> startLive(
      {Stream<RecordingChunk>? fileAudio, String condition = 'live_mic', Map<String, Object?>? sourceInfo}) async {
    final runId = '${condition}_${stamp(DateTime.now())}';
    final keepAudio = fileAudio == null && saveAudio;
    savingAudio = keepAudio;
    if (fileAudio == null) say(keepAudio ? 'Live: saving mic audio' : 'Live: mic audio not saved (switch off)');
    final recorded = <Float32List>[];
    int? recordedRate;
    final sw = Stopwatch()..start();
    final m = LiveMeter(() => sw.elapsed);
    final recorder = WhisperRecorder();
    Stream<RecordingChunk> source;
    if (fileAudio != null) {
      source = fileAudio;
    } else {
      if (!await recorder.requestPermission()) {
        say('Microphone permission denied: live run not started. Allow it in Settings → BeeRemember.');
        return;
      }
      source = await recorder.start();
    }
    final before = await DeviceStats.sample();
    await DeviceStats.keepAwake(true);
    WhisperTask? active;
    final task = WhisperStreamTask.start(
      audio: source.transform(StreamTransformer.fromHandlers(handleData: (c, sink) {
        m.chunk(c.samples.length, c.sampleRate);
        m.level(c.samples);
        if (keepAudio) {
          recorded.add(c.samples);
          recordedRate ??= c.sampleRate;
        }
        sink.add(c);
      }, handleDone: (sink) {
        m.sourceEnded(); // the file ran out (after Stop the stream is cancelled instead, so this is not called)
        sink.close();
      })),
      config: streamConfig,
      startInference: (samples, contextPrompt) async {
        final p = m.passStart(samples.length);
        final t = engine!.transcribe(samples, options: streamPassOptions(contextPrompt));
        active = t;
        final r = await t.result;
        m.passEnd(p, r.processingTime, segments: [
          for (final s in r.segments) [round3(s.start.inMicroseconds / 1e6), round3(s.end.inMicroseconds / 1e6)]
        ]);
        return r;
      },
      cancelInference: () => active?.cancel(),
      releaseEngine: () {},
      stopSource: fileAudio == null ? recorder.stop : null,
    );
    setState(() {
      stream = task;
      meter = m;
      confirmed = '';
      partial = '';
    });
    var limitHit = false;
    ticker = Timer.periodic(const Duration(seconds: 5), (_) async {
      final s = await DeviceStats.sample();
      m.memorySample((s['footprint_mb'] as num).toDouble());
      if (sw.elapsed >= liveLimit && !limitHit) {
        limitHit = true;
        await stopLive();
      }
      if (mounted) setState(() {});
    });
    m.memorySample(((await DeviceStats.sample())['footprint_mb'] as num).toDouble());
    task.updates.listen((u) {
      m.update(u.text);
      m.kept(
        confirmedWords: wordCount(u.confirmedText),
        confirmedEndS: u.confirmedSegments.isEmpty ? 0 : u.confirmedSegments.last.end.inMicroseconds / 1e6,
        partialWords: wordCount(u.partialText),
      );
      if (mounted) {
        setState(() {
          confirmed = u.confirmedText;
          partial = u.partialText;
        });
      }
    }, onError: (Object e) => say('stream error: $e'));

    // Wait for the end (Stop, the 10-minute limit, the end of the file, or an error), then write the logs.
    String ended;
    try {
      final last = await task.result;
      m.finished();
      confirmed = last.confirmedText;
      partial = '';
      ended = limitHit
          ? '10-minute limit'
          : m.stopPressedS != null
              ? 'Stop'
              : 'end of file';
    } catch (e) {
      ended = 'error: $e';
      say('live run ended with an error: $e');
    }
    ticker?.cancel();
    await DeviceStats.keepAwake(false);
    m.memorySample(((await DeviceStats.sample())['footprint_mb'] as num).toDouble());
    final after = await DeviceStats.sample();
    final sum = m.summary();
    Map<String, Object?>? saved;
    if (keepAudio && recorded.isNotEmpty) {
      final pcm = Float32List(recorded.fold(0, (n, c) => n + c.length));
      var at = 0;
      for (final c in recorded) {
        pcm.setAll(at, c);
        at += c.length;
      }
      await audioDir.create(recursive: true);
      final f = File('${audioDir.path}/$runId.wav');
      await f.writeAsBytes(encodeWav16(pcm, recordedRate!));
      saved = {'file': 'audio/$runId.wav', 'sha256': await sha256Of(f.path), 'seconds': round3(pcm.length / recordedRate!)};
      say('saved mic audio: audio/$runId.wav');
    }
    await appendRow(latencyCsv, {
      'date': DateTime.now().toIso8601String().substring(0, 10),
      'run_id': runId,
      'device': deviceLabel,
      'model_file': loaded!.name,
      'condition': condition,
      'clip_or_session_id': runId,
      'audio_duration_s': sum['audio_duration_s'],
      'time_to_first_partial_s': sum['time_to_first_partial_s'] ?? 'none',
      'finalization_delay_s': sum['finalization_delay_s'] ?? 'not run',
      'processing_time_s': sum['processing_time_s'],
      'rtf': 'not run', // overlapping windows: see stream_compute_per_audio_s and busy_fraction in the JSON
      'peak_ram_mb': sum['peak_footprint_mb'],
      'notes': '${sourceInfo == null ? '' : 'source ${sourceInfo['file']}; '}ended: $ended; confirmed words ${wordCount(confirmed)}; passes ${sum['passes']}; busy ${sum['busy_fraction']}; level median ${sum['audio_rms_dbfs_median']} dBFS; delay median ${sum['display_delay_median_s']} '
          's, max ${sum['display_delay_max_s']} s; full 30 s windows ${sum['full_window_passes']}; thermal '
          '${before['thermal_state']}→${after['thermal_state']}; battery ${before['battery_level']}→'
          '${after['battery_level']}',
    });
    await _writeJson(runId, {
      ...await _common(runId, condition),
      'options': 'streamPassOptions (lib/engine_check.dart)',
      'stream_config': {'update_interval_s': 2, 'window_s': 30, 'confirmation_lag_s': 4},
      'time_origin': 'seconds since Start was pressed',
      'stream_code': 'lib/whisper_stream.dart (plugin 0.5.1 streaming.dart; BeeRemember: overflow check, passes joined by words in lib/stitch.dart, no prompt, silence check in lib/silence.dart)',
      'ended': ended,
      'confirmed_words': wordCount(confirmed),
      if (sourceInfo != null) 'source': sourceInfo,
      if (fileAudio == null) 'audio_saved': saved ?? false,
      'device_before': before,
      'device_after': after,
      'summary': sum,
      'memory_mb': m.memory,
      'audio_level_dbfs': {'columns': ['audio_s', 'rms', 'peak'], 'per_second': m.levels},
      'passes': m.passes.map((p) => p.toJson()).toList(),
    });
    // The transcript stays on the phone, in its own file; it is never copied into git.
    await File('${logs.path}/$runId.txt').writeAsString(confirmed);
    say('live run $runId done: ${jsonEncode(sum)}');
    if (mounted) setState(() => stream = null);
  }

  Future<void> stopLive() async {
    final task = stream;
    if (task == null || meter?.stopPressedS != null) return;
    meter!.stopPressed();
    setState(() {});
    await task.stop();
  }

  /// Simulator check: load a model, run the clip once, then stream the clip at real-time pace.
  Future<void> _autocheck() async {
    if (models.isEmpty) return say('AUTOCHECK: no model');
    final pick = models.firstWhere((m) => m.name.contains('q5_0'), orElse: () => models.first);
    say('AUTOCHECK: ${pick.name} sha256 ${pick.sha256} (matches Phase 3: ${pick.known})');
    await _load(pick);
    if (engine == null) return;
    await clipBenchmark(runs: 1);
    await streamClip();
    say('AUTOCHECK: done');
  }

  /// Streams jfk.wav [clipStreamRepeats] times in a row at real-time pace, like a speaker: known audio for the
  /// live stream, so lost words can be counted.
  Future<void> streamClip() async {
    final clip = File('${docs!.path}/$clipName');
    if (!await clip.exists()) return say('No $clipName in Documents; clip stream not run.');
    await streamFile(clip, repeats: clipStreamRepeats);
  }

  /// Plays a WAV file [repeats] times in a row through the live stream at real-time pace, like a speaker.
  Future<void> streamFile(File f, {int repeats = 1}) async {
    final one = await WhisperAudio.readWav(f);
    final pcm = Float32List(one.length * repeats);
    for (var r = 0; r < repeats; r++) {
      pcm.setAll(r * one.length, one);
    }
    // 100 ms chunks, one every 100 ms, like the recorder.
    final chunks = Stream.periodic(const Duration(milliseconds: 100), (i) => i)
        .take((pcm.length / 1600).ceil())
        .map((i) => RecordingChunk(pcm.sublist(i * 1600, ((i + 1) * 1600).clamp(0, pcm.length)), 16000));
    final name = f.path.substring(docs!.path.length + 1);
    await startLive(
        fileAudio: chunks,
        condition: 'file_stream',
        sourceInfo: {'file': name, 'sha256': await sha256Of(f.path), 'repeats': repeats});
  }

  /// The newest saved recording in Documents/audio, or null.
  File? newestSavedAudio() {
    if (!audioDir.existsSync()) return null;
    final wavs = audioDir.listSync().whereType<File>().where((f) => f.path.endsWith('.wav')).toList()
      ..sort((a, b) => a.path.compareTo(b.path)); // names end in the start time, so this sorts by time
    return wavs.isEmpty ? null : wavs.last;
  }

  /// Replays a saved recording: BEE_FILE (a name in Documents/audio) or the newest one.
  Future<void> replaySaved() async {
    final f = launchFile != null ? File('${audioDir.path}/$launchFile') : newestSavedAudio();
    if (f == null || !f.existsSync()) return say('No saved audio to replay (${launchFile ?? 'Documents/audio is empty'}).');
    await streamFile(f);
  }

  /// BEE_RUN=stream_clip or stream_file: started from the Mac, so a phone check needs no tapping.
  Future<void> _launchStreamClip() async {
    final pick = models.where((m) => m.known && m.name.contains(launchModel)).firstOrNull;
    if (pick == null) return say('BEE_RUN: no Phase 3 model matching "$launchModel"');
    say('BEE_RUN: $launchRun with ${pick.name}');
    await _load(pick);
    if (engine != null) await (launchRun == 'stream_file' ? replaySaved() : streamClip());
    say('BEE_RUN: done');
  }

  @override
  Widget build(BuildContext context) {
    final m = meter;
    final live = stream != null;
    return Scaffold(
      appBar: AppBar(title: const Text('BeeRemember · engine check')),
      body: SafeArea(
        child: ListView(padding: const EdgeInsets.all(12), children: [
          Text(status),
          for (final f in models)
            ListTile(
              dense: true,
              title: Text(f.name),
              subtitle: Text(f.known ? 'SHA-256 matches Phase 3' : 'SHA-256 does not match a Phase 3 file: not used'),
              trailing: FilledButton(
                onPressed: (busy || live || !f.known) ? null : () => _load(f),
                child: Text(loaded == f ? 'Loaded' : 'Load'),
              ),
            ),
          const Divider(),
          Wrap(spacing: 8, children: [
            FilledButton(
              onPressed: (engine == null || busy || live) ? null : () => clipBenchmark(),
              child: const Text('Clip benchmark ×3'),
            ),
            FilledButton(
              onPressed: (engine == null || busy) ? null : (live ? stopLive : () => startLive()),
              child: Text(live ? 'Stop' : 'Live (10 min)'),
            ),
            FilledButton(
              onPressed: (engine == null || busy || live) ? null : () => streamClip(),
              child: const Text('Stream jfk.wav ×$clipStreamRepeats'),
            ),
            FilledButton(
              onPressed: (engine == null || busy || live || newestSavedAudio() == null) ? null : () => replaySaved(),
              child: const Text('Replay saved audio'),
            ),
          ]),
          SwitchListTile(
            dense: true,
            value: saveAudio,
            onChanged: live ? null : (v) => setState(() => saveAudio = v),
            title: const Text('Save mic audio of the next Live run'),
            subtitle: const Text('Your own voice only, for tests. Stays on this phone (Documents/audio); never in git.'),
          ),
          if (m != null) ...[
            const SizedBox(height: 8),
            Text('time ${m.now().toStringAsFixed(0)} s · audio ${m.audioS.toStringAsFixed(0)} s · '
                'passes ${m.passes.length} · last delay '
                '${m.passes.isEmpty ? '-' : m.passes.last.displayDelayS.toStringAsFixed(2)} s · '
                'peak ${m.peakFootprintMb.toStringAsFixed(0)} MB · mic level '
                '${m.levels.isEmpty ? '-' : m.lastRmsDbfs.toStringAsFixed(0)} dBFS'
                '${live && savingAudio ? ' · SAVING AUDIO' : ''}'),
            const SizedBox(height: 8),
            Text.rich(TextSpan(children: [
              TextSpan(text: confirmed, style: const TextStyle(color: Colors.black)),
              TextSpan(text: partial, style: const TextStyle(color: Colors.grey)),
            ])),
          ],
          const Divider(),
          for (final l in log.take(30)) Text(l, style: const TextStyle(fontSize: 11)),
        ]),
      ),
    );
  }
}
