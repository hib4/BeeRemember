// Copied from whisper_cpp_flutter_plus 0.5.1, lib/src/streaming.dart (SHA-256 76f47c9a…3fe8eb),
// MIT License, Copyright (c) 2026 Gurwinder Singh (full text: the package's LICENSE file).
// Changed by BeeRemember (docs/decisions.md, 2026-12-09):
//   1. the import of the package's models;
//   2. the overflow check in _processOnce, marked "BeeRemember fix";
//   3. how passes are joined, marked "BeeRemember change": by matching words (lib/stitch.dart) instead of
//      timestamps. This replaced the plugin's _stabilize, _confirm and _trimConfirmedOverlap (and with them
//      the special-token leak, test/stream_tokens_test.dart). Partial text no longer has segments;
//   4. no prompt (_contextPrompt), and segments decoded from silence are dropped (lib/silence.dart).
// The rest (audio intake, resampling, scheduling, finishing, errors) is the plugin's code.
import 'dart:async';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:whisper_cpp_flutter_plus/whisper_cpp_flutter_plus.dart'
    show RecordingChunk, WhisperException, WhisperResult, WhisperSegment;

import 'silence.dart';
import 'stitch.dart';

/// Controls how often live audio is decoded and how long text remains
/// provisional before it can be confirmed.
final class WhisperStreamConfig {
  /// Creates live transcription timing configuration.
  const WhisperStreamConfig({
    this.updateInterval = const Duration(seconds: 2),
    this.windowDuration = const Duration(seconds: 30),
    this.confirmationLag = const Duration(seconds: 4),
  });

  /// Minimum audio duration accumulated between inference passes.
  final Duration updateInterval;

  /// Maximum audio duration decoded by a single inference pass.
  final Duration windowDuration;

  /// Recent audio duration retained as provisional before confirmation.
  final Duration confirmationLag;

  /// Validates relationships between the configured durations.
  ///
  /// Throws [ArgumentError] when a duration is negative, zero where forbidden,
  /// or incompatible with the window duration.
  void validate() {
    if (updateInterval <= Duration.zero) {
      throw ArgumentError.value(
          updateInterval, 'updateInterval', 'Must be greater than zero');
    }
    if (windowDuration <= updateInterval) {
      throw ArgumentError.value(windowDuration, 'windowDuration',
          'Must be greater than updateInterval');
    }
    if (confirmationLag < Duration.zero) {
      throw ArgumentError.value(
          confirmationLag, 'confirmationLag', 'Must not be negative');
    }
    if (confirmationLag >= windowDuration) {
      throw ArgumentError.value(confirmationLag, 'confirmationLag',
          'Must be shorter than windowDuration');
    }
  }
}

/// A display-ready snapshot of a live transcription.
final class WhisperStreamUpdate {
  /// Creates an immutable streaming transcription snapshot.
  const WhisperStreamUpdate({
    required this.confirmedText,
    required this.partialText,
    required this.confirmedSegments,
    required this.partialSegments,
    required this.audioDuration,
    required this.isFinal,
  });

  /// Stable text that later updates will preserve.
  final String confirmedText;

  /// Provisional text that a later inference pass may replace.
  final String partialText;

  /// Stable, time-ordered segments.
  final List<WhisperSegment> confirmedSegments;

  /// Provisional segments that a later update may replace.
  final List<WhisperSegment> partialSegments;

  /// Total input audio duration received so far.
  final Duration audioDuration;

  /// Whether this is the terminal successful update.
  final bool isFinal;

  /// Combined [confirmedText] and [partialText] for display.
  String get text => '$confirmedText$partialText';
}

typedef _InferenceStarter = Future<WhisperResult> Function(
    Float32List samples, String? contextPrompt);

/// Owns one continuous transcription and its audio subscription.
final class WhisperStreamTask {
  WhisperStreamTask._({
    required Stream<RecordingChunk> audio,
    required WhisperStreamConfig config,
    required _InferenceStarter startInference,
    required void Function() releaseEngine,
    void Function()? cancelInference,
    Future<void> Function()? stopSource,
  })  : _config = config,
        _startInference = startInference,
        _releaseEngine = releaseEngine,
        _cancelInference = cancelInference,
        _stopSource = stopSource {
    _result.future.ignore();
    _audioSubscription = audio.listen(
      _addChunk,
      onError: (Object error, StackTrace stackTrace) {
        unawaited(_fail(error, stackTrace));
      },
      onDone: () => unawaited(_finish()),
      cancelOnError: false,
    );
  }

  /// Creates a streaming task around an audio source and inference callback.
  ///
  /// This lower-level entry point is useful for custom engines and tests.
  /// [releaseEngine] is called exactly once when the task terminates.
  static WhisperStreamTask start({
    required Stream<RecordingChunk> audio,
    required WhisperStreamConfig config,
    required Future<WhisperResult> Function(
            Float32List samples, String? contextPrompt)
        startInference,
    required void Function() releaseEngine,
    void Function()? cancelInference,
    Future<void> Function()? stopSource,
  }) {
    config.validate();
    return WhisperStreamTask._(
      audio: audio,
      config: config,
      startInference: startInference,
      releaseEngine: releaseEngine,
      cancelInference: cancelInference,
      stopSource: stopSource,
    );
  }

  static const _sampleRate = 16000;

  final WhisperStreamConfig _config;
  final _InferenceStarter _startInference;
  final void Function() _releaseEngine;
  final void Function()? _cancelInference;
  final Future<void> Function()? _stopSource;
  final _updates = StreamController<WhisperStreamUpdate>();
  final _result = Completer<WhisperStreamUpdate>();
  final _samples = <double>[];
  final _confirmed = <WhisperSegment>[]; // one per pass that confirmed words
  final _stitch = Stitcher();
  Duration _doneEnd = Duration.zero;

  StreamSubscription<RecordingChunk>? _audioSubscription;
  Future<void>? _finishFuture;
  int? _inputSampleRate;
  _StreamingResampler? _resampler;
  int _bufferStartSample = 0;
  int _totalSamples = 0;
  int _samplesSinceInference = 0;
  bool _processing = false;
  bool _dirty = false;
  bool _finishing = false;
  bool _cancelled = false;
  bool _released = false;

  /// Non-final and terminal snapshots emitted by the transcription.
  Stream<WhisperStreamUpdate> get updates => _updates.stream;

  /// Completes with the final snapshot, or with the source/inference error.
  Future<WhisperStreamUpdate> get result => _result.future;

  /// Stops the source, performs final inference, and returns the final update.
  ///
  /// Repeated calls share the same completion result.
  Future<WhisperStreamUpdate> stop() async {
    await _finish();
    return result;
  }

  /// Cancels source collection and active inference.
  ///
  /// [result] and [updates] terminate with a [WhisperException].
  Future<void> cancel() async {
    if (_result.isCompleted) return;
    _cancelled = true;
    _finishing = true;
    _cancelInference?.call();
    await _audioSubscription?.cancel();
    await _stopSourceSafely();
    await _completeError(
      const WhisperException('Streaming transcription cancelled'),
      StackTrace.current,
    );
  }

  void _addChunk(RecordingChunk chunk) {
    if (_finishing || _cancelled || _result.isCompleted) return;
    try {
      if (chunk.sampleRate <= 0) {
        throw ArgumentError.value(
            chunk.sampleRate, 'sampleRate', 'Must be greater than zero');
      }
      if (_inputSampleRate != null && _inputSampleRate != chunk.sampleRate) {
        throw FormatException(
            'Audio sample rate changed from $_inputSampleRate to '
            '${chunk.sampleRate} Hz');
      }
      _inputSampleRate ??= chunk.sampleRate;
      if (chunk.samples.isEmpty) return;
      final converted = chunk.sampleRate == _sampleRate
          ? chunk.samples
          : (_resampler ??= _StreamingResampler(chunk.sampleRate, _sampleRate))
              .add(chunk.samples);
      _samples.addAll(converted);
      _totalSamples += converted.length;
      _samplesSinceInference += converted.length;
      if (_samplesSinceInference >= _durationSamples(_config.updateInterval)) {
        _samplesSinceInference = 0;
        _scheduleInference();
      }
    } catch (error, stackTrace) {
      unawaited(_fail(error, stackTrace));
    }
  }

  void _scheduleInference() {
    if (_processing) {
      _dirty = true;
      return;
    }
    unawaited(_processOnce());
  }

  Future<void> _processOnce({bool finalPass = false}) async {
    if (_processing || _cancelled || _result.isCompleted || _samples.isEmpty) {
      return;
    }
    _processing = true;
    _dirty = false;
    try {
      final maxSamples = _durationSamples(_config.windowDuration);
      final count = math.min(maxSamples, _samples.length);
      // BeeRemember fix: remember how much audio was buffered when the pass started. The plugin compared
      // `count` with `_samples.length` after the pass, but audio keeps arriving during the pass, so every
      // pass looked like an overflowing window: it dropped the audio of unconfirmed words and started the
      // next pass at once (test/stream_overlap_test.dart).
      final available = _samples.length;
      final window = Float32List.fromList(_samples.sublist(0, count));
      final windowStart = _bufferStartSample;
      final result = await _startInference(window, _contextPrompt());
      if (_cancelled || _result.isCompleted) return;

      // BeeRemember change: join passes by matching words (lib/stitch.dart), not by timestamps. Timestamps
      // are only used to decide which audio is done, with the 4 s overlap kept as a margin.
      final offset = Duration(microseconds: windowStart * Duration.microsecondsPerSecond ~/ _sampleRate);
      final words = <String>[];
      final lastWordOfSegment = <int>[]; // index of each segment's last word in [words], -1 if it has none
      for (final segment in result.segments) {
        // BeeRemember change: drop segments decoded from silence (lib/silence.dart).
        final sound = hasSound(window, segment.start.inMicroseconds / 1e6, segment.end.inMicroseconds / 1e6);
        if (sound) words.addAll(wordsOf(segment.text));
        lastWordOfSegment.add(sound ? words.length - 1 : -1);
      }
      final hasMoreAudio = count < available;
      // A full window (more audio waiting) or the last pass: confirm everything decoded. Otherwise confirm
      // only the words this pass and the previous one agree on.
      final confirmedBefore = _stitch.confirmed.length;
      final done = _stitch.add(words, commitAll: finalPass || hasMoreAudio);
      // Audio up to the end of the last segment whose words are all confirmed is done.
      Duration? doneEnd;
      for (var k = 0; k < result.segments.length; k++) {
        final last = lastWordOfSegment[k];
        if (last >= 0 && last < done) doneEnd = result.segments[k].end + offset;
      }
      if (doneEnd != null && doneEnd > _doneEnd) _doneEnd = doneEnd;
      if (_stitch.confirmed.length > confirmedBefore) {
        _confirmed.add(WhisperSegment(
          text: ' ${_stitch.confirmed.sublist(confirmedBefore).join(' ')}',
          start: _confirmed.isEmpty ? Duration.zero : _confirmed.last.end,
          end: _doneEnd,
          tokens: const [],
          noSpeechProbability: 0,
          speakerTurnNext: false,
        ));
      }
      if (hasMoreAudio) {
        // Everything decoded is confirmed; keep the last 4 s, which the next pass decodes again and the
        // stitcher recognises as already confirmed.
        _discardAudioThrough(windowStart + count - _overlapSamples);
      } else if (doneEnd != null) {
        _discardAudioThrough(math.max(0, _durationSamples(_doneEnd) - _overlapSamples));
      }
      if (!finalPass) {
        if (hasMoreAudio) _dirty = true;
        _emitUpdate(isFinal: false);
      }
    } catch (error, stackTrace) {
      if (!_cancelled) await _fail(error, stackTrace);
    } finally {
      _processing = false;
      if (!finalPass && _dirty && !_finishing && !_result.isCompleted) {
        _scheduleInference();
      }
    }
  }

  void _discardAudioThrough(int absoluteSample) {
    final discardCount =
        math.min(_samples.length, absoluteSample - _bufferStartSample);
    if (discardCount <= 0) return;
    _samples.removeRange(0, discardCount);
    _bufferStartSample += discardCount;
  }

  Future<void> _finish() {
    if (_finishing) return _finishFuture ?? Future<void>.value();
    _finishing = true;
    return _finishFuture ??= _finishInternal();
  }

  Future<void> _finishInternal() async {
    if (_result.isCompleted || _cancelled) return;
    await _audioSubscription?.cancel();
    await _stopSourceSafely();
    while (_processing && !_result.isCompleted) {
      await Future<void>.delayed(const Duration(milliseconds: 10));
    }
    if (_result.isCompleted) return;

    if (_resampler case final resampler?) {
      final tail = resampler.close();
      _samples.addAll(tail);
      _totalSamples += tail.length;
    }

    if (_samples.isNotEmpty) {
      var previousStart = -1;
      while (_samples.isNotEmpty && !_result.isCompleted) {
        await _processOnce(finalPass: true);
        if (_bufferStartSample == previousStart) break;
        previousStart = _bufferStartSample;
        if (_samples.length <= _durationSamples(_config.windowDuration)) break;
      }
      if (_stitch.partial.isNotEmpty) {
        final before = _stitch.confirmed.length;
        _stitch.commitPartial();
        _confirmed.add(WhisperSegment(
          text: ' ${_stitch.confirmed.sublist(before).join(' ')}',
          start: _doneEnd,
          end: _audioDuration,
          tokens: const [],
          noSpeechProbability: 0,
          speakerTurnNext: false,
        ));
      }
    }
    if (!_result.isCompleted) {
      final update = _buildUpdate(isFinal: true);
      _updates.add(update);
      unawaited(_updates.close());
      _result.complete(update);
      _release();
    }
  }

  Future<void> _fail(Object error, StackTrace stackTrace) async {
    if (_result.isCompleted) return;
    _finishing = true;
    _cancelInference?.call();
    await _audioSubscription?.cancel();
    await _stopSourceSafely();
    await _completeError(error, stackTrace);
  }

  Future<void> _completeError(Object error, StackTrace stackTrace) async {
    if (_result.isCompleted) return;
    _updates.addError(error, stackTrace);
    unawaited(_updates.close());
    _result.completeError(error, stackTrace);
    _release();
  }

  Future<void> _stopSourceSafely() async {
    try {
      await _stopSource?.call();
    } catch (_) {
      // Preserve the transcription or source error that initiated cleanup.
    }
  }

  void _emitUpdate({required bool isFinal}) {
    if (!_updates.isClosed) _updates.add(_buildUpdate(isFinal: isFinal));
  }

  WhisperStreamUpdate _buildUpdate({required bool isFinal}) =>
      WhisperStreamUpdate(
        confirmedText: _segmentsText(_confirmed),
        partialText: isFinal || _stitch.partial.isEmpty ? '' : ' ${_stitch.partial.join(' ')}',
        confirmedSegments: List.unmodifiable(_confirmed),
        partialSegments: const [], // partial words have no reliable times (see lib/stitch.dart)
        audioDuration: _audioDuration,
        isFinal: isFinal,
      );

  // BeeRemember change: no prompt by default. The plugin passed the confirmed text as the prompt; with our
  // model it led to made-up and repeated sentences (replay of a saved reading, docs/decisions.md 2026-12-09),
  // and Phase 4 decoding, which the WER numbers are for, uses no prompt.
  static const usePrompt = false;

  String? _contextPrompt() {
    if (!usePrompt) return null;
    final text = _segmentsText(_confirmed).trim();
    if (text.isEmpty) return null;
    const maxCharacters = 1000;
    return text.length <= maxCharacters
        ? text
        : text.substring(text.length - maxCharacters);
  }

  Duration get _audioDuration => Duration(
      microseconds:
          _totalSamples * Duration.microsecondsPerSecond ~/ _sampleRate);

  int _durationSamples(Duration duration) =>
      duration.inMicroseconds * _sampleRate ~/ Duration.microsecondsPerSecond;

  int get _overlapSamples => math.max(
        _durationSamples(_config.updateInterval),
        _durationSamples(_config.confirmationLag),
      );

  void _release() {
    if (_released) return;
    _released = true;
    _releaseEngine();
  }
}

final class _StreamingResampler {
  _StreamingResampler(this.inputRate, this.outputRate);

  final int inputRate;
  final int outputRate;
  double _position = 0;
  double? _previous;

  Float32List add(Float32List input) {
    if (input.isEmpty) return Float32List(0);
    final Float32List source;
    if (_previous == null) {
      source = input;
    } else {
      source = Float32List(input.length + 1)
        ..[0] = _previous!
        ..setRange(1, input.length + 1, input);
    }
    final output = <double>[];
    final step = inputRate / outputRate;
    while (_position + 1 < source.length) {
      final index = _position.floor();
      final fraction = _position - index;
      output.add(source[index] * (1 - fraction) + source[index + 1] * fraction);
      _position += step;
    }
    _position -= source.length - 1;
    _previous = source.last;
    return Float32List.fromList(output);
  }

  Float32List close() {
    if (_previous == null || _position > 0) return Float32List(0);
    final result = Float32List.fromList([_previous!]);
    _previous = null;
    return result;
  }
}

String _segmentsText(Iterable<WhisperSegment> segments) =>
    segments.map((segment) => segment.text).join();
