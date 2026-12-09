// Phone facts and live samples from ios/Runner/AppDelegate.swift (channel beeremember/device).
import 'package:flutter/services.dart';

class DeviceStats {
  static const _channel = MethodChannel('beeremember/device');

  /// Hardware identifier, iOS version, physical RAM, CPU count.
  static Future<Map<String, Object?>> info() async =>
      Map<String, Object?>.from(await _channel.invokeMethod<Map>('info') ?? {});

  /// App memory footprint (MB), thermal state, battery level.
  static Future<Map<String, Object?>> sample() async =>
      Map<String, Object?>.from(await _channel.invokeMethod<Map>('sample') ?? {});

  static Future<void> keepAwake(bool on) => _channel.invokeMethod('keepAwake', on);
}
