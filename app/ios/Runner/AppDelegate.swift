import Flutter
import UIKit

@main
@objc class AppDelegate: FlutterAppDelegate {
  override func application(
    _ application: UIApplication,
    didFinishLaunchingWithOptions launchOptions: [UIApplication.LaunchOptionsKey: Any]?
  ) -> Bool {
    // Plugins and the device channel are registered in SceneDelegate, which creates the Flutter screen
    // (UIScene lifecycle, required by Xcode 27).
    return super.application(application, didFinishLaunchingWithOptions: launchOptions)
  }

  /// Channel beeremember/device: phone facts and live samples for the engine check (lib/device_stats.dart).
  static func registerDeviceChannel(messenger: FlutterBinaryMessenger) {
    let channel = FlutterMethodChannel(name: "beeremember/device", binaryMessenger: messenger)
    channel.setMethodCallHandler { call, result in
      switch call.method {
      case "info": result(AppDelegate.info())
      case "sample": result(AppDelegate.sample())
      case "keepAwake":
        // Stops auto-lock so a 10-minute test is not cut short by the screen turning off.
        UIApplication.shared.isIdleTimerDisabled = (call.arguments as? Bool) ?? false
        result(nil)
      default: result(FlutterMethodNotImplemented)
      }
    }
  }

  /// Fixed facts about the phone, recorded once per run.
  static func info() -> [String: Any] {
    var system = utsname()
    uname(&system)
    // The hardware identifier, e.g. "iPhone15,2"; Apple's lists map it to a model name.
    let identifier = withUnsafeBytes(of: &system.machine) { raw in
      String(decoding: raw.prefix { $0 != 0 }, as: UTF8.self)
    }
    return [
      "model_identifier": identifier,
      "system_name": UIDevice.current.systemName,
      "system_version": UIDevice.current.systemVersion,
      "physical_memory_mb": Double(ProcessInfo.processInfo.physicalMemory) / 1_048_576,
      "processor_count": ProcessInfo.processInfo.processorCount,
    ]
  }

  /// Values that change during a run: app memory, thermal state, battery.
  static func sample() -> [String: Any] {
    UIDevice.current.isBatteryMonitoringEnabled = true
    let thermal: String
    // iOS reports only these four levels, not a temperature in degrees.
    switch ProcessInfo.processInfo.thermalState {
    case .nominal: thermal = "nominal"
    case .fair: thermal = "fair"
    case .serious: thermal = "serious"
    case .critical: thermal = "critical"
    @unknown default: thermal = "unknown"
    }
    return [
      "footprint_mb": footprintMb(),
      "thermal_state": thermal,
      // -1 when unknown (for example in the Simulator); iOS rounds the level to 5%.
      "battery_level": Double(UIDevice.current.batteryLevel),
      "battery_state": UIDevice.current.batteryState.rawValue,
    ]
  }

  /// The app's memory footprint (phys_footprint), the figure iOS uses to decide whether to kill the app;
  /// Xcode's memory gauge shows the same number.
  static func footprintMb() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
      $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
        task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
      }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1_048_576 : -1
  }
}
