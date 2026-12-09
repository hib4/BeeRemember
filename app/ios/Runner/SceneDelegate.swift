import Flutter
import UIKit

/// Hand-made UIScene support for Flutter 3.32.5 (docs/decisions.md, 2026-12-08).
///
/// Apps built with Xcode 27 must use the UIScene lifecycle or iOS stops them at launch. Flutter added its own
/// FlutterSceneDelegate only in 3.41; we stay on 3.32.5, so this class does the minimum by hand: it creates the
/// Flutter screen for the app's one window and registers the plugins on it. Without scenes this was done by the
/// Main storyboard and AppDelegate. Listed in Info.plist under UIApplicationSceneManifest.
class SceneDelegate: UIResponder, UIWindowSceneDelegate {
  var window: UIWindow?

  func scene(
    _ scene: UIScene,
    willConnectTo session: UISceneSession,
    options connectionOptions: UIScene.ConnectionOptions
  ) {
    guard let windowScene = scene as? UIWindowScene else { return }
    let controller = FlutterViewController(project: nil, nibName: nil, bundle: nil)
    // Plugins (whisper_cpp_flutter_plus, path_provider) and our own device channel attach to this screen's engine.
    GeneratedPluginRegistrant.register(with: controller)
    AppDelegate.registerDeviceChannel(messenger: controller.binaryMessenger)
    let window = UIWindow(windowScene: windowScene)
    window.rootViewController = controller
    window.makeKeyAndVisible()
    self.window = window
    // FlutterAppDelegate looks up the Flutter screen through its own window (status-bar taps, plugin lookups).
    (UIApplication.shared.delegate as? FlutterAppDelegate)?.window = window
  }
}
