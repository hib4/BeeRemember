# App (iPhone)

Flutter app for iPhone. Phase 6 step 1 is the **engine check** (it replaces the Phase 5 gate): one screen that loads the quantized model, times a fixed clip, and runs live microphone transcription while logging latency, memory, thermal state and battery. The interview screens come after it.

Versions, and why: `docs/decisions.md` (2026-12-08).
- Flutter 3.32.5 (fvm), Xcode 27.2, CocoaPods.
- `whisper_cpp_flutter_plus` 0.5.1 (vendors whisper.cpp 1.9.2), pinned in `pubspec.yaml`.
- iOS 15.0 or later.
- Xcode 27 needs the UIScene lifecycle, which Flutter 3.32.5 lacks, so `ios/Runner/SceneDelegate.swift` adds it by hand.

## Files

| File | What it does |
|---|---|
| `lib/main.dart` | Engine check screen: model SHA check, load, clip benchmark, live run, logs. |
| `lib/whisper_stream.dart` | The plugin's live-stream code (0.5.1, MIT) with our changes: the overflow check, and passes joined by words instead of timestamps; see the header and `docs/decisions.md` (2026-12-09). |
| `lib/whisper_engine.dart` | The plugin's engine (0.5.1, MIT) with one change: pass results decoded tolerantly, so half a character cannot stop the stream; see the header and `docs/decisions.md` (2026-12-09). |
| `lib/stitch.dart` | Joins overlapping passes by matching words; confirms words that two passes agree on. |
| `lib/wav.dart` | Writes saved mic audio as 16-bit WAV (own voice, test runs only). |
| `lib/silence.dart` | Drops stream segments decoded from silence (loudest 100 ms below -50 dBFS). |
| `tool/replay_test.dart` | Replays a saved recording through the stream code on the Mac with whisper-cli: `REPLAY_WAV=… REPLAY_MODEL=… REPLAY_OUT=… fvm flutter test tool/replay_test.dart`. Not part of `flutter test`; its timing is simulated. |
| `lib/engine_check.dart` | Decoding options (same as Phase 4) and the live measurements (`LiveMeter`). |
| `lib/latency_log.dart` | CSV rows in the columns of `eval/results/latency_template.csv`. |
| `lib/device_stats.dart` | Phone facts and samples from `ios/Runner/AppDelegate.swift`: memory, thermal state, battery. |
| `ios/Runner/SceneDelegate.swift` | Creates the Flutter screen and registers plugins (UIScene). |
| `test/` | Unit tests (`flutter test`). |

## Commands (run in `app/`)

```
export PATH=/Users/hiba/fvm/versions/3.32.5/bin:$PATH
flutter analyze && flutter test
```

**Simulator check:** loads any `.bin` in the app's Documents folder on the CPU, then runs `jfk.wav` as a clip and as a real-time file stream:

```
flutter run -d <simulator id> --dart-define=AUTOCHECK=true
```

Only the value `true` turns the check on. Simulator timings are not phone numbers.

**iPhone:**
1. Sign in to Xcode with your Apple ID (Xcode → Settings → Accounts).
2. Connect the iPhone by cable and trust the Mac. Turn on Developer Mode (Settings → Privacy & Security).
3. Open `ios/Runner.xcworkspace` once. Under Runner → Signing & Capabilities, choose your Personal Team.
4. Run `flutter run --release -d <iPhone id>`. Use release builds for every measurement.
5. With a free Apple ID, the install stops working after 7 days. Run step 4 again.

## Model and clip files (never in git, never in the app bundle)

1. **Model:** download `ggml-whisper-small-id-v1-q5_0.bin` (and `-q8_0.bin`) from Drive `BeeRemember/models/whisper-small-id-v1-ggml/`.
2. **Clip:** take `samples/jfk.wav` from whisper.cpp v1.9.6, commit `96ec4d9823e9d0211944172da35f9f29134af990`, SHA-256 `59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e`.
3. **Copy both onto the phone:** Finder → the iPhone → Files → BeeRemember, and drag them in.
4. **Check:** the app hashes each `.bin` and loads only files whose SHA-256 equals the Phase 3 file (q5_0 `536cb0eb…48537d`, q8_0 `6fb03bcb…3243f2`).

## Engine check on the iPhone

1. Release build, airplane mode, battery charged, screen on.
2. Load q5_0. If it fails, try q8_0.
3. Tap **Clip benchmark ×3** (3 rows).
4. Tap **Stream jfk.wav ×5**: streams the clip 5 times (55 s) at real-time pace, so the live stream's pacing (a pass about every 2 s), delay and memory are checked on known audio. Its word count is not a loss measure: the clip is English and our model is forced to Indonesian (`docs/decisions.md`, 2026-12-09). From the Mac: `xcrun devicectl device process launch --terminate-existing -e '{"BEE_RUN":"stream_clip"}' --device <iPhone id> dev.beeremember.beeremember` (add `"BEE_MODEL":"q8_0"` for q8_0).
5. Tap **Live (10 min)** and speak Indonesian yourself, or play your own recording. Never play ASR-IndoCSC or participant audio. Stop it whenever you like; a full 10 minutes is not required. It stops by itself at 10:00 at the latest. The **mic level** on screen (dBFS, once per second) should rise to roughly -40 to -20 while you speak; near -60 or lower means the microphone is not hearing speech, and Whisper then writes text such as "Terima kasih." The per-second levels are in the run's JSON (`audio_level_dbfs`); no audio is stored unless the switch below is on.
6. Optional, your own voice only: turn on **Save mic audio of the next Live run** before tapping Live. The recording goes to `Documents/audio/<run>.wav` on the phone (its SHA-256 is in the run's JSON). **Replay saved audio** plays the newest one through the live stream again (condition `file_stream`), so a change to the app can be compared on the same speech. From the Mac: `-e '{"BEE_RUN":"stream_file"}'` (add `"BEE_FILE":"<name>.wav"` for an older one). Copy a recording to the Mac with `xcrun devicectl device copy from … --source Documents/audio/<name>.wav`; keep it out of the repository (`*.wav` is in `.gitignore`) and never use participant or ASR-IndoCSC audio.
7. Copy `logs/` off the phone with Finder. It contains:
   - `latency.csv`: template columns.
   - `<run>.json`: device, versions, per-pass timings, memory series. No transcript.
   - `<run>.txt`: the live transcript. It stays off git.

The results go to `eval/results/<date>_iphone_engine.csv` and `.md`.
