# Export to ggml and quantize (Phase 3)

Check the current whisper.cpp README and `models/README.md` before running anything. As of December 2026 the steps are roughly:

1. Convert the Hugging Face checkpoint with `whisper.cpp/models/convert-h5-to-ggml.py` (needs a clone of the `openai/whisper` repo).
2. Build whisper.cpp with CMake and quantize with `build/bin/quantize <in.bin> <out.bin> q5_0` (try other types too).
3. Test with `build/bin/whisper-cli -m <model.bin> -f <clip.wav> -l id`.

Record the exact commands, whisper.cpp commit or version, and file sizes here:

| File | Quantization | Size | whisper.cpp version | Loads? | Test clip output OK? |
|---|---|---|---|---|---|
| | | | | | |
