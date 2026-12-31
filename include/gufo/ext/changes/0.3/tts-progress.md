# TTS Synthesis Progress Callback

Add an optional structured progress callback to the TTS extension contract in `src/ext/tts.hpp`:

- `gufo::ext::TtsProgress` (`stage`, `detail`, `progress`, `stage_progress`)
- `gufo::ext::SynthesisRequest::on_progress` (`std::function<void(const TtsProgress&)>`)
