# TTS Continuation and Session Metadata Fields

Add optional session continuation fields to the TTS extension contract in `src/ext/tts.hpp`:

- `gufo::ext::TtsConditioningCapabilities::continuation` (`bool`, default `false`)
- `gufo::ext::SynthesisRequest::continuation_source_id` (`std::string`) and `cut_seconds` (`double`, default `-1.0`)
- `gufo::ext::SynthesisResult::session_id` (`std::string`) and `metadata_json` (`std::string`)
