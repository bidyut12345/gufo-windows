#!/usr/bin/env python3
"""
Web UI for maya-research/maya2-native (Maya3 TTS).
Serves a FastAPI backend and browser UI for multilingual speech synthesis.
"""

import argparse
import asyncio
import html
import importlib.util
import io
import json
import os
import tempfile
import wave
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response

DEFAULT_MODEL_DIR = r"C:\AI\gufo-maya-research-maya2-native"
LANGUAGES = [
    ("en", "English"),
    ("hi", "Hindi"),
    ("bn", "Bengali"),
    ("ta", "Tamil"),
    ("te", "Telugu"),
    ("mr", "Marathi"),
    ("gu", "Gujarati"),
    ("kn", "Kannada"),
    ("ml", "Malayalam"),
    ("pa", "Punjabi"),
    ("or", "Odia"),
    ("as", "Assamese"),
]
DEFAULT_VOICES = [
    ("Ahana", "Young female voice, bright, youthful"),
    ("Vaidehi", "Adult female voice, calm, gentle"),
    ("Malini", "Mature female voice, steady narrator"),
    ("Charvi", "Young female voice, energetic, upbeat"),
    ("Jahnavi", "Adult female voice, warm, friendly"),
    ("Anirban", "Adult male voice, steady narrator"),
    ("Nakul", "Young male voice, bright, youthful"),
    ("Vasant", "Mature male voice, steady narrator"),
    ("Siddhant", "Adult male voice, clear, professional"),
    ("Satvik", "Young male voice, warm, friendly"),
    ("Abhay", "Adult male voice, natural conversational style"),
    ("Nivedita", "Adult female voice, natural conversational style"),
    ("Ishwari", "Adult female voice, natural conversational style"),
    ("Ritvik", "Adult male voice, natural conversational style"),
    ("Vrinda", "Young female voice, natural conversational style"),
    ("Sreekar", "Adult male voice, natural conversational style"),
    ("Kayal", "Adult female voice, natural conversational style"),
    ("Shaunak", "Young male voice, natural conversational style"),
    ("Akshat", "Adult male voice, natural conversational style"),
    ("Tanushree", "Adult female voice, natural conversational style"),
]

tts_model = None
model_load_error: str | None = None
device_info: str | None = None
MODEL_DIR = DEFAULT_MODEL_DIR
MAX_SEATS = 1
USE_GRAPHS = True


def _load_voice_options(model_dir: str) -> list[tuple[str, str]]:
    voices_path = Path(model_dir) / "voices" / "voices.json"
    if voices_path.is_file():
        try:
            data = json.loads(voices_path.read_text(encoding="utf-8"))
            items = data.get("voices", data) if isinstance(data, dict) else data
            parsed = []
            for item in items:
                name = str(item.get("name") or item.get("display_name") or item.get("id") or "").strip()
                if not name:
                    continue
                desc = str(item.get("description") or "").strip()
                parsed.append((name, desc))
            if parsed:
                return parsed
        except Exception:
            pass
    return list(DEFAULT_VOICES)


def load_model(model_dir: str, max_seats: int = 1, use_graphs: bool = True) -> None:
    global tts_model, model_load_error, device_info
    try:
        import torch  # type: ignore
        from maya3 import Maya3TTS  # type: ignore

        has_triton = importlib.util.find_spec("triton") is not None
        tts_model = Maya3TTS.from_pretrained(
            model_dir,
            max_seats=max_seats,
            use_graphs=use_graphs,
            fuse_rope=has_triton,
            fused_depth=has_triton,
        )
        if torch.cuda.is_available():
            device_info = torch.cuda.get_device_name(0)
        else:
            device_info = str(tts_model.engine.device)
        model_load_error = None
    except Exception as exc:
        tts_model = None
        device_info = None
        model_load_error = str(exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model(MODEL_DIR, max_seats=MAX_SEATS, use_graphs=USE_GRAPHS)
    try:
        yield
    finally:
        if tts_model is not None:
            try:
                tts_model.close()
            except Exception:
                pass


app = FastAPI(title="Maya2-Native Web UI", lifespan=lifespan)


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Maya2-Native TTS</title>
  <style>
    :root {
      --bg: #0f1117;
      --card: #171a23;
      --border: #2a2f3d;
      --text: #e6e8ef;
      --muted: #9aa3b2;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      justify-content: center;
      padding: 2rem 1rem;
    }
    .container {
      width: 100%;
      max-width: 760px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.5rem;
    }
    h1 { margin: 0 0 0.25rem; font-size: 1.4rem; }
    .sub { color: var(--muted); font-size: 0.9rem; margin-bottom: 1.25rem; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin: 0.9rem 0 0.35rem; }
    textarea, select, input[type="file"], input[type="text"] {
      width: 100%;
      background: #0f1117;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.65rem 0.75rem;
      font-size: 0.95rem;
    }
    textarea { min-height: 110px; resize: vertical; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
    .checkbox-row {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      margin-top: 0.9rem;
      color: var(--text);
      font-size: 0.9rem;
    }
    .checkbox-row input { width: auto; accent-color: var(--accent); }
    .checkbox-row label { margin: 0; color: var(--text); font-size: 0.9rem; cursor: pointer; }
    button {
      margin-top: 1.15rem;
      width: 100%;
      padding: 0.75rem 1rem;
      border: none;
      border-radius: 8px;
      background: var(--accent);
      color: #fff;
      font-size: 1rem;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover { background: var(--accent-hover); }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .status { margin-top: 0.9rem; font-size: 0.9rem; color: var(--muted); white-space: pre-wrap; }
    .error { color: #f87171; }
    audio { width: 100%; margin-top: 1rem; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Maya2-Native TTS</h1>
    <div class="sub">Multilingual speech synthesis (maya-research/maya2-native)</div>

    <label for="text">Text</label>
    <textarea id="text" placeholder="Enter text to synthesize...">Hello! Welcome to Maya2-Native text to speech.</textarea>

    <div class="row">
      <div>
        <label for="language">Language</label>
        <select id="language">
          __LANG_OPTIONS__
        </select>
      </div>
      <div>
        <label for="voice">Voice</label>
        <select id="voice">
          __VOICE_OPTIONS__
        </select>
      </div>
    </div>

    <div class="checkbox-row">
      <input id="normalize" type="checkbox" checked />
      <label for="normalize">Normalize written text (numbers, currency, dates, URLs)</label>
    </div>

    <div class="row">
      <div>
        <label for="speaker">Reference Voice (optional WAV, overrides Voice)</label>
        <input id="speaker" type="file" accept="audio/*" />
      </div>
      <div>
        <label for="refLang">Reference Language (optional)</label>
        <select id="refLang">
          <option value="">Same as target language</option>
          __LANG_OPTIONS__
        </select>
      </div>
    </div>

    <label for="refText">Reference Transcript (optional; enables full ICL+ECAPA cloning)</label>
    <input id="refText" type="text" placeholder="Exact transcript of the uploaded reference WAV (leave blank for ECAPA speaker embedding only)" />

    <button id="synthBtn" onclick="synthesize()">Generate Speech</button>
    <div id="status" class="status">Checking model status...</div>
    <audio id="player" controls style="display:none;"></audio>
  </div>

  <script>
    let currentAudioUrl = null;

    async function checkHealth() {
      const status = document.getElementById("status");
      try {
        const resp = await fetch("/health");
        const data = await resp.json();
        if (data.loaded) {
          const dev = data.device ? ` on ${data.device}` : "";
          const vc = data.voices ? ` (${data.voices} voices)` : "";
          status.textContent = `Ready${dev}${vc}.`;
          status.className = "status";
        } else {
          status.textContent = "Model not loaded: " + (data.error || "unknown error");
          status.className = "status error";
        }
      } catch (e) {
        status.textContent = "Health check failed: " + e.message;
        status.className = "status error";
      }
    }

    window.addEventListener("DOMContentLoaded", checkHealth);

    async function synthesize() {
      const btn = document.getElementById("synthBtn");
      const status = document.getElementById("status");
      const player = document.getElementById("player");
      const text = document.getElementById("text").value.trim();
      const language = document.getElementById("language").value;
      const voice = document.getElementById("voice").value;
      const normalize = document.getElementById("normalize").checked;
      const speakerFile = document.getElementById("speaker").files[0];
      const refLang = document.getElementById("refLang").value;
      const refText = document.getElementById("refText").value.trim();

      if (!text) {
        status.textContent = "Please enter some text.";
        status.className = "status error";
        return;
      }

      btn.disabled = true;
      status.textContent = "Generating audio...";
      status.className = "status";
      player.style.display = "none";

      try {
        const form = new FormData();
        form.append("text", text);
        form.append("language", language);
        form.append("voice", voice);
        form.append("normalize", normalize ? "true" : "false");
        if (speakerFile) {
          form.append("speaker_audio", speakerFile);
          if (refLang) form.append("ref_lang", refLang);
          if (refText) form.append("ref_text", refText);
        }

        const resp = await fetch("/api/tts", { method: "POST", body: form });
        if (!resp.ok) {
          const err = await resp.text();
          throw new Error(err || `HTTP ${resp.status}`);
        }
        const blob = await resp.blob();
        if (currentAudioUrl) URL.revokeObjectURL(currentAudioUrl);
        currentAudioUrl = URL.createObjectURL(blob);
        player.src = currentAudioUrl;
        player.style.display = "block";
        player.play();
        status.textContent = "Done.";
      } catch (e) {
        status.textContent = "Error: " + e.message;
        status.className = "status error";
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    lang_options = "\n".join(
        f'<option value="{html.escape(code)}">{html.escape(name)} ({html.escape(code)})</option>'
        for code, name in LANGUAGES
    )
    voices = _load_voice_options(MODEL_DIR)
    voice_options = "\n".join(
        '<option value="{val}"{sel}>{label}</option>'.format(
            val=html.escape(name, quote=True),
            sel=" selected" if name.lower() == "ahana" else "",
            label=html.escape(f"{name} - {desc}" if desc else name),
        )
        for name, desc in voices
    )
    return HTML_PAGE.replace("__LANG_OPTIONS__", lang_options).replace("__VOICE_OPTIONS__", voice_options)


@app.get("/health")
def health() -> dict:
    return {
        "model_dir": MODEL_DIR,
        "loaded": tts_model is not None,
        "error": model_load_error,
        "device": device_info,
        "voices": len(tts_model.voices) if tts_model is not None else 0,
    }


def _to_wav_bytes(audio_array, sample_rate: int = 24000) -> bytes:
    import numpy as np  # type: ignore

    arr = np.asarray(audio_array, dtype=np.float32).squeeze()
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@app.post("/api/tts")
async def synthesize_tts(
    text: str = Form(...),
    language: str = Form("en"),
    voice: str = Form("Ahana"),
    normalize: bool = Form(True),
    speaker_audio: UploadFile | None = File(None),
    ref_text: str | None = Form(None),
    ref_lang: str | None = Form(None),
) -> Response:
    if tts_model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Maya3 model is not loaded: {model_load_error}. "
                "Ensure the 'maya3' package and its dependencies are installed."
            ),
        )

    speaker_path: str | None = None
    try:
        if speaker_audio is not None and speaker_audio.filename:
            suffix = Path(speaker_audio.filename).suffix or ".wav"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(await speaker_audio.read())
                speaker_path = tmp.name

        if speaker_path:
            clean_ref_text = (ref_text or "").strip() or None
            clean_ref_lang = (ref_lang or "").strip() or language
            kwargs = {
                "text": text,
                "lang": language,
                "voice": None,
                "ref_audio": speaker_path,
                "ref_text": clean_ref_text,
                "ref_lang": clean_ref_lang,
                "mode": "icl_spk" if clean_ref_text else "spk",
                "normalize": normalize,
            }
        else:
            kwargs = {
                "text": text,
                "lang": language,
                "voice": voice.strip() or "Ahana",
                "normalize": normalize,
            }

        audio = await asyncio.to_thread(tts_model.generate, **kwargs)
        wav_bytes = _to_wav_bytes(audio, sample_rate=24000)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if speaker_path and os.path.exists(speaker_path):
            os.remove(speaker_path)


def main() -> None:
    global MODEL_DIR, MAX_SEATS, USE_GRAPHS
    parser = argparse.ArgumentParser(description="Maya2-Native TTS Web UI")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Path to maya2-native model")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8085, help="Bind port")
    parser.add_argument("--max-seats", type=int, default=1, help="Concurrent generation seats")
    parser.add_argument("--no-graphs", action="store_true", help="Disable CUDA/HIP graph capture")
    args = parser.parse_args()

    MODEL_DIR = args.model_dir
    MAX_SEATS = args.max_seats
    USE_GRAPHS = not args.no_graphs
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
