#!/usr/bin/env python3
"""
Web UI for maya-research/maya2-native (Maya3 TTS).
Serves a FastAPI backend and browser UI for multilingual speech synthesis.
"""

import argparse
import io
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

tts_model = None
model_load_error: str | None = None
MODEL_DIR = DEFAULT_MODEL_DIR


def load_model(model_dir: str) -> None:
    global tts_model, model_load_error
    try:
        from maya3 import Maya3TTS  # type: ignore

        tts_model = Maya3TTS.from_pretrained(model_dir)
        model_load_error = None
    except Exception as exc:
        tts_model = None
        model_load_error = str(exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model(MODEL_DIR)
    yield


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
    textarea, select, input[type="file"] {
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
        <label for="speaker">Reference Voice (optional WAV)</label>
        <input id="speaker" type="file" accept="audio/*" />
      </div>
    </div>

    <button id="synthBtn" onclick="synthesize()">Generate Speech</button>
    <div id="status" class="status"></div>
    <audio id="player" controls style="display:none;"></audio>
  </div>

  <script>
    async function synthesize() {
      const btn = document.getElementById("synthBtn");
      const status = document.getElementById("status");
      const player = document.getElementById("player");
      const text = document.getElementById("text").value.trim();
      const language = document.getElementById("language").value;
      const speakerFile = document.getElementById("speaker").files[0];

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
        if (speakerFile) form.append("speaker_audio", speakerFile);

        const resp = await fetch("/api/tts", { method: "POST", body: form });
        if (!resp.ok) {
          const err = await resp.text();
          throw new Error(err || `HTTP ${resp.status}`);
        }
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        player.src = url;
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
    options = "\n".join(
        f'<option value="{code}">{name} ({code})</option>' for code, name in LANGUAGES
    )
    return HTML_PAGE.replace("__LANG_OPTIONS__", options)


@app.get("/health")
def health() -> dict:
    return {
        "model_dir": MODEL_DIR,
        "loaded": tts_model is not None,
        "error": model_load_error,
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
    speaker_audio: UploadFile | None = File(None),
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

        kwargs = {"text": text, "language": language}
        if speaker_path:
            kwargs["speaker_audio"] = speaker_path

        audio = tts_model.generate(**kwargs)
        wav_bytes = _to_wav_bytes(audio, sample_rate=24000)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if speaker_path and os.path.exists(speaker_path):
            os.remove(speaker_path)


def main() -> None:
    global MODEL_DIR
    parser = argparse.ArgumentParser(description="Maya2-Native TTS Web UI")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Path to maya2-native model")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8085, help="Bind port")
    args = parser.parse_args()

    MODEL_DIR = args.model_dir
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
