#!/usr/bin/env python3
"""
Launch Qwen3-ASR via `gufo serve asr` and serve a Web UI supporting
both audio file upload and live microphone transcription.
"""

import argparse
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_GUFO_EXE = ROOT_DIR / "build" / "windows-release" / "gufo.exe"

gufo_process: subprocess.Popen | None = None
GUFO_URL = "http://127.0.0.1:8081"


def wait_for_gufo(url: str, timeout: float = 120.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if gufo_process is not None and gufo_process.poll() is not None:
            raise RuntimeError(
                f"gufo serve exited early with code {gufo_process.returncode}"
            )
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for gufo serve at {url}")


def post_multipart_audio(
    url: str,
    file_bytes: bytes,
    filename: str,
    language: str = "",
    prompt: str = "",
) -> dict:
    boundary = f"----GufoBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def add_field(name: str, value: str) -> None:
        parts.append(f"--{boundary}\r\n".encode())
        parts.append(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        )
        parts.append(value.encode("utf-8"))
        parts.append(b"\r\n")

    add_field("model", "qwen3-asr")
    if language.strip():
        add_field("language", language.strip())
    if prompt.strip():
        add_field("prompt", prompt.strip())

    parts.append(f"--{boundary}\r\n".encode())
    parts.append(
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())

    body = b"".join(parts)
    req = urllib.request.Request(
        f"{url}/v1/audio/transcriptions",
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise HTTPException(status_code=e.code, detail=err_body) from e
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Qwen3-ASR Web UI</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #3b82f6;
      --accent-hover: #2563eb;
      --danger: #ef4444;
      --success: #22c55e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      justify-content: center;
      padding: 2rem 1rem;
    }
    .container {
      width: 100%;
      max-width: 780px;
      display: flex;
      flex-direction: column;
      gap: 1.25rem;
    }
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 0.5rem;
    }
    h1 { margin: 0; font-size: 1.5rem; }
    .badge {
      font-size: 0.75rem;
      padding: 0.25rem 0.6rem;
      border-radius: 999px;
      background: #1e3a8a;
      color: #bfdbfe;
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 1.25rem;
      display: flex;
      flex-direction: column;
      gap: 1rem;
    }
    .row {
      display: flex;
      gap: 0.75rem;
      flex-wrap: wrap;
      align-items: center;
    }
    label { font-size: 0.85rem; color: var(--muted); }
    input[type="text"], select {
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.5rem 0.75rem;
      font-size: 0.9rem;
    }
    button {
      background: var(--accent);
      color: white;
      border: none;
      border-radius: 8px;
      padding: 0.6rem 1.1rem;
      font-size: 0.9rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s;
    }
    button:hover:not(:disabled) { background: var(--accent-hover); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    button.danger { background: var(--danger); }
    button.danger:hover:not(:disabled) { background: #dc2626; }
    .dropzone {
      border: 2px dashed var(--border);
      border-radius: 10px;
      padding: 1.5rem;
      text-align: center;
      cursor: pointer;
      transition: border-color 0.15s, background 0.15s;
    }
    .dropzone.dragover {
      border-color: var(--accent);
      background: rgba(59, 130, 246, 0.08);
    }
    .meter-wrap {
      height: 10px;
      background: var(--bg);
      border-radius: 999px;
      overflow: hidden;
      flex: 1;
      min-width: 140px;
    }
    .meter-bar {
      height: 100%;
      width: 0%;
      background: var(--success);
      transition: width 0.08s linear;
    }
    textarea {
      width: 100%;
      min-height: 180px;
      background: var(--bg);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.85rem;
      font-size: 1rem;
      line-height: 1.5;
      resize: vertical;
    }
    .status { font-size: 0.85rem; color: var(--muted); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Qwen3-ASR</h1>
      <span class="badge">Local Gufo Engine</span>
    </header>

    <div class="card">
      <div class="row">
        <div>
          <label for="language">Language (optional)</label><br />
          <input id="language" type="text" placeholder="auto (or English, Chinese...)" />
        </div>
        <div style="flex: 1; min-width: 200px;">
          <label for="prompt">Context Prompt (optional)</label><br />
          <input id="prompt" type="text" style="width: 100%;" placeholder="Domain terms or context..." />
        </div>
      </div>
    </div>

    <div class="card">
      <strong>1. Upload Audio File</strong>
      <div id="dropzone" class="dropzone">
        Drop an audio file here (WAV, MP3, OGG, M4A, WEBM) or click to browse
        <input id="fileInput" type="file" accept="audio/*" hidden />
      </div>
      <div class="row">
        <span id="fileName" class="status">No file selected</span>
        <button id="transcribeFileBtn" disabled>Transcribe File</button>
      </div>
    </div>

    <div class="card">
      <strong>2. Live Microphone Audio</strong>
      <div class="row">
        <button id="recordBtn">Start Live Recording</button>
        <div class="meter-wrap"><div id="meterBar" class="meter-bar"></div></div>
        <span id="recordTimer" class="status">00:00</span>
      </div>
      <div class="row">
        <label><input id="liveChunkToggle" type="checkbox" checked /> Live chunked transcription (every 3s)</label>
      </div>
    </div>

    <div class="card">
      <div class="row" style="justify-content: space-between;">
        <strong>Transcription</strong>
        <button id="clearBtn" style="background: #334155;">Clear</button>
      </div>
      <textarea id="output" placeholder="Transcribed text will appear here..."></textarea>
      <div id="status" class="status">Ready</div>
    </div>
  </div>

  <script>
    const TARGET_SR = 16000;
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const fileNameEl = document.getElementById("fileName");
    const transcribeFileBtn = document.getElementById("transcribeFileBtn");
    const recordBtn = document.getElementById("recordBtn");
    const meterBar = document.getElementById("meterBar");
    const recordTimer = document.getElementById("recordTimer");
    const liveChunkToggle = document.getElementById("liveChunkToggle");
    const outputEl = document.getElementById("output");
    const statusEl = document.getElementById("status");
    const clearBtn = document.getElementById("clearBtn");
    const languageEl = document.getElementById("language");
    const promptEl = document.getElementById("prompt");

    let selectedFile = null;
    let isRecording = false;
    let mediaStream = null;
    let audioCtx = null;
    let processor = null;
    let sourceNode = null;
    let recordedSamples = [];
    let chunkSamples = [];
    let timerInterval = null;
    let chunkInterval = null;
    let recordStart = 0;

    clearBtn.onclick = () => { outputEl.value = ""; };

    dropzone.onclick = () => fileInput.click();
    dropzone.ondragover = (e) => { e.preventDefault(); dropzone.classList.add("dragover"); };
    dropzone.ondragleave = () => dropzone.classList.remove("dragover");
    dropzone.ondrop = (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
    };
    fileInput.onchange = () => {
      if (fileInput.files.length) selectFile(fileInput.files[0]);
    };

    function selectFile(file) {
      selectedFile = file;
      fileNameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      transcribeFileBtn.disabled = false;
    }

    function encodeWav(samples, sampleRate) {
      const buffer = new ArrayBuffer(44 + samples.length * 2);
      const view = new DataView(buffer);
      const writeStr = (offset, str) => {
        for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
      };
      writeStr(0, "RIFF");
      view.setUint32(4, 36 + samples.length * 2, true);
      writeStr(8, "WAVE");
      writeStr(12, "fmt ");
      view.setUint32(16, 16, true);
      view.setUint16(20, 1, true);
      view.setUint16(22, 1, true);
      view.setUint32(24, sampleRate, true);
      view.setUint32(28, sampleRate * 2, true);
      view.setUint16(32, 2, true);
      view.setUint16(34, 16, true);
      writeStr(36, "data");
      view.setUint32(40, samples.length * 2, true);
      let offset = 44;
      for (let i = 0; i < samples.length; i++, offset += 2) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      }
      return new Blob([view], { type: "audio/wav" });
    }

    function downsample(buffer, inRate, outRate) {
      if (inRate === outRate) return buffer;
      const ratio = inRate / outRate;
      const newLen = Math.round(buffer.length / ratio);
      const result = new Float32Array(newLen);
      for (let i = 0; i < newLen; i++) {
        const start = Math.floor(i * ratio);
        const end = Math.min(buffer.length, Math.floor((i + 1) * ratio));
        let sum = 0;
        for (let j = start; j < end; j++) sum += buffer[j];
        result[i] = end > start ? sum / (end - start) : 0;
      }
      return result;
    }

    async function decodeFileTo16kWav(file) {
      const arrayBuf = await file.arrayBuffer();
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const decoded = await ctx.decodeAudioData(arrayBuf);
      const mono = new Float32Array(decoded.length);
      for (let ch = 0; ch < decoded.numberOfChannels; ch++) {
        const data = decoded.getChannelData(ch);
        for (let i = 0; i < decoded.length; i++) mono[i] += data[i] / decoded.numberOfChannels;
      }
      const resampled = downsample(mono, decoded.sampleRate, TARGET_SR);
      await ctx.close();
      return encodeWav(resampled, TARGET_SR);
    }

    async function sendWav(wavBlob, append = false) {
      const form = new FormData();
      form.append("file", wavBlob, "audio.wav");
      form.append("language", languageEl.value);
      form.append("prompt", promptEl.value);
      statusEl.textContent = "Transcribing...";
      const res = await fetch("/api/transcribe", { method: "POST", body: form });
      if (!res.ok) {
        const err = await res.text();
        statusEl.textContent = `Error: ${err}`;
        return;
      }
      const data = await res.json();
      const text = (data.text || "").trim();
      if (text) {
        outputEl.value = append && outputEl.value ? `${outputEl.value} ${text}` : text;
      }
      statusEl.textContent = "Ready";
    }

    transcribeFileBtn.onclick = async () => {
      if (!selectedFile) return;
      transcribeFileBtn.disabled = true;
      try {
        statusEl.textContent = "Decoding audio...";
        const wav = await decodeFileTo16kWav(selectedFile);
        await sendWav(wav, false);
      } catch (err) {
        statusEl.textContent = `Error: ${err.message}`;
      } finally {
        transcribeFileBtn.disabled = false;
      }
    };

    function mergeBuffers(chunks) {
      let total = 0;
      for (const c of chunks) total += c.length;
      const out = new Float32Array(total);
      let offset = 0;
      for (const c of chunks) {
        out.set(c, offset);
        offset += c.length;
      }
      return out;
    }

    recordBtn.onclick = async () => {
      if (!isRecording) {
        try {
          mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
          audioCtx = new (window.AudioContext || window.webkitAudioContext)();
          sourceNode = audioCtx.createMediaStreamSource(mediaStream);
          processor = audioCtx.createScriptProcessor(4096, 1, 1);
          recordedSamples = [];
          chunkSamples = [];

          processor.onaudioprocess = (e) => {
            const input = e.inputBuffer.getChannelData(0);
            const copy = new Float32Array(input);
            recordedSamples.push(copy);
            chunkSamples.push(copy);
            let peak = 0;
            for (let i = 0; i < input.length; i++) peak = Math.max(peak, Math.abs(input[i]));
            meterBar.style.width = `${Math.min(100, peak * 250)}%`;
          };

          sourceNode.connect(processor);
          processor.connect(audioCtx.destination);
          isRecording = true;
          recordBtn.textContent = "Stop Recording";
          recordBtn.classList.add("danger");
          recordStart = Date.now();
          statusEl.textContent = "Listening...";

          timerInterval = setInterval(() => {
            const sec = Math.floor((Date.now() - recordStart) / 1000);
            const m = String(Math.floor(sec / 60)).padStart(2, "0");
            const s = String(sec % 60).padStart(2, "0");
            recordTimer.textContent = `${m}:${s}`;
          }, 500);

          chunkInterval = setInterval(async () => {
            if (!liveChunkToggle.checked || chunkSamples.length === 0) return;
            const batch = chunkSamples.splice(0, chunkSamples.length);
            const merged = mergeBuffers(batch);
            const resampled = downsample(merged, audioCtx.sampleRate, TARGET_SR);
            const wav = encodeWav(resampled, TARGET_SR);
            await sendWav(wav, true);
          }, 3000);
        } catch (err) {
          statusEl.textContent = `Mic error: ${err.message}`;
        }
      } else {
        isRecording = false;
        clearInterval(timerInterval);
        clearInterval(chunkInterval);
        meterBar.style.width = "0%";
        recordBtn.textContent = "Start Live Recording";
        recordBtn.classList.remove("danger");

        const sr = audioCtx ? audioCtx.sampleRate : TARGET_SR;
        if (processor) processor.disconnect();
        if (sourceNode) sourceNode.disconnect();
        if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
        if (audioCtx) await audioCtx.close();

        if (!liveChunkToggle.checked && recordedSamples.length > 0) {
          const merged = mergeBuffers(recordedSamples);
          const resampled = downsample(merged, sr, TARGET_SR);
          const wav = encodeWav(resampled, TARGET_SR);
          await sendWav(wav, false);
        } else if (liveChunkToggle.checked && chunkSamples.length > 0) {
          const merged = mergeBuffers(chunkSamples);
          const resampled = downsample(merged, sr, TARGET_SR);
          const wav = encodeWav(resampled, TARGET_SR);
          await sendWav(wav, true);
        } else {
          statusEl.textContent = "Ready";
        }
      }
    };
  </script>
</body>
</html>
"""


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    if gufo_process is not None and gufo_process.poll() is None:
        gufo_process.terminate()
        try:
            gufo_process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            gufo_process.kill()


app = FastAPI(title="Qwen3-ASR Web UI", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(HTML_PAGE)


@app.post("/api/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(""),
    prompt: str = Form(""),
):
    data = await file.read()
    result = post_multipart_audio(
        GUFO_URL,
        data,
        file.filename or "audio.wav",
        language=language,
        prompt=prompt,
    )
    return JSONResponse(result)


def main() -> int:
    global gufo_process, GUFO_URL

    parser = argparse.ArgumentParser(description="Run Qwen3-ASR with a Web UI")
    parser.add_argument("--gufo", type=Path, default=DEFAULT_GUFO_EXE, help="Path to gufo.exe")
    parser.add_argument("--model", default=r"C:\AI\gufo-qwen3-asr", help="Model ID or path")
    parser.add_argument("--host", default="127.0.0.1", help="Web UI bind host")
    parser.add_argument("--port", type=int, default=8080, help="Web UI port")
    parser.add_argument("--gufo-port", type=int, default=8081, help="Internal gufo serve port")
    parser.add_argument("--npu", action="store_true", help="Run Qwen3-ASR on XDNA NPU")
    args = parser.parse_args()

    if not args.gufo.exists():
        print(f"Error: gufo executable not found at {args.gufo}", file=sys.stderr)
        return 1

    GUFO_URL = f"http://127.0.0.1:{args.gufo_port}"
    cmd = [
        str(args.gufo),
        "serve",
        "asr",
        "-m",
        args.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.gufo_port),
        "--no-webui",
    ]
    if args.npu:
        cmd.append("--npu")

    print(f"Starting gufo ASR server: {' '.join(cmd)}")
    gufo_process = subprocess.Popen(cmd)

    try:
        wait_for_gufo(GUFO_URL)
        print(f"Web UI ready at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        if gufo_process is not None and gufo_process.poll() is None:
            gufo_process.terminate()
            try:
                gufo_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                gufo_process.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
