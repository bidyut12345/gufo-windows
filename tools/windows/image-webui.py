#!/usr/bin/env python3
"""Minimal WebUI and reverse proxy for Gufo's OpenAI-compatible Image API.

Serves a self-contained image generation and editing UI on --port (default 7860)
and proxies /v1/*, /sdapi/*, /ready, /health, and /props to the Gufo server
(--backend, default http://127.0.0.1:8080). Uses only Python stdlib.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
from email.parser import BytesParser
from email.policy import default as email_default_policy
import glob
import http.client
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gufo Image Studio</title>
<style>
:root {
  --bg: #0f1115;
  --panel: #171a21;
  --panel-2: #1e232d;
  --border: #2a3140;
  --fg: #eef2f7;
  --muted: #98a2b3;
  --accent: #3b82f6;
  --accent-hover: #2563eb;
  --ok: #22c55e;
  --warn: #f59e0b;
  --err: #ef4444;
  --radius: 12px;
}
@media (prefers-color-scheme: light) {
  :root {
    --bg: #f4f5f7;
    --panel: #ffffff;
    --panel-2: #f8fafc;
    --border: #e2e8f0;
    --fg: #0f172a;
    --muted: #64748b;
    --accent: #2563eb;
    --accent-hover: #1d4ed8;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font: 14px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
}
header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 14px 24px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 700;
  font-size: 17px;
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 11px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
  background: var(--panel-2);
  border: 1px solid var(--border);
}
.dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--warn);
}
.dot.ok { background: var(--ok); }
.dot.err { background: var(--err); }
main {
  max-width: 1320px;
  margin: 0 auto;
  padding: 20px 24px 40px;
  display: grid;
  grid-template-columns: 420px 1fr;
  gap: 20px;
  align-items: start;
}
@media (max-width: 960px) {
  main { grid-template-columns: 1fr; }
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
}
.tabs {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 6px;
  padding: 4px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  margin-bottom: 16px;
}
.tab {
  border: 0;
  background: transparent;
  color: var(--muted);
  font: inherit;
  font-weight: 600;
  padding: 8px 12px;
  border-radius: 7px;
  cursor: pointer;
}
.tab.active {
  background: var(--accent);
  color: #fff;
}
label {
  display: block;
  font-size: 12px;
  font-weight: 600;
  color: var(--muted);
  margin: 12px 0 5px;
}
label:first-child { margin-top: 0; }
input, textarea, select {
  width: 100%;
  font: inherit;
  color: var(--fg);
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 10px;
}
textarea {
  min-height: 92px;
  resize: vertical;
}
.row {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px;
}
.row-3 {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr;
  gap: 10px;
}
.hint {
  font-size: 11px;
  color: var(--muted);
  margin-top: 4px;
}
.dropzone {
  border: 2px dashed var(--border);
  border-radius: 10px;
  padding: 16px;
  text-align: center;
  background: var(--panel-2);
  cursor: pointer;
  transition: border-color .15s;
}
.dropzone.drag { border-color: var(--accent); }
.thumbs {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(84px, 1fr));
  gap: 8px;
  margin-top: 10px;
}
.thumb {
  position: relative;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  background: var(--bg);
  aspect-ratio: 1;
}
.thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.thumb .idx {
  position: absolute;
  left: 4px;
  top: 4px;
  background: rgba(0,0,0,.72);
  color: #fff;
  font-size: 11px;
  font-weight: 700;
  padding: 1px 6px;
  border-radius: 999px;
}
.thumb .rm {
  position: absolute;
  right: 4px;
  top: 4px;
  width: 20px;
  height: 20px;
  border: 0;
  border-radius: 50%;
  background: rgba(0,0,0,.72);
  color: #fff;
  cursor: pointer;
  font-size: 12px;
  line-height: 20px;
  padding: 0;
}
.actions {
  display: flex;
  gap: 10px;
  margin-top: 16px;
}
.btn {
  flex: 1;
  border: 0;
  border-radius: 9px;
  padding: 11px 16px;
  font: inherit;
  font-weight: 600;
  cursor: pointer;
  background: var(--accent);
  color: #fff;
}
.btn:hover:not(:disabled) { background: var(--accent-hover); }
.btn:disabled { opacity: .55; cursor: not-allowed; }
.btn.secondary {
  flex: 0 0 auto;
  background: var(--panel-2);
  color: var(--fg);
  border: 1px solid var(--border);
}
.status-bar {
  margin-top: 12px;
  font-size: 13px;
  color: var(--muted);
  min-height: 20px;
}
.status-bar.error { color: var(--err); }
.gallery-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 14px;
}
.gallery-header h2 {
  margin: 0;
  font-size: 16px;
}
.empty {
  text-align: center;
  padding: 64px 20px;
  color: var(--muted);
  border: 1px dashed var(--border);
  border-radius: 10px;
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
  gap: 14px;
}
.result {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
}
.result img {
  width: 100%;
  display: block;
  background: #000;
  cursor: zoom-in;
}
.result-body {
  padding: 10px 12px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.result-prompt {
  font-size: 12px;
  color: var(--fg);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.result-meta {
  font-size: 11px;
  color: var(--muted);
}
.result-actions {
  display: flex;
  gap: 8px;
}
.result-actions button, .result-actions a {
  flex: 1;
  text-align: center;
  text-decoration: none;
  font-size: 12px;
  font-weight: 600;
  padding: 6px 8px;
  border-radius: 7px;
  background: var(--panel);
  color: var(--fg);
  border: 1px solid var(--border);
  cursor: pointer;
}
dialog {
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--panel);
  color: var(--fg);
  padding: 10px;
  max-width: 92vw;
  max-height: 92vh;
}
dialog::backdrop { background: rgba(0,0,0,.78); }
dialog img { max-width: 88vw; max-height: 82vh; display: block; border-radius: 8px; }
.progress-wrap {
  width: 100%;
  height: 8px;
  border-radius: 999px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  overflow: hidden;
  margin-top: 10px;
}
.progress-fill {
  height: 100%;
  width: 0%;
  background: var(--accent);
  transition: width .2s ease;
}
.upscale-preview {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-top: 10px;
  padding: 8px 10px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--panel-2);
}
.upscale-preview img {
  width: 64px;
  height: 64px;
  object-fit: cover;
  border-radius: 6px;
  background: var(--bg);
}
.modal-card {
  width: min(420px, 88vw);
  padding: 16px;
}
.modal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}
.modal-head h3 { margin: 0; font-size: 15px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span>Gufo Image Studio</span>
  </div>
  <div class="badge" id="healthBadge">
    <span class="dot" id="healthDot"></span>
    <span id="healthText">Checking server...</span>
  </div>
</header>

<main>
  <section class="card">
    <div class="tabs">
      <button class="tab active" id="tabGen" type="button">Generate</button>
      <button class="tab" id="tabEdit" type="button">Edit</button>
      <button class="tab" id="tabUpscale" type="button">Upscale</button>
    </div>

    <form id="studioForm">
      <div id="editSection" style="display:none;">
        <label>Reference Images (up to 10 PNG/JPEG, referred to in upload order)</label>
        <div class="dropzone" id="dropzone">
          <div>Drop images here or click to browse</div>
          <div class="hint">In your prompt, refer to images as "first image", "second image", etc.</div>
          <input id="fileInput" type="file" accept="image/png,image/jpeg" multiple hidden>
        </div>
        <div class="thumbs" id="thumbs"></div>
      </div>

      <div id="upscaleSection" style="display:none;">
        <label>Source Image (PNG/JPEG/WebP)</label>
        <div class="dropzone" id="upscaleDropzone">
          <div>Drop image here or click to browse</div>
          <div class="hint">Lossless PNG output with alpha preservation</div>
          <input id="upscaleFileInput" type="file" accept="image/png,image/jpeg,image/webp" hidden>
        </div>
        <div class="upscale-preview" id="upscalePreviewWrap" style="display:none;">
          <img id="upscalePreviewImg" alt="Source preview">
          <div style="flex:1; min-width:0;">
            <div id="upscaleSourceName" style="font-size:12px; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;"></div>
            <div id="upscaleSourceMeta" class="hint"></div>
          </div>
          <button class="btn secondary" id="clearUpscaleBtn" type="button" style="padding:5px 10px; font-size:12px;">Clear</button>
        </div>

        <div class="row" style="margin-top:12px;">
          <div>
            <label for="upscaleMode">Upscaler Model</label>
            <select id="upscaleMode">
              <option value="quality" selected>Quality AI (Real-ESRGAN 4x)</option>
              <option value="fast">Fast AI (ESPCN 3x)</option>
              <option value="seedvr2-3b">SeedVR2 3B (BF16/FP16, Gufo)</option>
              <option value="seedvr2-7b">SeedVR2 7B (BF16/FP16, Gufo)</option>
              <option value="diffusion">Diffusion Refine (Qwen-Image)</option>
            </select>
          </div>
          <div>
            <label for="upscaleTarget">Scale / Target</label>
            <select id="upscaleTarget">
              <option value="2x" selected>2x</option>
              <option value="3x">3x</option>
              <option value="4x">4x</option>
              <option value="2k">2K Long Edge (2048px)</option>
              <option value="4k">4K Long Edge (3840px)</option>
            </select>
          </div>
        </div>
        <div class="hint" id="upscaleTargetHint">Select an image to preview target dimensions.</div>
        <div class="hint" id="upscaleBackendHint"></div>
      </div>

      <div id="genInitSection">
        <label for="initFile">Optional Start Image (img2img)</label>
        <input id="initFile" type="file" accept="image/png,image/jpeg">
      </div>

      <div id="promptFieldsWrap">
        <label for="prompt">Prompt</label>
        <textarea id="prompt" placeholder="A red ceramic teapot on a wooden table, warm morning light"></textarea>

        <label for="negativePrompt">Negative Prompt (used when Guidance Scale &gt; 1)</label>
        <input id="negativePrompt" type="text" placeholder="Optional">
      </div>

      <div id="genSizeRow" class="row">
        <div>
          <label for="sizePreset">Size</label>
          <select id="sizePreset">
            <option value="auto">auto (1024x1024 or ref ratio)</option>
            <optgroup label="Square (1:1)">
              <option value="512x512">512x512 (1:1 Fast)</option>
              <option value="768x768">768x768 (1:1)</option>
              <option value="1024x1024" selected>1024x1024 (1:1 Default)</option>
              <option value="1536x1536">1536x1536 (1:1 2.4MP)</option>
              <option value="2048x2048">2048x2048 (1:1 2K Max 4MP)</option>
            </optgroup>
            <optgroup label="Landscape">
              <option value="1152x896">1152x896 (4:3)</option>
              <option value="1216x832">1216x832 (3:2)</option>
              <option value="1344x768">1344x768 (16:9)</option>
              <option value="1536x1024">1536x1024 (3:2)</option>
              <option value="1920x1088">1920x1088 (16:9 FHD)</option>
              <option value="2048x1536">2048x1536 (4:3 3.1MP)</option>
              <option value="2304x1536">2304x1536 (3:2 3.5MP)</option>
              <option value="2560x1440">2560x1440 (16:9 QHD)</option>
              <option value="2720x1536">2720x1536 (16:9 Max 4MP)</option>
              <option value="2560x1088">2560x1088 (21:9 Ultrawide)</option>
              <option value="3072x1280">3072x1280 (21:9 Max 4MP)</option>
            </optgroup>
            <optgroup label="Portrait">
              <option value="896x1152">896x1152 (3:4)</option>
              <option value="832x1216">832x1216 (2:3)</option>
              <option value="768x1344">768x1344 (9:16)</option>
              <option value="1024x1536">1024x1536 (2:3)</option>
              <option value="1088x1920">1088x1920 (9:16 FHD)</option>
              <option value="1536x2048">1536x2048 (3:4 3.1MP)</option>
              <option value="1536x2304">1536x2304 (2:3 3.5MP)</option>
              <option value="1440x2560">1440x2560 (9:16 QHD)</option>
              <option value="1536x2720">1536x2720 (9:16 Max 4MP)</option>
            </optgroup>
            <option value="custom">Custom...</option>
          </select>
        </div>
        <div id="customSizeWrap" style="display:none;">
          <label for="customSize">Custom WxH (mult. of 32)</label>
          <input id="customSize" type="text" value="1024x1024" placeholder="1024x1024">
        </div>
        <div id="stepsWrap">
          <label for="steps">Steps (2.1 = 40, Turbo = 8)</label>
          <input id="steps" type="number" min="2" max="100" value="8" placeholder="auto">
        </div>
      </div>

      <div id="genParamsWrap">
        <div class="row-3">
          <div>
            <label for="guidance" title="1 = default for Qwen-Image-2.1 (higher values without negative prompt can soften faces/details)">Guidance (1 = default)</label>
            <input id="guidance" type="number" min="0" max="100" step="0.5" value="1" title="1 = default for Qwen-Image-2.1 (higher values without negative prompt can soften faces/details)">
          </div>
          <div>
            <label for="strength">Strength (1 = ref edit)</label>
            <input id="strength" type="number" min="0.01" max="1" step="any" value="1">
          </div>
          <div>
            <label for="count">Count (n)</label>
            <input id="count" type="number" min="1" max="10" value="1">
          </div>
        </div>

        <div class="row">
          <div>
            <label for="seed">Seed (empty = random)</label>
            <input id="seed" type="number" min="0" placeholder="Random">
          </div>
          <div>
            <label for="background">Background</label>
            <select id="background">
              <option value="auto" selected>auto</option>
              <option value="opaque">opaque</option>
              <option value="transparent">transparent</option>
            </select>
          </div>
        </div>

        <label for="modelName">Model ID</label>
        <input id="modelName" type="text" value="DEFAULT_MODEL_PLACEHOLDER">

        <div id="loraSection" style="display:none; margin-top:12px;">
          <label>LoRA Adapters</label>
          <div id="loraList" style="display:flex; flex-direction:column; gap:6px;"></div>
        </div>
      </div>

      <div id="upscaleSeedWrap" style="display:none; margin-top:12px;">
        <label for="upscaleSeed">Seed (optional, SeedVR2)</label>
        <input id="upscaleSeed" type="number" min="0" placeholder="Random">
      </div>

      <div id="postUpscaleWrap" class="row" style="margin-top:12px;">
        <div>
          <label for="postUpscaleScale">Post-Gen Upscale</label>
          <select id="postUpscaleScale">
            <option value="none" selected>Off</option>
            <option value="2">2x</option>
            <option value="3">3x</option>
            <option value="4">4x</option>
          </select>
        </div>
        <div>
          <label for="postUpscaleMode">Upscaler Model</label>
          <select id="postUpscaleMode">
            <option value="quality" selected>Quality AI (Real-ESRGAN 4x)</option>
            <option value="fast">Fast AI (ESPCN 3x)</option>
            <option value="seedvr2-3b">SeedVR2 3B (BF16/FP16, Gufo)</option>
            <option value="seedvr2-7b">SeedVR2 7B (BF16/FP16, Gufo)</option>
          </select>
        </div>
      </div>

      <div class="actions">
        <button class="btn" id="runBtn" type="submit">Generate Image</button>
        <button class="btn secondary" id="cancelUpscaleBtn" type="button" style="display:none;">Cancel</button>
      </div>
      <div class="progress-wrap" id="upscaleProgressWrap" style="display:none;">
        <div class="progress-fill" id="upscaleProgressBar"></div>
      </div>
      <div class="status-bar" id="statusBar"></div>
    </form>
  </section>

  <section class="card">
    <div class="gallery-header">
      <h2>Results</h2>
      <button class="btn secondary" id="clearBtn" type="button">Clear</button>
    </div>
    <div class="empty" id="emptyState">Generated and edited images will appear here.</div>
    <div class="grid" id="gallery"></div>
  </section>
</main>

<dialog id="lightbox">
  <img id="lightboxImg" alt="Preview">
</dialog>

<dialog id="upscaleDialog">
  <div class="modal-card" id="upscaleDialogCard">
    <div class="modal-head">
      <h3>Upscale Image</h3>
      <button class="btn secondary" id="closeUpscaleDlgBtn" type="button" style="padding:4px 10px;">x</button>
    </div>
    <div class="hint" id="dlgUpscaleSrcMeta" style="margin-bottom:10px;"></div>
    <label for="dlgUpscaleMode">Upscaler Model</label>
    <select id="dlgUpscaleMode">
      <option value="quality" selected>Quality AI (Real-ESRGAN 4x)</option>
      <option value="fast">Fast AI (ESPCN 3x)</option>
      <option value="seedvr2-3b">SeedVR2 3B (BF16/FP16, Gufo)</option>
      <option value="seedvr2-7b">SeedVR2 7B (BF16/FP16, Gufo)</option>
      <option value="diffusion">Diffusion Refine (Qwen-Image)</option>
    </select>
    <label for="dlgUpscaleTarget">Scale / Target</label>
    <select id="dlgUpscaleTarget">
      <option value="2x" selected>2x</option>
      <option value="3x">3x</option>
      <option value="4x">4x</option>
      <option value="2k">2K Long Edge (2048px)</option>
      <option value="4k">4K Long Edge (3840px)</option>
    </select>
    <div class="hint" id="dlgUpscaleHint" style="margin-top:8px;"></div>
    <div class="actions">
      <button class="btn secondary" id="cancelUpscaleDlgBtn" type="button">Cancel</button>
      <button class="btn" id="confirmUpscaleDlgBtn" type="button">Upscale</button>
    </div>
  </div>
</dialog>

<script>
"use strict";
const $ = (id) => document.getElementById(id);

let mode = "generate";
let editFiles = [];
let upscaleFile = null;
let upscaleSrcDims = { w: 0, h: 0 };
let upscalePreviewUrl = null;
let activeUpscaleTaskId = null;
let upscalerCaps = null;
let upscaleDialogCtx = null;
let busy = false;

function syncUpscaleUiVisibility() {
  const upMode = $("upscaleMode").value;
  const isUpscale = mode === "upscale";
  const isDiffusionUpscale = isUpscale && upMode === "diffusion";
  const isSeedVr2 = isUpscale && (upMode === "seedvr2-3b" || upMode === "seedvr2-7b");

  $("promptFieldsWrap").style.display = (!isUpscale || isDiffusionUpscale) ? "block" : "none";
  $("genSizeRow").style.display = isUpscale ? "none" : "grid";
  $("genParamsWrap").style.display = (!isUpscale || isDiffusionUpscale) ? "block" : "none";
  $("upscaleSeedWrap").style.display = isSeedVr2 ? "block" : "none";
  $("postUpscaleWrap").style.display = isUpscale ? "none" : "grid";
  updateUpscaleTargetHint();
}

function setMode(next) {
  mode = next;
  $("tabGen").classList.toggle("active", mode === "generate");
  $("tabEdit").classList.toggle("active", mode === "edit");
  $("tabUpscale").classList.toggle("active", mode === "upscale");
  $("editSection").style.display = mode === "edit" ? "block" : "none";
  $("genInitSection").style.display = mode === "generate" ? "block" : "none";
  $("upscaleSection").style.display = mode === "upscale" ? "block" : "none";
  if (mode === "edit" && !$("sizePreset").dataset.touched) {
    $("sizePreset").value = "auto";
    $("customSizeWrap").style.display = "none";
  }
  if (busy) {
    $("runBtn").textContent = mode === "edit" ? "Editing..." : (mode === "upscale" ? "Upscaling..." : "Generating...");
  } else {
    $("runBtn").textContent = mode === "edit" ? "Edit Image" : (mode === "upscale" ? "Upscale Image" : "Generate Image");
  }
  syncUpscaleUiVisibility();
}

$("tabGen").onclick = () => setMode("generate");
$("tabEdit").onclick = () => setMode("edit");
$("tabUpscale").onclick = () => setMode("upscale");
$("upscaleMode").onchange = () => {
  $("upscaleMode").dataset.touched = "1";
  syncUpscaleUiVisibility();
};
$("upscaleTarget").onchange = () => updateUpscaleTargetHint();

$("sizePreset").onchange = () => {
  $("sizePreset").dataset.touched = "1";
  $("customSizeWrap").style.display = $("sizePreset").value === "custom" ? "block" : "none";
};

function renderThumbs() {
  const wrap = $("thumbs");
  wrap.innerHTML = "";
  editFiles.forEach((file, idx) => {
    const div = document.createElement("div");
    div.className = "thumb";
    const img = document.createElement("img");
    img.src = URL.createObjectURL(file);
    img.onload = () => URL.revokeObjectURL(img.src);
    const badge = document.createElement("span");
    badge.className = "idx";
    badge.textContent = String(idx + 1);
    const rm = document.createElement("button");
    rm.type = "button";
    rm.className = "rm";
    rm.textContent = "x";
    rm.onclick = (e) => {
      e.stopPropagation();
      editFiles.splice(idx, 1);
      renderThumbs();
    };
    div.append(img, badge, rm);
    wrap.appendChild(div);
  });
}

function addFiles(files) {
  for (const f of files) {
    if (!f.type.startsWith("image/")) continue;
    if (editFiles.length >= 10) break;
    editFiles.push(f);
  }
  renderThumbs();
}

const dz = $("dropzone");
dz.onclick = () => $("fileInput").click();
$("fileInput").onchange = (e) => {
  addFiles(e.target.files);
  e.target.value = "";
};
dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("drag"); };
dz.ondragleave = () => dz.classList.remove("drag");
dz.ondrop = (e) => {
  e.preventDefault();
  dz.classList.remove("drag");
  addFiles(e.dataTransfer.files);
};

function setUpscaleFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  upscaleFile = file;
  if (upscalePreviewUrl) {
    URL.revokeObjectURL(upscalePreviewUrl);
    upscalePreviewUrl = null;
  }
  const objUrl = URL.createObjectURL(file);
  upscalePreviewUrl = objUrl;
  $("upscalePreviewImg").src = objUrl;
  $("upscaleSourceName").textContent = file.name || "image.png";
  $("upscaleSourceMeta").textContent = "Reading dimensions...";
  $("upscalePreviewWrap").style.display = "flex";
  const probe = new Image();
  probe.onload = () => {
    upscaleSrcDims = { w: probe.naturalWidth || 0, h: probe.naturalHeight || 0 };
    $("upscaleSourceMeta").textContent = `${upscaleSrcDims.w}x${upscaleSrcDims.h} px`;
    updateUpscaleTargetHint();
  };
  probe.src = objUrl;
}

function clearUpscaleFile() {
  upscaleFile = null;
  upscaleSrcDims = { w: 0, h: 0 };
  $("upscaleFileInput").value = "";
  if (upscalePreviewUrl) {
    URL.revokeObjectURL(upscalePreviewUrl);
    upscalePreviewUrl = null;
  }
  $("upscalePreviewImg").removeAttribute("src");
  $("upscalePreviewWrap").style.display = "none";
  updateUpscaleTargetHint();
}

const upDz = $("upscaleDropzone");
upDz.onclick = () => $("upscaleFileInput").click();
$("upscaleFileInput").onchange = (e) => {
  if (e.target.files && e.target.files[0]) setUpscaleFile(e.target.files[0]);
  e.target.value = "";
};
upDz.ondragover = (e) => { e.preventDefault(); upDz.classList.add("drag"); };
upDz.ondragleave = () => upDz.classList.remove("drag");
upDz.ondrop = (e) => {
  e.preventDefault();
  upDz.classList.remove("drag");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) setUpscaleFile(e.dataTransfer.files[0]);
};
$("clearUpscaleBtn").onclick = clearUpscaleFile;

function parseTargetChoice(targetVal) {
  if (targetVal === "2k") return { scale: 2, targetLongEdge: 2048, label: "2K" };
  if (targetVal === "4k") return { scale: 4, targetLongEdge: 3840, label: "4K" };
  const s = parseInt(targetVal, 10);
  const scale = Number.isFinite(s) && s >= 1 && s <= 4 ? s : 2;
  return { scale, targetLongEdge: 0, label: `${scale}x` };
}

function computeTargetDimsClient(inW, inH, targetVal, upMode) {
  const { scale, targetLongEdge } = parseTargetChoice(targetVal);
  const align = upMode === "diffusion" ? 32 : ((upMode === "seedvr2-3b" || upMode === "seedvr2-7b") ? 16 : 1);
  const maxPixels = upMode === "diffusion" ? 4194304 : ((upMode === "seedvr2-3b" || upMode === "seedvr2-7b") ? 8000000 : 0);

  let w, h;
  if (targetLongEdge > 0) {
    const ratio = targetLongEdge / Math.max(1, Math.max(inW, inH));
    w = Math.round(inW * ratio);
    h = Math.round(inH * ratio);
  } else {
    w = inW * scale;
    h = inH * scale;
  }
  if (align > 1) {
    w = Math.max(align, Math.round(w / align) * align);
    h = Math.max(align, Math.round(h / align) * align);
  } else {
    w = Math.max(1, w);
    h = Math.max(1, h);
  }
  if (maxPixels > 0 && w * h > maxPixels) {
    const s = Math.sqrt(maxPixels / (w * h));
    if (align > 1) {
      w = Math.max(align, Math.floor((w * s) / align) * align);
      h = Math.max(align, Math.floor((h * s) / align) * align);
      while (w * h > maxPixels && (w > align || h > align)) {
        if (w >= h && w > align) w -= align;
        else if (h > align) h -= align;
        else break;
      }
    } else {
      w = Math.max(1, Math.floor(w * s));
      h = Math.max(1, Math.floor(h * s));
    }
  }
  return { w, h };
}

function buildTargetHintText(inW, inH, targetVal, upMode) {
  if (!inW || !inH) return "Select an image to preview target dimensions.";
  const { w, h } = computeTargetDimsClient(inW, inH, targetVal, upMode);
  let note = "";
  if (upMode === "seedvr2-3b" || upMode === "seedvr2-7b") {
    note = " (16px aligned, capped at ~8 MP single-pass)";
  } else if (upMode === "diffusion") {
    note = " (32px aligned, capped at 4 MP)";
  }
  return `Target: ${inW}x${inH} -> ${w}x${h}${note}`;
}

function updateUpscaleTargetHint() {
  if (!$("upscaleTargetHint")) return;
  $("upscaleTargetHint").textContent = buildTargetHintText(
    upscaleSrcDims.w,
    upscaleSrcDims.h,
    $("upscaleTarget").value,
    $("upscaleMode").value
  );
}

function applyUpscalerCapabilities(caps) {
  upscalerCaps = caps;
  const byId = {};
  for (const m of (caps.models || [])) byId[m.id] = m;

  const syncSelect = (sel) => {
    if (!sel) return;
    for (const opt of sel.options) {
      const m = byId[opt.value];
      if (!m) continue;
      if (!opt.dataset.baseLabel) opt.dataset.baseLabel = opt.textContent;
      opt.disabled = !m.available;
      opt.textContent = m.available
        ? opt.dataset.baseLabel
        : `${opt.dataset.baseLabel} (${m.reason || "unavailable"})`;
    }
    if (sel.options[sel.selectedIndex] && sel.options[sel.selectedIndex].disabled) {
      sel.value = caps.default_mode || "quality";
    }
  };

  syncSelect($("upscaleMode"));
  syncSelect($("postUpscaleMode"));
  syncSelect($("dlgUpscaleMode"));

  if (caps.default_mode) {
    if (!$("upscaleMode").dataset.touched) $("upscaleMode").value = caps.default_mode;
    if (!$("postUpscaleMode").dataset.touched) $("postUpscaleMode").value = caps.default_mode;
    if (!$("dlgUpscaleMode").dataset.touched) $("dlgUpscaleMode").value = caps.default_mode;
  }

  const epLabel = caps.ort_ep ? `ONNX Runtime: ${caps.ort_ep}` : "OpenCL fallback";
  const svReady = (byId["seedvr2-3b"] && byId["seedvr2-3b"].available) || (byId["seedvr2-7b"] && byId["seedvr2-7b"].available);
  $("upscaleBackendHint").textContent = svReady
    ? `${epLabel} | SeedVR2 ready`
    : `${epLabel} | SeedVR2 weights not detected`;
  syncUpscaleUiVisibility();
}

async function loadUpscalerCapabilities() {
  try {
    const r = await fetch("/api/upscalers");
    if (!r.ok) return;
    const caps = await r.json();
    applyUpscalerCapabilities(caps);
  } catch {}
}

$("postUpscaleMode").onchange = () => { $("postUpscaleMode").dataset.touched = "1"; };
$("dlgUpscaleMode").onchange = () => {
  $("dlgUpscaleMode").dataset.touched = "1";
  updateUpscaleDialogHint();
};
$("dlgUpscaleTarget").onchange = () => updateUpscaleDialogHint();

function updateUpscaleDialogHint() {
  if (!upscaleDialogCtx) return;
  $("dlgUpscaleHint").textContent = buildTargetHintText(
    upscaleDialogCtx.srcW,
    upscaleDialogCtx.srcH,
    $("dlgUpscaleTarget").value,
    $("dlgUpscaleMode").value
  );
}

function openUpscaleDialog(dataUrl, srcW, srcH, promptText) {
  upscaleDialogCtx = { dataUrl, srcW, srcH, promptText };
  $("dlgUpscaleSrcMeta").textContent = `Source image: ${srcW}x${srcH}`;
  updateUpscaleDialogHint();
  $("upscaleDialog").showModal();
}

$("closeUpscaleDlgBtn").onclick = () => $("upscaleDialog").close();
$("cancelUpscaleDlgBtn").onclick = () => $("upscaleDialog").close();
$("upscaleDialog").onclick = (e) => {
  if (e.target === $("upscaleDialog")) $("upscaleDialog").close();
};
$("confirmUpscaleDlgBtn").onclick = () => {
  if (!upscaleDialogCtx) return;
  const ctx = upscaleDialogCtx;
  const upMode = $("dlgUpscaleMode").value;
  const targetVal = $("dlgUpscaleTarget").value;
  $("upscaleDialog").close();
  if (upMode === "diffusion") {
    runDiffusionUpscale(ctx.dataUrl, ctx.srcW, ctx.srcH, targetVal, ctx.promptText || "high detail image");
  } else {
    runUpscaleJob({
      dataUrl: ctx.dataUrl,
      upMode,
      targetVal,
      seedStr: $("upscaleSeed").value.trim() || $("seed").value.trim(),
      promptText: ctx.promptText || "Upscaled image",
    });
  }
};

function syncDefaultSteps(modelId) {
  if (!$("steps").dataset.touched) {
    $("steps").value = /turbo/i.test(modelId || "") ? "8" : "40";
  }
}
syncDefaultSteps($("modelName").value);

let lorasLoaded = false;

async function loadLoras() {
  if (lorasLoaded) return;
  try {
    const r = await fetch("/sdapi/v1/loras");
    if (!r.ok) return;
    const list = await r.json();
    lorasLoaded = true;
    const wrap = $("loraList");
    wrap.innerHTML = "";
    if (!Array.isArray(list) || list.length === 0) {
      $("loraSection").style.display = "none";
      return;
    }
    $("loraSection").style.display = "block";
    for (const item of list) {
      const name = item.name || item.alias;
      if (!name) continue;
      const row = document.createElement("div");
      row.style.cssText = "display:flex; align-items:center; gap:8px; background:var(--panel-2); border:1px solid var(--border); border-radius:8px; padding:6px 10px;";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.style.width = "auto";
      cb.dataset.loraName = name;
      const hasDefault = item.default_scale !== null && item.default_scale !== undefined;
      cb.checked = hasDefault;
      const lbl = document.createElement("span");
      lbl.textContent = name;
      lbl.style.cssText = "flex:1; font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;";
      const sc = document.createElement("input");
      sc.type = "number";
      sc.step = "0.05";
      sc.min = "-10";
      sc.max = "10";
      sc.value = hasDefault ? String(item.default_scale) : "0.8";
      sc.style.width = "72px";
      sc.title = "LoRA scale";
      row.append(cb, lbl, sc);
      wrap.appendChild(row);
    }
  } catch {}
}

function selectedLoras() {
  if (!lorasLoaded) return null;
  const rows = $("loraList").children;
  if (!rows.length) return null;
  const out = [];
  for (const row of rows) {
    const cb = row.querySelector("input[type=checkbox]");
    const sc = row.querySelector("input[type=number]");
    if (cb && cb.checked) {
      const parsed = parseFloat(sc.value);
      out.push({ name: cb.dataset.loraName, scale: Number.isFinite(parsed) ? parsed : 0.8 });
    }
  }
  return out;
}

async function pollHealth() {
  try {
    const r = await fetch("/ready");
    if (r.ok) {
      $("healthDot").className = "dot ok";
      loadLoras();
      let modelInfo = "";
      try {
        const mr = await fetch("/v1/models");
        if (mr.ok) {
          const mj = await mr.json();
          if (mj.data && mj.data.length > 0) {
            const id = mj.data[0].id;
            modelInfo = id;
            if (!$("modelName").dataset.touched) {
              $("modelName").value = id;
              syncDefaultSteps(id);
            }
          }
        }
      } catch (_) {}
      $("healthText").textContent = modelInfo ? `Ready: ${modelInfo}` : "Server ready";
    } else {
      $("healthDot").className = "dot";
      $("healthText").textContent = "Loading model...";
    }
  } catch (_) {
    $("healthDot").className = "dot err";
    $("healthText").textContent = "Server offline";
  }
}
$("steps").oninput = () => { $("steps").dataset.touched = "1"; };
$("modelName").oninput = () => {
  $("modelName").dataset.touched = "1";
  syncDefaultSteps($("modelName").value);
};
loadUpscalerCapabilities();
pollHealth();
setInterval(pollHealth, 3000);

function getSizeValue() {
  const p = $("sizePreset").value;
  return p === "custom" ? $("customSize").value.trim() : p;
}

function fileToDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

function dataUrlToFile(dataUrl, name) {
  const [meta, b64] = dataUrl.split(",");
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return new File([arr], name, { type: "image/png" });
}

function addResult(b64, promptText, metaText) {
  $("emptyState").style.display = "none";
  const url = `data:image/png;base64,${b64}`;
  const card = document.createElement("div");
  card.className = "result";

  const img = document.createElement("img");
  img.src = url;
  img.alt = promptText;
  img.onclick = () => {
    $("lightboxImg").src = url;
    $("lightbox").showModal();
  };

  const body = document.createElement("div");
  body.className = "result-body";

  const p = document.createElement("div");
  p.className = "result-prompt";
  p.textContent = promptText;

  const meta = document.createElement("div");
  meta.className = "result-meta";
  meta.textContent = metaText;

  const actions = document.createElement("div");
  actions.className = "result-actions";

  const dl = document.createElement("a");
  dl.href = url;
  dl.download = `gufo-${Date.now()}.png`;
  dl.textContent = "Download";

  const toEdit = document.createElement("button");
  toEdit.type = "button";
  toEdit.textContent = "Send to Edit";
  toEdit.onclick = () => {
    addFiles([dataUrlToFile(url, `generated-${Date.now()}.png`)]);
    setMode("edit");
  };

  const toUpscale = document.createElement("button");
  toUpscale.type = "button";
  toUpscale.textContent = "To Upscale";
  toUpscale.onclick = () => {
    setUpscaleFile(dataUrlToFile(url, `generated-${Date.now()}.png`));
    setMode("upscale");
  };

  const upscaleBtn = document.createElement("button");
  upscaleBtn.type = "button";
  upscaleBtn.textContent = "Upscale...";
  upscaleBtn.onclick = () => openUpscaleDialog(url, img.naturalWidth || 1024, img.naturalHeight || 1024, promptText);

  actions.append(dl, toEdit, toUpscale, upscaleBtn);
  body.append(p, meta, actions);
  card.append(img, body);
  $("gallery").prepend(card);
}

$("lightbox").onclick = () => $("lightbox").close();
$("clearBtn").onclick = () => {
  $("gallery").innerHTML = "";
  $("emptyState").style.display = "block";
};

function formatDuration(sec) {
  const s = Math.max(0, sec);
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const rem = Math.floor(s % 60);
  return `${m}m ${String(rem).padStart(2, "0")}s`;
}

function parseDims(sizeStr) {
  const m = /^(\d+)x(\d+)$/i.exec(sizeStr || "");
  if (!m) return { w: 1024, h: 1024 };
  return { w: parseInt(m[1], 10), h: parseInt(m[2], 10) };
}

function requestWorkUnits(sizeStr, steps, guidance, count) {
  const { w, h } = parseDims(sizeStr);
  const mp = Math.max(0.25, (w * h) / (1024 * 1024));
  const cfgFactor = guidance > 1 ? 2.0 : 1.0;
  return Math.max(1, steps * cfgFactor * mp * Math.max(1, count));
}

function estimateTotalSec(isEdit, sizeStr, steps, guidance, count) {
  const units = requestWorkUnits(sizeStr, steps, guidance, count);
  let rate = 1.6;
  try {
    const saved = parseFloat(localStorage.getItem("gufo_img_sec_per_unit") || "");
    if (Number.isFinite(saved) && saved > 0.1 && saved < 30) rate = saved;
  } catch {}
  const overhead = isEdit ? 5.5 : 4.5;
  return overhead + units * rate;
}

function recordTiming(isEdit, sizeStr, steps, guidance, count, totalSec) {
  const overhead = isEdit ? 5.5 : 4.5;
  const units = requestWorkUnits(sizeStr, steps, guidance, count);
  const rate = (totalSec - overhead) / units;
  if (!Number.isFinite(rate) || rate <= 0.1 || rate >= 30) return;
  try {
    const prev = parseFloat(localStorage.getItem("gufo_img_sec_per_unit") || "");
    const next = Number.isFinite(prev) && prev > 0.1 ? (prev * 0.6 + rate * 0.4) : rate;
    localStorage.setItem("gufo_img_sec_per_unit", next.toFixed(4));
  } catch {}
}

function setUpscaleProgressUi(active, pct = 0) {
  $("upscaleProgressWrap").style.display = active ? "block" : "none";
  $("upscaleProgressBar").style.width = `${Math.max(0, Math.min(100, pct))}%`;
  $("cancelUpscaleBtn").style.display = active ? "inline-block" : "none";
}

$("cancelUpscaleBtn").onclick = async () => {
  if (!activeUpscaleTaskId) return;
  try {
    await fetch(`/api/upscale-image/${encodeURIComponent(activeUpscaleTaskId)}/cancel`, { method: "POST" });
    $("statusBar").textContent = "Cancelling upscale...";
  } catch {}
};

async function runApiUpscaleRequest({ file, dataUrl, upMode, targetVal, seedStr, promptText }) {
  const { scale, targetLongEdge, label } = parseTargetChoice(targetVal);
  let resp;
  if (file) {
    const form = new FormData();
    form.append("image", file);
    form.append("mode", upMode);
    form.append("scale", String(scale));
    if (targetLongEdge > 0) form.append("target_long_edge", String(targetLongEdge));
    if (seedStr) form.append("seed", seedStr);
    resp = await fetch("/api/upscale-image", { method: "POST", body: form });
  } else {
    const payload = {
      image: dataUrl,
      mode: upMode,
      scale,
      target_long_edge: targetLongEdge,
    };
    if (seedStr) payload.seed = parseInt(seedStr, 10);
    resp = await fetch("/api/upscale-image", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }
  const startData = await resp.json();
  if (!resp.ok) {
    throw new Error((startData && startData.error && startData.error.message) || `HTTP ${resp.status}`);
  }
  const taskId = startData.task_id;
  activeUpscaleTaskId = taskId;

  while (true) {
    await new Promise((r) => setTimeout(r, 350));
    const pollResp = await fetch(`/api/upscale-image/${encodeURIComponent(taskId)}`);
    const task = await pollResp.json();
    if (!pollResp.ok) {
      throw new Error((task && task.error && task.error.message) || `HTTP ${pollResp.status}`);
    }
    const pct = task.progress || 0;
    setUpscaleProgressUi(true, pct);
    const dimText = task.in_width && task.in_height ? ` (${task.in_width}x${task.in_height})` : "";
    $("statusBar").textContent = `Upscaling with ${task.backend || upMode}${dimText}... ${pct}% (${formatDuration(task.elapsed_sec || 0)})`;

    if (task.status === "completed") {
      if (task.b64_json) {
        const dt = formatDuration(task.elapsed_sec || 0);
        addResult(
          task.b64_json,
          promptText || `Upscale ${label}`,
          `${task.backend || upMode} | ${task.out_width}x${task.out_height} | ${dt}`
        );
      }
      return task;
    }
    if (task.status === "cancelled") {
      throw new Error("Upscale cancelled");
    }
    if (task.status === "failed") {
      throw new Error(task.error || "Upscale failed");
    }
  }
}

async function runUpscaleJob(opts) {
  if (busy) return;
  busy = true;
  $("runBtn").disabled = true;
  setMode(mode);
  $("statusBar").className = "status-bar";
  setUpscaleProgressUi(true, 5);
  try {
    const task = await runApiUpscaleRequest(opts);
    $("statusBar").textContent = `Upscaled to ${task.out_width}x${task.out_height} in ${formatDuration(task.elapsed_sec || 0)}.`;
  } catch (err) {
    $("statusBar").className = err.message === "Upscale cancelled" ? "status-bar" : "status-bar error";
    $("statusBar").textContent = err.message === "Upscale cancelled" ? "Upscale cancelled." : `Error: ${err.message}`;
  } finally {
    activeUpscaleTaskId = null;
    setUpscaleProgressUi(false, 0);
    busy = false;
    $("runBtn").disabled = false;
    setMode(mode);
  }
}

async function runDiffusionUpscale(dataUrl, srcW, srcH, targetVal, promptText) {
  if (busy) return;
  const model = $("modelName").value.trim() || "qwen-image-2.1-turbo";
  const dims = computeTargetDimsClient(srcW, srcH, targetVal, "diffusion");
  const targetSize = `${dims.w}x${dims.h}`;
  const stepsStr = $("steps").value.trim();
  const stepsNum = stepsStr ? parseInt(stepsStr, 10) : (/turbo/i.test(model) ? 8 : 16);
  const guidance = parseFloat($("guidance").value || "1");
  const neg = $("negativePrompt").value.trim();
  const bg = $("background").value;
  const seedStr = $("seed").value.trim();

  busy = true;
  $("runBtn").disabled = true;
  setMode(mode);
  $("statusBar").className = "status-bar";
  const estTotal = estimateTotalSec(false, targetSize, stepsNum, guidance, 1);
  const t0 = performance.now();
  const updateTimer = () => {
    const elapsed = (performance.now() - t0) / 1000;
    const rem = estTotal - elapsed;
    const etaText = rem > 1 ? `ETA ~${formatDuration(rem)}` : "finishing up...";
    $("statusBar").textContent = `Diffusion upscaling to ${targetSize}... Elapsed ${formatDuration(elapsed)} | ${etaText}`;
  };
  updateTimer();
  const timerId = setInterval(updateTimer, 200);

  try {
    const payload = {
      model,
      prompt: promptText || "high resolution detailed image",
      size: targetSize,
      n: 1,
      background: bg,
      guidance_scale: guidance,
      steps: stepsNum,
      image: dataUrl,
      strength: 0.35,
    };
    if (seedStr) payload.seed = parseInt(seedStr, 10);
    if (neg) payload.negative_prompt = neg;
    const loras = selectedLoras();
    if (loras !== null) payload.loras = loras;

    const resp = await fetch("/v1/images/generations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok) {
      const msg = (data && data.error && data.error.message) || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    const totalSec = (performance.now() - t0) / 1000;
    recordTiming(false, targetSize, stepsNum, guidance, 1, totalSec);
    const dt = formatDuration(totalSec);
    const items = data.data || [];
    for (const item of items) {
      if (item.b64_json) addResult(item.b64_json, promptText, `diffusion upscale | ${targetSize} | ${dt}`);
    }
    $("statusBar").textContent = `Upscaled to ${targetSize} in ${dt}.`;
  } catch (err) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Error: ${err.message}`;
  } finally {
    clearInterval(timerId);
    busy = false;
    $("runBtn").disabled = false;
    setMode(mode);
  }
}

$("studioForm").onsubmit = async (e) => {
  e.preventDefault();
  if (busy) return;

  if (mode === "upscale") {
    if (!upscaleFile) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = "Select an image to upscale.";
      return;
    }
    const upMode = $("upscaleMode").value;
    const targetVal = $("upscaleTarget").value;
    if (upMode === "diffusion") {
      const dataUrl = await fileToDataUrl(upscaleFile);
      const w = upscaleSrcDims.w || 1024;
      const h = upscaleSrcDims.h || 1024;
      const promptText = $("prompt").value.trim() || "high resolution detailed image";
      await runDiffusionUpscale(dataUrl, w, h, targetVal, promptText);
    } else {
      await runUpscaleJob({
        file: upscaleFile,
        upMode,
        targetVal,
        seedStr: $("upscaleSeed").value.trim(),
        promptText: upscaleFile.name || "Upscaled image",
      });
    }
    return;
  }

  const prompt = $("prompt").value.trim();
  if (!prompt) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = "Enter a prompt.";
    return;
  }

  const model = $("modelName").value.trim() || "qwen-image-2.1-turbo";
  const size = getSizeValue();
  const stepsStr = $("steps").value.trim();
  const stepsNum = stepsStr ? parseInt(stepsStr, 10) : (/turbo/i.test(model) ? 8 : 40);
  const guidance = parseFloat($("guidance").value || "1");
  const strength = parseFloat($("strength").value || "1");
  const count = parseInt($("count").value || "1", 10);
  const seedStr = $("seed").value.trim();
  const neg = $("negativePrompt").value.trim();
  const bg = $("background").value;

  if (mode === "edit" && editFiles.length === 0) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = "Add at least one reference image to edit.";
    return;
  }

  busy = true;
  $("runBtn").disabled = true;
  setMode(mode);
  $("statusBar").className = "status-bar";
  const label = mode === "edit" ? "Running image edit" : "Generating image";
  const estTotal = estimateTotalSec(mode === "edit", size, stepsNum, guidance, count);
  const t0 = performance.now();
  const updateTimer = () => {
    const elapsed = (performance.now() - t0) / 1000;
    const rem = estTotal - elapsed;
    const etaText = rem > 1 ? `ETA ~${formatDuration(rem)}` : "finishing up...";
    $("statusBar").textContent = `${label}... Elapsed ${formatDuration(elapsed)} | ${etaText}`;
  };
  updateTimer();
  const timerId = setInterval(updateTimer, 200);

  try {
    let resp;
    if (mode === "generate") {
      const payload = {
        model,
        prompt,
        size,
        n: count,
        background: bg,
        guidance_scale: guidance,
      };
      if (stepsStr) payload.steps = parseInt(stepsStr, 10);
      if (seedStr) payload.seed = parseInt(seedStr, 10);
      if (neg) payload.negative_prompt = neg;
      const loras = selectedLoras();
      if (loras !== null) payload.loras = loras;
      const initInput = $("initFile").files[0];
      if (initInput) {
        payload.image = await fileToDataUrl(initInput);
        payload.strength = strength;
      }
      resp = await fetch("/v1/images/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    } else {
      const form = new FormData();
      form.append("model", model);
      form.append("prompt", prompt);
      form.append("size", size);
      form.append("n", String(count));
      form.append("background", bg);
      form.append("guidance_scale", String(guidance));
      form.append("strength", String(strength));
      if (stepsStr) form.append("steps", stepsStr);
      if (seedStr) form.append("seed", seedStr);
      if (neg) form.append("negative_prompt", neg);
      const loras = selectedLoras();
      if (loras !== null) form.append("loras", JSON.stringify(loras));
      for (const f of editFiles) form.append("image[]", f);
      resp = await fetch("/v1/images/edits", { method: "POST", body: form });
    }

    const data = await resp.json();
    if (!resp.ok) {
      const msg = (data && data.error && data.error.message) || `HTTP ${resp.status}`;
      throw new Error(msg);
    }

    const totalSec = (performance.now() - t0) / 1000;
    recordTiming(mode === "edit", size, stepsNum, guidance, count, totalSec);
    const dt = formatDuration(totalSec);
    const items = data.data || [];
    const meta = `${mode} | ${size} | ${dt}` + (seedStr ? ` | seed ${seedStr}` : "");
    for (const item of items) {
      if (item.b64_json) addResult(item.b64_json, prompt, meta);
    }

    const postScale = $("postUpscaleScale").value;
    if (postScale !== "none" && items.length > 0) {
      clearInterval(timerId);
      const postMode = $("postUpscaleMode").value;
      setUpscaleProgressUi(true, 5);
      for (let i = 0; i < items.length; i++) {
        if (!items[i].b64_json) continue;
        await runApiUpscaleRequest({
          dataUrl: `data:image/png;base64,${items[i].b64_json}`,
          upMode: postMode,
          targetVal: `${postScale}x`,
          seedStr,
          promptText: `${prompt} (upscale ${postScale}x)`,
        });
      }
      $("statusBar").textContent = `Done + upscaled ${postScale}x (${items.length} image${items.length === 1 ? "" : "s"}).`;
    } else {
      $("statusBar").textContent = `Done in ${dt} (${items.length} image${items.length === 1 ? "" : "s"}).`;
    }
  } catch (err) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Error: ${err.message}`;
  } finally {
    clearInterval(timerId);
    activeUpscaleTaskId = null;
    setUpscaleProgressUi(false, 0);
    busy = false;
    $("runBtn").disabled = false;
    setMode(mode);
  }
};
</script>
</body>
</html>
"""


_UPSCALE_MODELS = {
    "fast": (
        "super-resolution-10.onnx",
        "https://huggingface.co/onnxmodelzoo/super-resolution-10/resolve/main/super-resolution-10.onnx",
    ),
    "quality": (
        "realesr-general-x4v3.onnx",
        "https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx",
    ),
}
_VALID_UPSCALE_MODES = ("quality", "fast", "seedvr2-3b", "seedvr2-7b", "diffusion")
_MAX_UPSCALE_REQUEST_BYTES = 64 * 1024 * 1024
_SEEDVR2_MAX_PIXELS = 8000000
_MAX_STORED_UPSCALE_TASKS = 20

_UPSCALE_MODEL_LOCK = threading.Lock()
_UPSCALE_SESSION_CACHE: dict[str, tuple[object, str]] = {}
_UPSCALE_RUN_LOCK = threading.Lock()
_UPSCALE_TASKS_LOCK = threading.Lock()
_UPSCALE_TASKS: dict[str, dict] = {}


def _find_gufo_exe(explicit: str = "") -> str:
    if explicit and os.path.isfile(explicit):
        return explicit
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for rel in (
        os.path.join("build", "windows-release", "gufo.exe"),
        os.path.join("build", "release", "gufo.exe"),
        os.path.join("build", "release", "gufo"),
    ):
        cand = os.path.join(repo_root, rel)
        if os.path.isfile(cand):
            return cand
    return shutil.which("gufo.exe") or shutil.which("gufo") or ""


def _resolve_seedvr2_dir(explicit: str = "") -> str:
    if explicit:
        return explicit
    for cand in (
        os.environ.get("GUFO_SEEDVR2_DIR", ""),
        r"C:\AI\gufo-upscaler-seedvr",
    ):
        if cand and os.path.isdir(cand):
            return cand
    return os.environ.get("GUFO_SEEDVR2_DIR", "") or r"C:\AI\gufo-upscaler-seedvr"


def _resolve_upscale_cache_dir(explicit: str = "") -> str:
    if explicit:
        return explicit
    env_dir = os.environ.get("GUFO_UPSCALE_CACHE_DIR", "")
    if env_dir:
        return env_dir
    return os.path.join(os.path.expanduser("~"), ".cache", "gufo", "vision", "upscale")


def _detect_seedvr2(seedvr2_dir: str) -> dict:
    info = {
        "dir": seedvr2_dir or "",
        "exists": False,
        "has_vae": False,
        "has_3b": False,
        "has_7b": False,
    }
    if not seedvr2_dir or not os.path.isdir(seedvr2_dir):
        return info
    info["exists"] = True
    try:
        entries = os.listdir(seedvr2_dir)
    except OSError:
        return info
    for name in entries:
        full = os.path.join(seedvr2_dir, name)
        if not os.path.isfile(full):
            continue
        low = name.lower()
        if low.endswith(".safetensors") and "vae" in low:
            info["has_vae"] = True
        elif (
            low.endswith(".safetensors")
            and "seedvr2" in low
            and "vae" not in low
            and "fp8" not in low
        ):
            if "3b" in low:
                info["has_3b"] = True
            if "7b" in low:
                info["has_7b"] = True
    return info


def _probe_ort_ep() -> tuple[bool, str]:
    try:
        import onnxruntime as ort  # type: ignore
    except ImportError:
        return False, "OpenCL fallback"
    avail = set(ort.get_available_providers())
    for ep in ("DmlExecutionProvider", "ROCMExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"):
        if ep in avail:
            return True, ep.replace("ExecutionProvider", "")
    return True, "CPU"


def _upscale_capabilities(
    gufo_exe: str, seedvr2_dir: str, default_upscaler: str, cache_dir: str
) -> dict:
    resolved_exe = _find_gufo_exe(gufo_exe)
    resolved_sv_dir = _resolve_seedvr2_dir(seedvr2_dir)
    resolved_cache = _resolve_upscale_cache_dir(cache_dir)
    sv = _detect_seedvr2(resolved_sv_dir)
    ort_ok, ort_ep = _probe_ort_ep()

    sv3_ok = bool(resolved_exe) and sv["has_vae"] and sv["has_3b"]
    sv7_ok = bool(resolved_exe) and sv["has_vae"] and sv["has_7b"]

    def _sv_reason(has_dit: bool) -> str:
        if not resolved_exe:
            return "gufo.exe not found"
        if not sv["exists"]:
            return "weights folder not found"
        if not sv["has_vae"]:
            return "ema_vae_fp16.safetensors missing"
        if not has_dit:
            return "model safetensors missing"
        return ""

    default_mode = default_upscaler if default_upscaler in _VALID_UPSCALE_MODES else "quality"
    if default_mode == "seedvr2-3b" and not sv3_ok:
        default_mode = "quality"
    elif default_mode == "seedvr2-7b" and not sv7_ok:
        default_mode = "quality"

    models = [
        {
            "id": "quality",
            "label": "Quality AI (Real-ESRGAN 4x)",
            "available": True,
            "cached": os.path.isfile(os.path.join(resolved_cache, _UPSCALE_MODELS["quality"][0])),
            "backend": f"ONNX ({ort_ep})" if ort_ok else "OpenCL Lanczos fallback",
            "reason": "",
        },
        {
            "id": "fast",
            "label": "Fast AI (ESPCN 3x)",
            "available": True,
            "cached": os.path.isfile(os.path.join(resolved_cache, _UPSCALE_MODELS["fast"][0])),
            "backend": f"ONNX ({ort_ep})" if ort_ok else "OpenCL Lanczos fallback",
            "reason": "",
        },
        {
            "id": "seedvr2-3b",
            "label": "SeedVR2 3B (BF16/FP16, Gufo)",
            "available": sv3_ok,
            "cached": sv3_ok,
            "backend": "Gufo HIP",
            "reason": "" if sv3_ok else _sv_reason(sv["has_3b"]),
        },
        {
            "id": "seedvr2-7b",
            "label": "SeedVR2 7B (BF16/FP16, Gufo)",
            "available": sv7_ok,
            "cached": sv7_ok,
            "backend": "Gufo HIP",
            "reason": "" if sv7_ok else _sv_reason(sv["has_7b"]),
        },
        {
            "id": "diffusion",
            "label": "Diffusion Refine (Qwen-Image)",
            "available": True,
            "cached": True,
            "backend": "Qwen-Image img2img",
            "reason": "",
        },
    ]
    return {
        "default_mode": default_mode,
        "ort_available": ort_ok,
        "ort_ep": ort_ep,
        "seedvr2_dir": resolved_sv_dir,
        "gufo_exe": resolved_exe,
        "cache_dir": resolved_cache,
        "models": models,
    }


def _compute_target_dims(
    in_w: int,
    in_h: int,
    scale: int = 2,
    target_long_edge: int = 0,
    out_w: int = 0,
    out_h: int = 0,
    align: int = 1,
    max_pixels: int = 0,
) -> tuple[int, int]:
    in_w = max(1, int(in_w))
    in_h = max(1, int(in_h))
    align = max(1, int(align))
    scale = max(1, int(scale))

    if out_w > 0 and out_h > 0:
        w, h = int(out_w), int(out_h)
    elif out_w > 0:
        w = int(out_w)
        h = int(round(in_h * (w / float(in_w))))
    elif out_h > 0:
        h = int(out_h)
        w = int(round(in_w * (h / float(in_h))))
    elif target_long_edge > 0:
        ratio = float(target_long_edge) / float(max(in_w, in_h))
        w = int(round(in_w * ratio))
        h = int(round(in_h * ratio))
    else:
        w = in_w * scale
        h = in_h * scale

    if align > 1:
        w = max(align, int(round(w / float(align))) * align)
        h = max(align, int(round(h / float(align))) * align)
    else:
        w = max(1, w)
        h = max(1, h)

    if max_pixels > 0 and w * h > max_pixels:
        s = math.sqrt(float(max_pixels) / float(w * h))
        if align > 1:
            w = max(align, int(math.floor((w * s) / float(align))) * align)
            h = max(align, int(math.floor((h * s) / float(align))) * align)
            while w * h > max_pixels and (w > align or h > align):
                if w >= h and w > align:
                    w -= align
                elif h > align:
                    h -= align
                else:
                    break
        else:
            w = max(1, int(math.floor(w * s)))
            h = max(1, int(math.floor(h * s)))
    return w, h


def _download_cached_file(url: str, dest_path: str, timeout_sec: float = 60.0) -> bool:
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 0:
        return True
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = f"{dest_path}.{uuid.uuid4().hex[:8]}.part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "GufoImageStudio/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        if os.path.getsize(tmp_path) <= 0:
            raise RuntimeError("empty download")
        os.replace(tmp_path, dest_path)
        return True
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        return False


def _get_upscale_session(mode: str, cache_dir: str) -> tuple[object | None, str]:
    mode_key = "quality" if mode == "quality" else "fast"
    cache_key = f"{mode_key}::{os.path.abspath(cache_dir)}"
    with _UPSCALE_MODEL_LOCK:
        cached = _UPSCALE_SESSION_CACHE.get(cache_key)
        if cached is not None:
            return cached

        filename, url = _UPSCALE_MODELS[mode_key]
        dest_path = os.path.join(cache_dir, filename)
        if not _download_cached_file(url, dest_path, timeout_sec=60.0):
            return None, "OpenCL fallback"

        try:
            import onnxruntime as ort  # type: ignore
        except ImportError:
            return None, "OpenCL fallback"

        avail = set(ort.get_available_providers())
        gpu_eps = [
            p for p in ("DmlExecutionProvider", "ROCMExecutionProvider", "CUDAExecutionProvider")
            if p in avail
        ]
        providers = gpu_eps or ["CPUExecutionProvider"]
        try:
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if "DmlExecutionProvider" in providers:
                opts.enable_mem_pattern = False
            sess = ort.InferenceSession(dest_path, sess_options=opts, providers=providers)
            active_ep = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
            ep_short = active_ep.replace("ExecutionProvider", "")
            label = f"{'Real-ESRGAN' if mode_key == 'quality' else 'ESPCN'} ({ep_short})"
            _UPSCALE_SESSION_CACHE[cache_key] = (sess, label)
            return sess, label
        except Exception:
            return None, "OpenCL fallback"


def _run_onnx_tiled(
    sess,
    inp_name: str,
    chw_float,
    fixed_hw: tuple[int, int] | None,
    model_scale: int,
    tile_size: int = 384,
    overlap: int = 16,
    progress_cb=None,
    is_cancelled=None,
):
    import numpy as np  # type: ignore

    c, h, w = chw_float.shape
    if fixed_hw is not None:
        th, tw = fixed_hw
        step_y = max(32, th - overlap)
        step_x = max(32, tw - overlap)
    elif h <= tile_size and w <= tile_size:
        out = sess.run(None, {inp_name: chw_float[None, ...].astype(np.float32)})[0][0]
        if progress_cb:
            progress_cb(90)
        return out
    else:
        th = tw = tile_size
        step_y = max(32, th - overlap)
        step_x = max(32, tw - overlap)

    out_h, out_w = h * model_scale, w * model_scale
    acc = np.zeros((c, out_h, out_w), dtype=np.float32)
    weight = np.zeros((1, out_h, out_w), dtype=np.float32)

    ys = list(range(0, max(1, h - th + 1), step_y))
    if ys[-1] + th < h:
        ys.append(max(0, h - th))
    xs = list(range(0, max(1, w - tw + 1), step_x))
    if xs[-1] + tw < w:
        xs.append(max(0, w - tw))

    tiles_meta: list[tuple[int, int, int, int]] = []
    batch_list: list = []
    for y in ys:
        for x in xs:
            y2 = min(h, y + th)
            x2 = min(w, x + tw)
            patch = chw_float[:, y:y2, x:x2]
            ph, pw = patch.shape[1], patch.shape[2]
            if ph < th or pw < tw:
                padded = np.zeros((c, th, tw), dtype=np.float32)
                padded[:, :ph, :pw] = patch
                batch_list.append(padded)
            else:
                batch_list.append(patch)
            tiles_meta.append((y, x, ph, pw))

    total_tiles = len(batch_list)
    chunk_size = 4 if fixed_hw is not None else 1
    done_tiles = 0
    for start in range(0, total_tiles, chunk_size):
        if is_cancelled and is_cancelled():
            raise RuntimeError("Upscale cancelled")
        end = min(total_tiles, start + chunk_size)
        batch = np.stack(batch_list[start:end], axis=0).astype(np.float32, copy=False)
        preds = sess.run(None, {inp_name: batch})[0]
        for offset, (y, x, ph, pw) in enumerate(tiles_meta[start:end]):
            pred = preds[offset][:, :ph * model_scale, :pw * model_scale]
            oy1, ox1 = y * model_scale, x * model_scale
            oy2, ox2 = oy1 + ph * model_scale, ox1 + pw * model_scale
            acc[:, oy1:oy2, ox1:ox2] += pred
            weight[:, oy1:oy2, ox1:ox2] += 1.0
        done_tiles = end
        if progress_cb:
            progress_cb(15 + int((75 * done_tiles) / max(1, total_tiles)))

    return acc / np.maximum(weight, 1e-6)


def _decode_image_to_cv_or_pil(img_bytes: bytes):
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is not None:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif img.ndim == 3 and img.shape[2] not in (3, 4):
                img = img[:, :, :3]
            return "cv2", img
    except Exception:
        pass

    from PIL import Image  # type: ignore

    pil_img = Image.open(io.BytesIO(img_bytes))
    pil_img.load()
    return "pil", pil_img


def _image_dims_from_bytes(img_bytes: bytes) -> tuple[int, int]:
    kind, obj = _decode_image_to_cv_or_pil(img_bytes)
    if kind == "cv2":
        h, w = obj.shape[:2]
        return int(w), int(h)
    return int(obj.width), int(obj.height)


def _upscale_frame_opencl_fallback(bgr, out_w: int, out_h: int):
    import cv2  # type: ignore

    if cv2.ocl.haveOpenCL():
        try:
            u = cv2.UMat(bgr)
            up = cv2.resize(u, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
            blur = cv2.GaussianBlur(up, (0, 0), 1.2)
            sharp = cv2.addWeighted(up, 1.35, blur, -0.35, 0)
            return sharp.get()
        except Exception:
            pass
    up = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
    blur = cv2.GaussianBlur(up, (0, 0), 1.2)
    return cv2.addWeighted(up, 1.35, blur, -0.35, 0)


def _upscale_image_onnx(
    img_bytes: bytes,
    mode: str,
    scale: int,
    target_long_edge: int,
    req_out_w: int,
    req_out_h: int,
    cache_dir: str,
    progress_cb=None,
    backend_cb=None,
    is_cancelled=None,
) -> tuple[bytes, int, int, int, int, str]:
    kind, obj = _decode_image_to_cv_or_pil(img_bytes)
    if kind == "pil":
        from PIL import Image, ImageFilter  # type: ignore

        in_w, in_h = obj.width, obj.height
        out_w, out_h = _compute_target_dims(
            in_w, in_h, scale=scale, target_long_edge=target_long_edge,
            out_w=req_out_w, out_h=req_out_h, align=1,
        )
        if backend_cb:
            backend_cb("PIL Lanczos fallback")
        if progress_cb:
            progress_cb(30)
        up = obj.resize((out_w, out_h), Image.Resampling.LANCZOS)
        if up.mode in ("RGB", "RGBA"):
            up = up.filter(ImageFilter.UnsharpMask(radius=1.2, percent=125, threshold=2))
        buf = io.BytesIO()
        up.save(buf, format="PNG")
        if progress_cb:
            progress_cb(100)
        return buf.getvalue(), in_w, in_h, out_w, out_h, "PIL Lanczos fallback"

    import cv2  # type: ignore
    import numpy as np  # type: ignore

    in_h, in_w = obj.shape[:2]
    out_w, out_h = _compute_target_dims(
        in_w, in_h, scale=scale, target_long_edge=target_long_edge,
        out_w=req_out_w, out_h=req_out_h, align=1,
    )
    has_alpha = obj.ndim == 3 and obj.shape[2] == 4
    bgr = obj[:, :, :3] if has_alpha else obj
    alpha = obj[:, :, 3] if has_alpha else None

    sess, backend_label = _get_upscale_session(mode, cache_dir)
    if backend_cb:
        backend_cb(backend_label)
    if progress_cb:
        progress_cb(15)

    if sess is None:
        out_bgr = _upscale_frame_opencl_fallback(bgr, out_w, out_h)
    else:
        inp_meta = sess.get_inputs()[0]
        inp_name = inp_meta.name
        shape = inp_meta.shape
        fixed_hw = None
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            fixed_hw = (shape[2], shape[3])

        if mode == "quality":
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            chw = np.transpose(rgb, (2, 0, 1))
            out_chw = _run_onnx_tiled(
                sess, inp_name, chw, fixed_hw, model_scale=4,
                tile_size=384, overlap=16, progress_cb=progress_cb, is_cancelled=is_cancelled,
            )
            out_rgb = np.clip(np.transpose(out_chw, (1, 2, 0)), 0.0, 1.0)
            out_bgr = cv2.cvtColor((out_rgb * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
            if out_bgr.shape[1] != out_w or out_bgr.shape[0] != out_h:
                interp = cv2.INTER_AREA if (out_w < out_bgr.shape[1] or out_h < out_bgr.shape[0]) else cv2.INTER_LANCZOS4
                out_bgr = cv2.resize(out_bgr, (out_w, out_h), interpolation=interp)
        else:
            ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            y_chan = ycrcb[:, :, 0:1].astype(np.float32) / 255.0
            chw_y = np.transpose(y_chan, (2, 0, 1))
            out_y = _run_onnx_tiled(
                sess, inp_name, chw_y, fixed_hw, model_scale=3,
                tile_size=512, overlap=16, progress_cb=progress_cb, is_cancelled=is_cancelled,
            )
            y_up = np.clip(out_y[0] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            if y_up.shape[1] != out_w or y_up.shape[0] != out_h:
                interp = cv2.INTER_AREA if (out_w < y_up.shape[1] or out_h < y_up.shape[0]) else cv2.INTER_CUBIC
                y_up = cv2.resize(y_up, (out_w, out_h), interpolation=interp)
            cr_up = cv2.resize(ycrcb[:, :, 1], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            cb_up = cv2.resize(ycrcb[:, :, 2], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
            merged = cv2.merge([y_up, cr_up, cb_up])
            out_bgr = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    if alpha is not None:
        alpha_up = cv2.resize(alpha, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
        out_img = cv2.merge([out_bgr[:, :, 0], out_bgr[:, :, 1], out_bgr[:, :, 2], alpha_up])
    else:
        out_img = out_bgr

    ok, encoded = cv2.imencode(".png", out_img)
    if not ok:
        raise RuntimeError("Failed to encode upscaled PNG")
    if progress_cb:
        progress_cb(100)
    return encoded.tobytes(), in_w, in_h, out_w, out_h, backend_label


def _run_seedvr2_subprocess(
    cmd: list[str], progress_cb=None, is_cancelled=None
) -> tuple[int, list[str]]:
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    out_lines: list[str] = []
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                line_s = line.strip()
                if line_s:
                    out_lines.append(line_s)
                    m_pct = re.search(r"(\d{1,3})%", line_s)
                    m_frac = re.search(r"(\d+)\s*/\s*(\d+)", line_s)
                    if progress_cb:
                        if m_pct:
                            progress_cb(max(10, min(95, int(m_pct.group(1)))))
                        elif m_frac:
                            num = int(m_frac.group(1))
                            den = int(m_frac.group(2))
                            if den > 0:
                                progress_cb(max(10, min(95, int((num * 100) / den))))
                if is_cancelled and is_cancelled():
                    proc.kill()
                    proc.wait()
                    raise RuntimeError("Upscale cancelled")
        rc = proc.wait()
        return rc, out_lines
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _upscale_image_seedvr2(
    img_bytes: bytes,
    mode: str,
    scale: int,
    target_long_edge: int,
    req_out_w: int,
    req_out_h: int,
    gufo_exe: str,
    seedvr2_dir: str,
    seed: int | None = None,
    progress_cb=None,
    backend_cb=None,
    is_cancelled=None,
) -> tuple[bytes, int, int, int, int, str]:
    resolved_exe = _find_gufo_exe(gufo_exe)
    resolved_sv_dir = _resolve_seedvr2_dir(seedvr2_dir)
    if not resolved_exe:
        raise RuntimeError("gufo.exe not found for SeedVR2 upscaling.")
    sv = _detect_seedvr2(resolved_sv_dir)
    if not sv["exists"]:
        raise RuntimeError(f"SeedVR2 weights directory not found: {resolved_sv_dir}")
    if not sv["has_vae"]:
        raise RuntimeError(f"SeedVR2 VAE weights not found under: {resolved_sv_dir}")
    if mode == "seedvr2-3b" and not sv["has_3b"]:
        raise RuntimeError(f"SeedVR2 3B safetensors weights not found under: {resolved_sv_dir}")
    if mode == "seedvr2-7b" and not sv["has_7b"]:
        raise RuntimeError(f"SeedVR2 7B safetensors weights not found under: {resolved_sv_dir}")

    backend_label = "SeedVR2 3B (Gufo)" if mode == "seedvr2-3b" else "SeedVR2 7B (Gufo)"
    if backend_cb:
        backend_cb(backend_label)

    kind, obj = _decode_image_to_cv_or_pil(img_bytes)
    alpha_bytes_png: bytes | None = None
    if kind == "cv2":
        import cv2  # type: ignore

        in_h, in_w = obj.shape[:2]
        has_alpha = obj.ndim == 3 and obj.shape[2] == 4
        bgr = obj[:, :, :3] if has_alpha else obj
        if has_alpha:
            ok_a, enc_a = cv2.imencode(".png", obj[:, :, 3])
            if ok_a:
                alpha_bytes_png = enc_a.tobytes()
        ok_src, enc_src = cv2.imencode(".png", bgr)
        if not ok_src:
            raise RuntimeError("Failed to prepare source PNG for SeedVR2")
        src_png_bytes = enc_src.tobytes()
    else:
        in_w, in_h = obj.width, obj.height
        if obj.mode in ("RGBA", "LA") or (obj.mode == "P" and "transparency" in obj.info):
            rgba = obj.convert("RGBA")
            alpha_buf = io.BytesIO()
            rgba.getchannel("A").save(alpha_buf, format="PNG")
            alpha_bytes_png = alpha_buf.getvalue()
            rgb_img = rgba.convert("RGB")
        else:
            rgb_img = obj.convert("RGB")
        src_buf = io.BytesIO()
        rgb_img.save(src_buf, format="PNG")
        src_png_bytes = src_buf.getvalue()

    out_w, out_h = _compute_target_dims(
        in_w, in_h, scale=scale, target_long_edge=target_long_edge,
        out_w=req_out_w, out_h=req_out_h, align=16, max_pixels=_SEEDVR2_MAX_PIXELS,
    )

    tmp_dir = tempfile.mkdtemp(prefix="gufo_img_upscale_")
    try:
        src_path = os.path.join(tmp_dir, "input.png")
        out_png = os.path.join(tmp_dir, "output.png")
        with open(src_path, "wb") as f:
            f.write(src_png_bytes)

        base_cmd = [
            resolved_exe, "video",
            "--profile",
            "--model", resolved_sv_dir,
            "--preset", f"{max(2, min(4, scale))}x",
            "--output-width", str(out_w),
            "--output-height", str(out_h),
            "--reference-video", src_path,
        ]
        if seed is not None:
            base_cmd.extend(["--seed", str(seed)])

        if progress_cb:
            progress_cb(10)
        cmd = base_cmd + ["--output", out_png, mode]
        rc, out_lines = _run_seedvr2_subprocess(cmd, progress_cb=progress_cb, is_cancelled=is_cancelled)

        if (rc != 0 or not os.path.isfile(out_png)) and (not is_cancelled or not is_cancelled()):
            joined = " | ".join(out_lines)
            if "ffmpeg encode failed" in joined.lower() or "mp4" in joined.lower():
                # Fallback for older gufo.exe builds without native image output.
                print(
                    "Warning: gufo.exe rejected PNG output; falling back to temp MP4 frame extraction.",
                    file=sys.stderr,
                    flush=True,
                )
                out_mp4 = os.path.join(tmp_dir, "output.mp4")
                mp4_cmd = base_cmd + ["--output", out_mp4, mode]
                rc2, out_lines2 = _run_seedvr2_subprocess(
                    mp4_cmd, progress_cb=progress_cb, is_cancelled=is_cancelled
                )
                if rc2 != 0 or not os.path.isfile(out_mp4):
                    err_txt = " | ".join(out_lines2[-4:]) if out_lines2 else f"exit {rc2}"
                    raise RuntimeError(f"SeedVR2 failed: {err_txt}")
                ffmpeg_exe = shutil.which("ffmpeg")
                if not ffmpeg_exe:
                    raise RuntimeError("ffmpeg not found for SeedVR2 MP4 frame extraction.")
                ff = subprocess.run(
                    [ffmpeg_exe, "-y", "-v", "error", "-i", out_mp4, "-frames:v", "1", out_png],
                    capture_output=True, text=True,
                )
                if ff.returncode != 0 or not os.path.isfile(out_png):
                    raise RuntimeError(f"ffmpeg frame extraction failed: {ff.stderr.strip()}")
            else:
                err_txt = " | ".join(out_lines[-4:]) if out_lines else f"exit {rc}"
                raise RuntimeError(f"SeedVR2 failed: {err_txt}")

        with open(out_png, "rb") as f:
            out_bytes = f.read()

        actual_w, actual_h = _image_dims_from_bytes(out_bytes)
        if alpha_bytes_png is not None:
            try:
                import cv2  # type: ignore
                import numpy as np  # type: ignore

                out_cv = cv2.imdecode(np.frombuffer(out_bytes, np.uint8), cv2.IMREAD_COLOR)
                alpha_cv = cv2.imdecode(np.frombuffer(alpha_bytes_png, np.uint8), cv2.IMREAD_GRAYSCALE)
                if out_cv is not None and alpha_cv is not None:
                    alpha_up = cv2.resize(alpha_cv, (actual_w, actual_h), interpolation=cv2.INTER_LANCZOS4)
                    merged = cv2.merge([out_cv[:, :, 0], out_cv[:, :, 1], out_cv[:, :, 2], alpha_up])
                    ok_m, enc_m = cv2.imencode(".png", merged)
                    if ok_m:
                        out_bytes = enc_m.tobytes()
            except Exception:
                pass

        if progress_cb:
            progress_cb(100)
        return out_bytes, in_w, in_h, actual_w, actual_h, backend_label
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _decode_base64_image(raw: str) -> bytes:
    text = (raw or "").strip()
    if not text:
        raise ValueError("Missing image data")
    if text.startswith("data:"):
        comma = text.find(",")
        if comma < 0:
            raise ValueError("Invalid image data URL")
        text = text[comma + 1:]
    try:
        return base64.b64decode(text, validate=False)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image data: {exc}") from exc


def _parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, bytes]]:
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_block + body)
    if not msg.is_multipart():
        raise ValueError("Invalid multipart/form-data payload")
    fields: dict[str, str] = {}
    files: dict[str, bytes] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename is not None or name in ("image", "image[]"):
            files[name] = payload
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields, files


def _prune_upscale_tasks_locked() -> None:
    if len(_UPSCALE_TASKS) <= _MAX_STORED_UPSCALE_TASKS:
        return
    removable = [
        (tid, t.get("created_at", 0.0))
        for tid, t in _UPSCALE_TASKS.items()
        if t.get("status") in ("completed", "failed", "cancelled")
    ]
    removable.sort(key=lambda pair: pair[1])
    while len(_UPSCALE_TASKS) > _MAX_STORED_UPSCALE_TASKS and removable:
        tid, _ = removable.pop(0)
        _UPSCALE_TASKS.pop(tid, None)


def _run_upscale_task(
    task_id: str,
    img_bytes: bytes,
    mode: str,
    scale: int,
    target_long_edge: int,
    out_w: int,
    out_h: int,
    seed: int | None,
    gufo_exe: str,
    seedvr2_dir: str,
    cache_dir: str,
) -> None:
    t0 = time.monotonic()

    def _is_cancelled() -> bool:
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            return bool(t and t.get("cancelled"))

    def _set_progress(pct: int) -> None:
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t and not t.get("cancelled"):
                t["progress"] = max(0, min(100, int(pct)))
                t["elapsed_sec"] = round(time.monotonic() - t0, 2)

    def _set_backend(label: str) -> None:
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t:
                t["backend"] = label

    try:
        with _UPSCALE_RUN_LOCK:
            if _is_cancelled():
                with _UPSCALE_TASKS_LOCK:
                    t = _UPSCALE_TASKS.get(task_id)
                    if t:
                        t["status"] = "cancelled"
                return
            with _UPSCALE_TASKS_LOCK:
                t = _UPSCALE_TASKS.get(task_id)
                if t:
                    t["status"] = "in_progress"
                    t["progress"] = 5

            if mode in ("seedvr2-3b", "seedvr2-7b"):
                out_bytes, in_w, in_h, actual_w, actual_h, backend_label = _upscale_image_seedvr2(
                    img_bytes,
                    mode=mode,
                    scale=scale,
                    target_long_edge=target_long_edge,
                    req_out_w=out_w,
                    req_out_h=out_h,
                    gufo_exe=gufo_exe,
                    seedvr2_dir=seedvr2_dir,
                    seed=seed,
                    progress_cb=_set_progress,
                    backend_cb=_set_backend,
                    is_cancelled=_is_cancelled,
                )
            else:
                out_bytes, in_w, in_h, actual_w, actual_h, backend_label = _upscale_image_onnx(
                    img_bytes,
                    mode=mode,
                    scale=scale,
                    target_long_edge=target_long_edge,
                    req_out_w=out_w,
                    req_out_h=out_h,
                    cache_dir=_resolve_upscale_cache_dir(cache_dir),
                    progress_cb=_set_progress,
                    backend_cb=_set_backend,
                    is_cancelled=_is_cancelled,
                )

        elapsed = round(time.monotonic() - t0, 2)
        b64_out = base64.b64encode(out_bytes).decode("ascii")
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t and not t.get("cancelled"):
                t["status"] = "completed"
                t["progress"] = 100
                t["backend"] = backend_label
                t["in_width"] = in_w
                t["in_height"] = in_h
                t["out_width"] = actual_w
                t["out_height"] = actual_h
                t["elapsed_sec"] = elapsed
                t["output_bytes"] = out_bytes
                t["b64_json"] = b64_out
                t["output_url"] = f"/api/upscale-image/{task_id}/content"
            elif t and t.get("cancelled"):
                t["status"] = "cancelled"
    except Exception as exc:
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t:
                if t.get("cancelled") or "cancelled" in str(exc).lower():
                    t["status"] = "cancelled"
                else:
                    t["status"] = "failed"
                    t["error"] = str(exc)
                t["elapsed_sec"] = round(time.monotonic() - t0, 2)


def make_handler(
    backend_url: str,
    default_model: str,
    gufo_exe: str = "",
    seedvr2_dir: str = "",
    upscale_cache_dir: str = "",
    default_upscaler: str = "quality",
):
    parsed = urllib.parse.urlsplit(backend_url)
    backend_host = parsed.hostname or "127.0.0.1"
    backend_port = parsed.port or (443 if parsed.scheme == "https" else 80)

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            # Keep console output focused on gufo server logs.
            pass

        def _send_html(self) -> None:
            body = HTML_PAGE.replace("DEFAULT_MODEL_PLACEHOLDER", default_model).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _proxy(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else None

            forward_headers = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "connection", "keep-alive", "proxy-authenticate",
                          "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade"):
                    continue
                forward_headers[k] = v
            forward_headers["Connection"] = "close"

            conn = http.client.HTTPConnection(backend_host, backend_port, timeout=3600)
            try:
                conn.request(self.command, self.path, body=body, headers=forward_headers)
                resp = conn.getresponse()
                resp_body = resp.read()
                self.send_response(resp.status, resp.reason)
                for k, v in resp.getheaders():
                    if k.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                if resp_body:
                    self.wfile.write(resp_body)
            except OSError as exc:
                err = json.dumps({"error": {"message": f"Backend unreachable: {exc}"}}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
            finally:
                conn.close()

        def _send_json(self, status: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _handle_upscalers_get(self) -> None:
            caps = _upscale_capabilities(
                gufo_exe=gufo_exe,
                seedvr2_dir=seedvr2_dir,
                default_upscaler=default_upscaler,
                cache_dir=upscale_cache_dir,
            )
            self._send_json(200, caps)

        def _handle_upscale_post(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                self._send_json(400, {"error": {"message": "Empty request body"}})
                return
            if length > _MAX_UPSCALE_REQUEST_BYTES:
                self._send_json(413, {"error": {"message": "Upscale request exceeds 64 MB limit"}})
                return
            body = self.rfile.read(length)
            content_type = self.headers.get("Content-Type", "")
            try:
                if content_type.lower().startswith("multipart/form-data"):
                    fields, files = _parse_multipart_form(content_type, body)
                    img_bytes = files.get("image") or files.get("image[]") or b""
                    if not img_bytes and fields.get("image"):
                        img_bytes = _decode_base64_image(fields["image"])
                else:
                    fields = json.loads(body.decode("utf-8"))
                    if not isinstance(fields, dict):
                        raise ValueError("JSON body must be an object")
                    img_bytes = _decode_base64_image(str(fields.get("image") or ""))

                if not img_bytes:
                    raise ValueError("Missing image input")

                mode = str(fields.get("mode") or default_upscaler or "quality").strip().lower()
                if mode not in ("quality", "fast", "seedvr2-3b", "seedvr2-7b"):
                    raise ValueError(f"Unsupported upscale mode '{mode}' for /api/upscale-image")

                scale = int(fields.get("scale") or 2)
                scale = max(1, min(4, scale))
                target_long_edge = int(fields.get("target_long_edge") or 0)
                out_w = int(fields.get("output_width") or 0)
                out_h = int(fields.get("output_height") or 0)
                seed_raw = fields.get("seed")
                seed = int(seed_raw) if (seed_raw is not None and str(seed_raw).strip() != "") else None

                in_w, in_h = _image_dims_from_bytes(img_bytes)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid image upload: {exc}"}})
                return

            task_id = f"upimg_{uuid.uuid4().hex[:12]}"
            with _UPSCALE_TASKS_LOCK:
                _prune_upscale_tasks_locked()
                _UPSCALE_TASKS[task_id] = {
                    "id": task_id,
                    "status": "queued",
                    "progress": 0,
                    "mode": mode,
                    "backend": mode,
                    "in_width": in_w,
                    "in_height": in_h,
                    "out_width": 0,
                    "out_height": 0,
                    "elapsed_sec": 0.0,
                    "output_bytes": None,
                    "b64_json": "",
                    "output_url": "",
                    "error": "",
                    "cancelled": False,
                    "created_at": time.time(),
                }

            worker = threading.Thread(
                target=_run_upscale_task,
                args=(
                    task_id,
                    img_bytes,
                    mode,
                    scale,
                    target_long_edge,
                    out_w,
                    out_h,
                    seed,
                    gufo_exe,
                    seedvr2_dir,
                    upscale_cache_dir,
                ),
                daemon=True,
            )
            worker.start()
            self._send_json(202, {"task_id": task_id, "status": "queued"})

        def _handle_upscale_get(self, task_id: str) -> None:
            with _UPSCALE_TASKS_LOCK:
                task = _UPSCALE_TASKS.get(task_id)
                if not task:
                    self._send_json(404, {"error": {"message": "Upscale task not found"}})
                    return
                snapshot = {
                    "task_id": task["id"],
                    "status": task["status"],
                    "progress": task["progress"],
                    "mode": task["mode"],
                    "backend": task["backend"],
                    "in_width": task["in_width"],
                    "in_height": task["in_height"],
                    "out_width": task["out_width"],
                    "out_height": task["out_height"],
                    "elapsed_sec": task["elapsed_sec"],
                    "output_url": task["output_url"],
                    "error": task["error"],
                }
                if task["status"] == "completed":
                    snapshot["b64_json"] = task["b64_json"]
            self._send_json(200, snapshot)

        def _handle_upscale_content_get(self, task_id: str) -> None:
            with _UPSCALE_TASKS_LOCK:
                task = _UPSCALE_TASKS.get(task_id)
                out_bytes = task.get("output_bytes") if task else None
            if not task or not out_bytes:
                self._send_json(404, {"error": {"message": "Upscaled image not ready"}})
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(out_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(out_bytes)

        def _handle_upscale_cancel_post(self, task_id: str) -> None:
            with _UPSCALE_TASKS_LOCK:
                task = _UPSCALE_TASKS.get(task_id)
                if not task:
                    self._send_json(404, {"error": {"message": "Upscale task not found"}})
                    return
                task["cancelled"] = True
                if task["status"] == "queued":
                    task["status"] = "cancelled"
            self._send_json(200, {"ok": True})

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/" or path == "/index.html":
                self._send_html()
            elif path == "/api/upscalers":
                self._handle_upscalers_get()
            elif path.startswith("/api/upscale-image/"):
                rest = path[len("/api/upscale-image/"):]
                if rest.endswith("/content"):
                    task_id = rest[:-len("/content")].strip("/")
                    self._handle_upscale_content_get(task_id)
                else:
                    self._handle_upscale_get(rest.strip("/"))
            elif path == "/sw.js":
                # Unregister any stale service worker from an earlier app on this port.
                js = b"self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('activate',e=>e.waitUntil(self.registration.unregister()));"
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(js)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(js)
            else:
                self._proxy()

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/upscale-image":
                self._handle_upscale_post()
            elif path.startswith("/api/upscale-image/") and path.endswith("/cancel"):
                task_id = path[len("/api/upscale-image/"):-len("/cancel")].strip("/")
                self._handle_upscale_cancel_post(task_id)
            else:
                self._proxy()

    return ProxyHandler


def _watch_parent(pid: int) -> None:
    if pid <= 0 or os.name != "nt":
        return
    SYNCHRONIZE = 0x00100000
    INFINITE = 0xFFFFFFFF
    handle = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not handle:
        os._exit(0)
    ctypes.windll.kernel32.WaitForSingleObject(handle, INFINITE)
    ctypes.windll.kernel32.CloseHandle(handle)
    os._exit(0)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> int:
    parser = argparse.ArgumentParser(description="Gufo Image Studio WebUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--backend", default="http://127.0.0.1:8081")
    parser.add_argument("--model", default="qwen-image-2.1-turbo")
    parser.add_argument("--gufo-exe", default="")
    parser.add_argument("--seedvr2-dir", default="")
    parser.add_argument("--upscale-cache-dir", default="")
    parser.add_argument("--default-upscaler", default="quality")
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args()

    if args.parent_pid > 0:
        threading.Thread(target=_watch_parent, args=(args.parent_pid,), daemon=True).start()

    server = ReusableThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            args.backend,
            args.model,
            gufo_exe=args.gufo_exe,
            seedvr2_dir=args.seedvr2_dir,
            upscale_cache_dir=args.upscale_cache_dir,
            default_upscaler=args.default_upscaler,
        ),
    )
    print(f"Gufo Image WebUI listening on http://{args.host}:{args.port} -> {args.backend}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
