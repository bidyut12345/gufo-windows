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
import mimetypes
import os
import re
import shutil
import sqlite3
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
.btn.danger {
  flex: 0 0 auto;
  background: rgba(239, 68, 68, 0.14);
  color: var(--err);
  border: 1px solid rgba(239, 68, 68, 0.45);
}
.btn.small {
  padding: 6px 11px;
  font-size: 12px;
  border-radius: 7px;
  flex: 0 0 auto;
}
.right-col {
  display: flex;
  flex-direction: column;
  gap: 20px;
  min-width: 0;
}
.queue-header, .gallery-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 12px;
}
.queue-header h2, .gallery-header h2 {
  margin: 0;
  font-size: 16px;
}
.queue-controls {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
}
.queue-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.queue-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 9px;
  background: var(--panel-2);
  border: 1px solid var(--border);
}
.queue-item.running { border-color: var(--accent); }
.queue-item.failed { border-color: var(--err); }
.queue-main {
  flex: 1;
  min-width: 0;
}
.queue-head {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 3px;
}
.queue-badge {
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  padding: 1px 7px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--panel);
  color: var(--muted);
}
.queue-badge.running { color: var(--accent); border-color: var(--accent); }
.queue-badge.failed { color: var(--err); border-color: var(--err); }
.queue-badge.paused { color: var(--warn); border-color: var(--warn); }
.queue-prompt {
  font-size: 13px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.queue-sub {
  font-size: 11px;
  color: var(--muted);
}
.queue-err {
  font-size: 11px;
  color: var(--err);
  margin-top: 2px;
  word-break: break-word;
}
.queue-item-actions {
  display: flex;
  align-items: center;
  gap: 5px;
  flex-shrink: 0;
}
.mini-btn {
  border: 1px solid var(--border);
  background: var(--panel);
  color: var(--fg);
  border-radius: 6px;
  padding: 4px 8px;
  font: inherit;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.mini-btn:hover:not(:disabled) { border-color: var(--accent); color: var(--accent); }
.mini-btn.danger:hover:not(:disabled) { border-color: var(--err); color: var(--err); }
.mini-btn:disabled { opacity: .45; cursor: not-allowed; }
.history-tools {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.history-filter {
  width: 210px;
  max-width: 100%;
  padding: 6px 10px;
  font-size: 12px;
}
.status-bar {
  margin-top: 10px;
  font-size: 13px;
  color: var(--muted);
  min-height: 20px;
}
.status-bar.error { color: var(--err); }
.empty {
  text-align: center;
  padding: 48px 20px;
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
.result-params {
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
}
.param-chip {
  font-size: 10px;
  font-weight: 600;
  padding: 2px 6px;
  border-radius: 999px;
  background: var(--panel);
  border: 1px solid var(--border);
  color: var(--muted);
  max-width: 100%;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.param-chip.lora {
  color: var(--accent);
  border-color: rgba(59, 130, 246, 0.35);
}
.result-neg {
  font-size: 11px;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.result-refs {
  display: flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 5px;
}
.result-ref-thumb {
  position: relative;
  width: 34px;
  height: 34px;
  border-radius: 6px;
  overflow: hidden;
  border: 1px solid var(--border);
  background: var(--bg);
  cursor: zoom-in;
  flex: 0 0 auto;
}
.result-ref-thumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}
.result-ref-thumb span {
  position: absolute;
  left: 2px;
  top: 2px;
  font-size: 9px;
  font-weight: 700;
  line-height: 1;
  padding: 1px 4px;
  border-radius: 999px;
  background: rgba(0,0,0,.75);
  color: #fff;
}
.result-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}
.result-actions button, .result-actions a {
  flex: 1 1 auto;
  text-align: center;
  text-decoration: none;
  font-size: 11px;
  font-weight: 600;
  padding: 6px 8px;
  border-radius: 7px;
  background: var(--panel);
  color: var(--fg);
  border: 1px solid var(--border);
  cursor: pointer;
}
.result-actions .del-btn {
  flex: 0 0 auto;
  color: var(--muted);
}
.result-actions .del-btn:hover {
  color: var(--err);
  border-color: var(--err);
}
.lightbox-caption {
  margin-top: 10px;
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
  font-size: 12px;
}
.lightbox-meta {
  color: var(--muted);
  font-size: 11px;
  margin-top: 3px;
}
.lightbox-details {
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(170px, 1fr));
  gap: 6px 12px;
  font-size: 12px;
}
.lightbox-kv {
  min-width: 0;
}
.lightbox-kv-label {
  font-size: 10px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .03em;
  color: var(--muted);
}
.lightbox-kv-val {
  color: var(--fg);
  word-break: break-word;
}
.lightbox-refs {
  margin-top: 10px;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.lightbox-ref-item {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 4px 8px 4px 4px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--panel-2);
  font-size: 11px;
  max-width: 220px;
}
.lightbox-ref-item img {
  width: 36px;
  height: 36px;
  object-fit: cover;
  border-radius: 5px;
  cursor: zoom-in;
}
.lightbox-ref-item span {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
dialog {
  border: 1px solid var(--border);
  border-radius: 12px;
  background: var(--panel);
  color: var(--fg);
  padding: 12px;
  max-width: 92vw;
  max-height: 92vh;
  overflow-y: auto;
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
        <div class="upscale-preview" id="initPreviewWrap" style="display:none;">
          <img id="initPreviewImg" alt="Start image preview">
          <div style="flex:1; min-width:0;">
            <div id="initSourceName" style="font-size:12px; font-weight:600; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;"></div>
            <div id="initSourceMeta" class="hint"></div>
          </div>
          <button class="btn secondary" id="clearInitBtn" type="button" style="padding:5px 10px; font-size:12px;">Clear</button>
        </div>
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
          <div class="hint" id="loraSavedNote" style="display:none; margin-top:6px;"></div>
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
      </div>
      <div class="status-bar" id="statusBar"></div>
    </form>
  </section>

  <div class="right-col">
    <section class="card" id="queueCard">
      <div class="queue-header">
        <h2>Active Queue (<span id="queueCount">0</span>)</h2>
        <div class="queue-controls">
          <button class="btn secondary small" id="toggleQueueBtn" type="button">Pause Queue</button>
          <button class="btn danger small" id="cancelActiveBtn" type="button" style="display:none;">Cancel Active</button>
          <button class="btn secondary small" id="clearQueueBtn" type="button">Clear Queue</button>
        </div>
      </div>
      <div class="progress-wrap" id="queueProgressWrap" style="display:none; margin-top:0; margin-bottom:10px;">
        <div class="progress-fill" id="queueProgressBar"></div>
      </div>
      <div class="status-bar" id="queueStatusBar" style="margin-top:0; margin-bottom:10px;"></div>
      <div class="empty" id="queueEmptyState" style="padding:20px;">No active or queued jobs.</div>
      <div class="queue-list" id="queueList"></div>
    </section>

    <section class="card" id="historyCard">
      <div class="gallery-header">
        <h2>History (<span id="historyCount">0</span>)</h2>
        <div class="history-tools">
          <input class="history-filter" id="historyFilter" type="search" placeholder="Filter by prompt or model...">
          <button class="btn secondary small" id="clearBtn" type="button">Clear History</button>
        </div>
      </div>
      <div class="empty" id="emptyState">Generated, edited, and upscaled images will appear here and persist across tabs and restarts.</div>
      <div class="grid" id="gallery"></div>
    </section>
  </div>
</main>

<dialog id="lightbox">
  <img id="lightboxImg" alt="Preview">
  <div class="lightbox-caption">
    <div style="flex:1; min-width:0;">
      <div id="lightboxPrompt" style="font-weight:600; word-break:break-word;"></div>
      <div id="lightboxMeta" class="lightbox-meta"></div>
    </div>
    <div style="display:flex; gap:6px; flex-shrink:0;">
      <button class="btn small" id="lightboxReuseBtn" type="button" style="display:none;">Reuse Parameters</button>
      <button class="btn secondary small" id="lightboxCloseBtn" type="button">Close</button>
    </div>
  </div>
  <div id="lightboxDetails" class="lightbox-details" style="display:none;"></div>
  <div id="lightboxRefs" class="lightbox-refs" style="display:none;"></div>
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
let initFileObj = null;
let initPreviewUrl = null;
let upscaleFile = null;
let upscaleSrcDims = { w: 0, h: 0 };
let upscalePreviewUrl = null;
let upscalerCaps = null;
let upscaleDialogCtx = null;
let activeLightboxRes = null;
let submitting = false;

let queueState = {
  queue: [],
  results: [],
  queue_active: true,
  last_message: "",
  last_error: false,
};
let lastQueueSig = "";
let lastSeenCompletedIds = new Set();
let hasInitialSync = false;
let syncInFlight = false;
let syncQueued = false;
let queueSyncTimer = null;
const resultCardCache = new Map();

let syncChannel = null;
try {
  if (typeof BroadcastChannel !== "undefined") {
    syncChannel = new BroadcastChannel("gufo-image-studio-sync");
    syncChannel.onmessage = () => {
      syncQueue();
    };
  }
} catch {}

function notifyOtherTabs() {
  try {
    if (syncChannel) syncChannel.postMessage({ ts: Date.now() });
  } catch {}
}

function updateRunButtonLabel() {
  if (submitting) {
    $("runBtn").textContent = "Queueing...";
    return;
  }
  const hasJobs = queueState.queue.some((q) => q.status === "running" || q.status === "queued");
  if (mode === "edit") {
    $("runBtn").textContent = hasJobs ? "Add Edit to Queue" : "Edit Image";
  } else if (mode === "upscale") {
    $("runBtn").textContent = hasJobs ? "Add Upscale to Queue" : "Upscale Image";
  } else {
    $("runBtn").textContent = hasJobs ? "Add to Queue" : "Generate Image";
  }
}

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
  updateRunButtonLabel();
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

function setInitFile(file, syncInput = true) {
  if (!file || !file.type.startsWith("image/")) return;
  initFileObj = file;
  if (syncInput) {
    try {
      const dt = new DataTransfer();
      dt.items.add(file);
      $("initFile").files = dt.files;
    } catch {}
  }
  if (initPreviewUrl) {
    URL.revokeObjectURL(initPreviewUrl);
    initPreviewUrl = null;
  }
  const objUrl = URL.createObjectURL(file);
  initPreviewUrl = objUrl;
  $("initPreviewImg").src = objUrl;
  $("initSourceName").textContent = file.name || "init.png";
  $("initSourceMeta").textContent = "Reading dimensions...";
  $("initPreviewWrap").style.display = "flex";
  const probe = new Image();
  probe.onload = () => {
    $("initSourceMeta").textContent = `${probe.naturalWidth || 0}x${probe.naturalHeight || 0} px`;
  };
  probe.src = objUrl;
}

function clearInitFile() {
  initFileObj = null;
  $("initFile").value = "";
  if (initPreviewUrl) {
    URL.revokeObjectURL(initPreviewUrl);
    initPreviewUrl = null;
  }
  $("initPreviewImg").removeAttribute("src");
  $("initPreviewWrap").style.display = "none";
}

$("initFile").onchange = (e) => {
  if (e.target.files && e.target.files[0]) {
    setInitFile(e.target.files[0], false);
  } else {
    clearInitFile();
  }
};
$("clearInitBtn").onclick = clearInitFile;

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

function openUpscaleDialog(resId, imageUrl, srcW, srcH, promptText) {
  upscaleDialogCtx = { resId, imageUrl, srcW, srcH, promptText };
  $("dlgUpscaleSrcMeta").textContent = `Source image: ${srcW}x${srcH}`;
  updateUpscaleDialogHint();
  $("upscaleDialog").showModal();
}

$("closeUpscaleDlgBtn").onclick = () => $("upscaleDialog").close();
$("cancelUpscaleDlgBtn").onclick = () => $("upscaleDialog").close();
$("upscaleDialog").onclick = (e) => {
  if (e.target === $("upscaleDialog")) $("upscaleDialog").close();
};
$("confirmUpscaleDlgBtn").onclick = async () => {
  if (!upscaleDialogCtx) return;
  const ctx = upscaleDialogCtx;
  const upMode = $("dlgUpscaleMode").value;
  const targetVal = $("dlgUpscaleTarget").value;
  $("upscaleDialog").close();
  try {
    if (upMode === "diffusion") {
      const model = $("modelName").value.trim() || "qwen-image-2.1-turbo";
      const dims = computeTargetDimsClient(ctx.srcW || 1024, ctx.srcH || 1024, targetVal, "diffusion");
      const targetSize = `${dims.w}x${dims.h}`;
      const stepsStr = $("steps").value.trim();
      const stepsNum = stepsStr ? parseInt(stepsStr, 10) : (/turbo/i.test(model) ? 8 : 16);
      const guidance = parseFloat($("guidance").value || "1");
      const neg = $("negativePrompt").value.trim();
      const bg = $("background").value;
      const seedStr = $("seed").value.trim();
      const payload = {
        tab: "diffusion-upscale",
        source_result_id: ctx.resId,
        model,
        prompt: ctx.promptText || "high detail image",
        size: targetSize,
        steps: stepsNum,
        guidance_scale: guidance,
        strength: 0.35,
        background: bg,
        upscale_target: targetVal,
        est_total_sec: estimateTotalSec(false, targetSize, stepsNum, guidance, 1),
      };
      if (seedStr) payload.seed = parseInt(seedStr, 10);
      if (neg) payload.negative_prompt = neg;
      const loras = selectedLoras();
      if (loras !== null) payload.loras = loras;
      await enqueueJsonJob(payload);
    } else {
      const seedStr = $("upscaleSeed").value.trim() || $("seed").value.trim();
      const payload = {
        tab: "upscale",
        source_result_id: ctx.resId,
        upscale_mode: upMode,
        upscale_target: targetVal,
        prompt: ctx.promptText ? `${ctx.promptText} (${targetVal})` : `Upscale ${targetVal}`,
      };
      if (seedStr) payload.seed = parseInt(seedStr, 10);
      await enqueueJsonJob(payload);
    }
  } catch (err) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Error: ${err.message}`;
  }
};

function syncDefaultSteps(modelId) {
  if (!$("steps").dataset.touched) {
    $("steps").value = /turbo/i.test(modelId || "") ? "8" : (/ming/i.test(modelId || "") ? "12" : "40");
  }
}
syncDefaultSteps($("modelName").value);

let lorasLoaded = false;
let pendingLoraSelection = null;

function applyLoraSelection(loras) {
  const noteEl = $("loraSavedNote");
  if (!Array.isArray(loras)) {
    pendingLoraSelection = null;
    if (noteEl) {
      noteEl.style.display = "none";
      noteEl.textContent = "";
    }
    return [];
  }
  if (!lorasLoaded) {
    pendingLoraSelection = loras.map((l) => ({
      name: String(l.name || ""),
      scale: Number.isFinite(Number(l.scale)) ? Number(l.scale) : 0.8,
    }));
    if (noteEl) {
      if (loras.length > 0) {
        $("loraSection").style.display = "block";
        noteEl.style.display = "block";
        noteEl.style.color = "var(--muted)";
        noteEl.textContent = `Saved LoRAs: ${loras.map((l) => `${l.name} (${l.scale})`).join(", ")}`;
      } else {
        noteEl.style.display = "none";
        noteEl.textContent = "";
      }
    }
    loadLoras();
    return [];
  }

  pendingLoraSelection = null;
  const byName = new Map();
  for (const item of loras) {
    if (!item || !item.name) continue;
    const scVal = Number(item.scale);
    byName.set(String(item.name), Number.isFinite(scVal) ? scVal : 0.8);
  }
  const matched = new Set();
  for (const row of $("loraList").children) {
    const cb = row.querySelector("input[type=checkbox]");
    const sc = row.querySelector("input[type=number]");
    if (!cb || !sc) continue;
    const name = cb.dataset.loraName;
    if (byName.has(name)) {
      cb.checked = true;
      sc.value = String(byName.get(name));
      matched.add(name);
    } else {
      cb.checked = false;
    }
  }
  const missing = loras.filter((l) => l && l.name && !matched.has(String(l.name)));
  if (noteEl) {
    if (missing.length > 0) {
      $("loraSection").style.display = "block";
      noteEl.style.display = "block";
      noteEl.style.color = "var(--warn)";
      noteEl.textContent = `Saved LoRA not loaded on server: ${missing.map((l) => `${l.name} (${l.scale})`).join(", ")}`;
    } else {
      noteEl.style.display = "none";
      noteEl.textContent = "";
    }
  }
  return missing;
}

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
      if (pendingLoraSelection && pendingLoraSelection.length > 0) {
        applyLoraSelection(pendingLoraSelection);
      } else {
        $("loraSection").style.display = "none";
      }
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
      cb.onchange = () => { pendingLoraSelection = null; };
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
      sc.oninput = () => { pendingLoraSelection = null; };
      row.append(cb, lbl, sc);
      wrap.appendChild(row);
    }
    if (pendingLoraSelection !== null) {
      applyLoraSelection(pendingLoraSelection);
    }
  } catch {}
}

function selectedLoras() {
  if (!lorasLoaded) {
    return Array.isArray(pendingLoraSelection) ? pendingLoraSelection : null;
  }
  const rows = $("loraList").children;
  if (!rows.length) {
    return Array.isArray(pendingLoraSelection) ? pendingLoraSelection : null;
  }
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

async function fetchResultAsFile(imageUrl, filename) {
  const resp = await fetch(imageUrl);
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const blob = await resp.blob();
  return new File([blob], filename || "gufo-image.png", { type: blob.type || "image/png" });
}

function formatInputKindLabel(kind, idx) {
  if (kind === "init") return "Start";
  if (kind === "source") return "Src";
  return `#${idx + 1}`;
}

function openLightbox(res, customPreview = null) {
  const detailsEl = $("lightboxDetails");
  const refsEl = $("lightboxRefs");
  const reuseBtn = $("lightboxReuseBtn");
  detailsEl.innerHTML = "";
  refsEl.innerHTML = "";

  if (customPreview) {
    activeLightboxRes = null;
    $("lightboxImg").src = customPreview.url;
    $("lightboxPrompt").textContent = customPreview.title || "Reference Image";
    $("lightboxMeta").textContent = customPreview.meta || "";
    detailsEl.style.display = "none";
    refsEl.style.display = "none";
    reuseBtn.style.display = "none";
    $("lightbox").showModal();
    return;
  }

  activeLightboxRes = res;
  $("lightboxImg").src = res.image_url;
  $("lightboxPrompt").textContent = res.prompt || "";
  $("lightboxMeta").textContent = res.meta || "";
  reuseBtn.style.display = "inline-block";

  const addDetail = (label, val) => {
    if (val === null || val === undefined || val === "") return;
    const item = document.createElement("div");
    item.className = "lightbox-kv";
    const k = document.createElement("div");
    k.className = "lightbox-kv-label";
    k.textContent = label;
    const v = document.createElement("div");
    v.className = "lightbox-kv-val";
    v.textContent = String(val);
    item.append(k, v);
    detailsEl.appendChild(item);
  };

  addDetail("Mode", res.mode);
  addDetail("Model", res.model);
  if (res.negative_prompt) addDetail("Negative Prompt", res.negative_prompt);
  if (res.size) addDetail("Output Size", res.size);
  if (res.requested_size && res.requested_size !== res.size) {
    addDetail("Requested Size", res.requested_size);
  }
  if (res.steps !== null && res.steps !== undefined) addDetail("Steps", res.steps);
  if (res.mode !== "upscale") {
    addDetail("Guidance", res.guidance_scale !== null && res.guidance_scale !== undefined ? res.guidance_scale : 1);
    addDetail("Strength", res.strength !== null && res.strength !== undefined ? res.strength : 1);
    if (res.count && res.count > 1) addDetail("Count (n)", res.count);
    addDetail("Background", res.background || "auto");
  }
  addDetail("Seed", res.seed !== null && res.seed !== undefined ? res.seed : "Random");
  if (res.upscale_mode) addDetail("Upscaler", res.upscale_mode);
  if (res.upscale_target) addDetail("Upscale Target", res.upscale_target);
  if (res.post_upscale_scale && res.post_upscale_scale !== "none") {
    addDetail("Post-Gen Upscale", `${res.post_upscale_scale}x (${res.post_upscale_mode || "quality"})`);
  }
  if (Array.isArray(res.loras) && res.loras.length > 0) {
    addDetail("LoRAs", res.loras.map((l) => `${l.name} (${l.scale})`).join(", "));
  } else if (Array.isArray(res.loras) && res.mode !== "upscale") {
    addDetail("LoRAs", "None");
  }
  if (res.elapsed_sec > 0) addDetail("Time", formatDuration(res.elapsed_sec));

  detailsEl.style.display = detailsEl.children.length > 0 ? "grid" : "none";

  const inputs = Array.isArray(res.input_files) ? res.input_files : [];
  if (inputs.length > 0) {
    inputs.forEach((inp, idx) => {
      const chip = document.createElement("div");
      chip.className = "lightbox-ref-item";
      const thumb = document.createElement("img");
      thumb.src = inp.url;
      thumb.alt = inp.name || `input ${idx + 1}`;
      thumb.title = "Click to preview full image";
      thumb.onclick = () => openLightbox(res, {
        url: inp.url,
        title: inp.name || `Input ${idx + 1}`,
        meta: `${formatInputKindLabel(inp.kind, idx)} image for "${res.prompt || res.id}"`,
      });
      const lbl = document.createElement("span");
      lbl.textContent = `${formatInputKindLabel(inp.kind, idx)}: ${inp.name || "image.png"}`;
      lbl.title = lbl.textContent;
      chip.append(thumb, lbl);
      refsEl.appendChild(chip);
    });
    refsEl.style.display = "flex";
  } else {
    refsEl.style.display = "none";
  }

  $("lightbox").showModal();
}

async function reuseResultSettings(res) {
  if (!res) return;
  $("statusBar").className = "status-bar";
  $("statusBar").textContent = "Loading parameters from history...";

  let targetMode = "generate";
  if (res.mode === "edit") {
    targetMode = "edit";
  } else if (res.mode === "upscale" || res.mode === "diffusion") {
    targetMode = "upscale";
    const upVal = res.mode === "diffusion" ? "diffusion" : (res.upscale_mode || "");
    if (upVal && Array.from($("upscaleMode").options).some((o) => o.value === upVal)) {
      $("upscaleMode").value = upVal;
      $("upscaleMode").dataset.touched = "1";
    }
    if (res.upscale_target && Array.from($("upscaleTarget").options).some((o) => o.value === res.upscale_target)) {
      $("upscaleTarget").value = res.upscale_target;
    }
  }

  setMode(targetMode);

  if (res.mode !== "upscale") {
    $("prompt").value = res.prompt || "";
    $("negativePrompt").value = res.negative_prompt || "";
    if (res.model) {
      $("modelName").value = res.model;
      $("modelName").dataset.touched = "1";
    }
    const targetSize = res.requested_size || res.size || "";
    if (targetSize) {
      const presetSel = $("sizePreset");
      const hasOpt = Array.from(presetSel.options).some((o) => o.value === targetSize);
      if (hasOpt) {
        presetSel.value = targetSize;
        $("customSizeWrap").style.display = "none";
      } else {
        presetSel.value = "custom";
        $("customSize").value = targetSize;
        $("customSizeWrap").style.display = "block";
      }
      presetSel.dataset.touched = "1";
    }
    if (res.steps !== null && res.steps !== undefined) {
      $("steps").value = String(res.steps);
      $("steps").dataset.touched = "1";
    } else {
      delete $("steps").dataset.touched;
      syncDefaultSteps($("modelName").value);
    }
    $("guidance").value = (res.guidance_scale !== null && res.guidance_scale !== undefined)
      ? String(res.guidance_scale)
      : "1";
    $("strength").value = (res.strength !== null && res.strength !== undefined)
      ? String(res.strength)
      : "1";
    $("count").value = (res.count !== null && res.count !== undefined)
      ? String(res.count)
      : "1";
    $("seed").value = (res.seed !== null && res.seed !== undefined) ? String(res.seed) : "";
    if (res.background && Array.from($("background").options).some((o) => o.value === res.background)) {
      $("background").value = res.background;
    } else {
      $("background").value = "auto";
    }
    const postScale = res.post_upscale_scale || "none";
    if (Array.from($("postUpscaleScale").options).some((o) => o.value === postScale)) {
      $("postUpscaleScale").value = postScale;
    }
    const postMode = res.post_upscale_mode || "quality";
    if (Array.from($("postUpscaleMode").options).some((o) => o.value === postMode)) {
      $("postUpscaleMode").value = postMode;
      $("postUpscaleMode").dataset.touched = "1";
    }
    applyLoraSelection(res.loras);
  } else {
    $("upscaleSeed").value = (res.seed !== null && res.seed !== undefined) ? String(res.seed) : "";
  }

  const inputs = Array.isArray(res.input_files) ? res.input_files : [];
  let loadWarnings = [];
  if (res.mode === "edit") {
    editFiles = [];
    renderThumbs();
    const refInputs = inputs.filter((f) => f.kind === "ref");
    for (const rf of refInputs) {
      try {
        const fileObj = await fetchResultAsFile(rf.url, rf.name || "ref.png");
        if (editFiles.length < 10) editFiles.push(fileObj);
      } catch (err) {
        loadWarnings.push(`ref "${rf.name}": ${err.message}`);
      }
    }
    renderThumbs();
  } else if (res.mode === "generate") {
    clearInitFile();
    const initInp = inputs.find((f) => f.kind === "init");
    if (initInp) {
      try {
        const fileObj = await fetchResultAsFile(initInp.url, initInp.name || "init.png");
        setInitFile(fileObj, true);
      } catch (err) {
        loadWarnings.push(`start image: ${err.message}`);
      }
    }
  } else if (res.mode === "upscale" || res.mode === "diffusion") {
    clearUpscaleFile();
    const srcInp = inputs.find((f) => f.kind === "source");
    const srcUrl = srcInp ? srcInp.url : (res.source_result_id ? `/api/results/${encodeURIComponent(res.source_result_id)}/content` : "");
    const srcName = (srcInp && srcInp.name) || res.source_name || "source.png";
    if (srcUrl) {
      try {
        const fileObj = await fetchResultAsFile(srcUrl, srcName);
        setUpscaleFile(fileObj);
      } catch (err) {
        loadWarnings.push(`source image: ${err.message}`);
      }
    }
  }

  window.scrollTo({ top: 0, behavior: "smooth" });
  if (loadWarnings.length > 0) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Loaded parameters (could not restore ${loadWarnings.join(", ")}).`;
  } else {
    $("statusBar").className = "status-bar";
    $("statusBar").textContent = "Loaded all parameters from history.";
  }
}

function createResultCard(res) {
  const card = document.createElement("div");
  card.className = "result";
  card.dataset.resId = res.id;

  const img = document.createElement("img");
  img.src = res.image_url;
  img.alt = res.prompt || "Generated image";
  img.loading = "lazy";
  img.onclick = () => openLightbox(res);

  const body = document.createElement("div");
  body.className = "result-body";

  const p = document.createElement("div");
  p.className = "result-prompt";
  p.textContent = res.prompt || "";
  p.title = res.prompt || "";

  const meta = document.createElement("div");
  meta.className = "result-meta";
  meta.textContent = res.meta || "";

  const paramsWrap = document.createElement("div");
  paramsWrap.className = "result-params";
  const addChip = (text, cls = "") => {
    const c = document.createElement("span");
    c.className = cls ? `param-chip ${cls}` : "param-chip";
    c.textContent = text;
    c.title = text;
    paramsWrap.appendChild(c);
  };
  if (res.model && res.mode !== "upscale") addChip(res.model);
  if (res.steps !== null && res.steps !== undefined) addChip(`${res.steps} steps`);
  if (res.mode !== "upscale" && res.guidance_scale !== null && res.guidance_scale !== undefined && Number(res.guidance_scale) !== 1) {
    addChip(`CFG ${res.guidance_scale}`);
  }
  if (res.mode !== "upscale" && res.strength !== null && res.strength !== undefined && Number(res.strength) !== 1) {
    addChip(`Str ${res.strength}`);
  }
  if (res.background && res.background !== "auto") addChip(`BG ${res.background}`);
  if (res.requested_size && res.requested_size !== res.size) addChip(`Req ${res.requested_size}`);
  if (res.post_upscale_scale && res.post_upscale_scale !== "none") {
    addChip(`+${res.post_upscale_scale}x ${res.post_upscale_mode || ""}`.trim());
  }
  if (Array.isArray(res.loras)) {
    for (const l of res.loras) {
      if (l && l.name) addChip(`LoRA: ${l.name} (${l.scale})`, "lora");
    }
  }

  let negEl = null;
  if (res.negative_prompt) {
    negEl = document.createElement("div");
    negEl.className = "result-neg";
    negEl.textContent = `Neg: ${res.negative_prompt}`;
    negEl.title = `Negative prompt: ${res.negative_prompt}`;
  }

  let refsEl = null;
  const inputs = Array.isArray(res.input_files) ? res.input_files : [];
  if (inputs.length > 0) {
    refsEl = document.createElement("div");
    refsEl.className = "result-refs";
    inputs.forEach((inp, idx) => {
      const box = document.createElement("div");
      box.className = "result-ref-thumb";
      box.title = `${formatInputKindLabel(inp.kind, idx)}: ${inp.name || "image"}`;
      const tImg = document.createElement("img");
      tImg.src = inp.url;
      tImg.alt = inp.name || "Reference";
      tImg.loading = "lazy";
      const badge = document.createElement("span");
      badge.textContent = formatInputKindLabel(inp.kind, idx);
      box.onclick = (e) => {
        e.stopPropagation();
        openLightbox(res, {
          url: inp.url,
          title: inp.name || `Input ${idx + 1}`,
          meta: `${formatInputKindLabel(inp.kind, idx)} image`,
        });
      };
      box.append(tImg, badge);
      refsEl.appendChild(box);
    });
  }

  const actions = document.createElement("div");
  actions.className = "result-actions";

  const dl = document.createElement("a");
  dl.href = `${res.image_url}?download=1`;
  dl.download = res.filename || `gufo-${res.id}.png`;
  dl.textContent = "Download";

  const toEdit = document.createElement("button");
  toEdit.type = "button";
  toEdit.textContent = "Edit";
  toEdit.title = "Send to Edit tab";
  toEdit.onclick = async () => {
    try {
      const f = await fetchResultAsFile(res.image_url, res.filename || `edit-${res.id}.png`);
      addFiles([f]);
      setMode("edit");
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Error loading image: ${err.message}`;
    }
  };

  const toUpscale = document.createElement("button");
  toUpscale.type = "button";
  toUpscale.textContent = "To Upscale";
  toUpscale.onclick = async () => {
    try {
      const f = await fetchResultAsFile(res.image_url, res.filename || `upscale-${res.id}.png`);
      setUpscaleFile(f);
      setMode("upscale");
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Error loading image: ${err.message}`;
    }
  };

  const upscaleBtn = document.createElement("button");
  upscaleBtn.type = "button";
  upscaleBtn.textContent = "Upscale...";
  upscaleBtn.onclick = () => {
    const w = res.width || img.naturalWidth || 1024;
    const h = res.height || img.naturalHeight || 1024;
    openUpscaleDialog(res.id, res.image_url, w, h, res.prompt || "");
  };

  const reuseBtn = document.createElement("button");
  reuseBtn.type = "button";
  reuseBtn.textContent = "Reuse";
  reuseBtn.title = "Load all parameters, LoRAs, and reference images into form";
  reuseBtn.onclick = () => reuseResultSettings(res);

  const delBtn = document.createElement("button");
  delBtn.type = "button";
  delBtn.className = "del-btn";
  delBtn.textContent = "x";
  delBtn.title = "Delete from history";
  delBtn.onclick = async () => {
    try {
      const resp = await fetch(`/api/results/${encodeURIComponent(res.id)}`, { method: "DELETE" });
      if (resp.ok) {
        const snap = await resp.json();
        applySnapshot(snap);
        notifyOtherTabs();
      }
    } catch {}
  };

  actions.append(dl, toEdit, toUpscale, upscaleBtn, reuseBtn, delBtn);
  body.append(p, meta);
  if (paramsWrap.children.length > 0) body.append(paramsWrap);
  if (negEl) body.append(negEl);
  if (refsEl) body.append(refsEl);
  body.append(actions);
  card.append(img, body);
  return card;
}

function renderGallery() {
  const results = Array.isArray(queueState.results) ? queueState.results : [];
  $("historyCount").textContent = String(results.length);
  const filterText = ($("historyFilter").value || "").trim().toLowerCase();
  const filtered = filterText
    ? results.filter((r) => {
        const loraNames = Array.isArray(r.loras) ? r.loras.map((l) => `${l.name || ""} ${l.scale ?? ""}`).join(" ") : "";
        const refNames = Array.isArray(r.input_files) ? r.input_files.map((f) => f.name || "").join(" ") : "";
        const hay = `${r.prompt || ""} ${r.negative_prompt || ""} ${r.meta || ""} ${r.model || ""} ${r.mode || ""} ${r.upscale_mode || ""} ${r.seed ?? ""} ${loraNames} ${refNames}`.toLowerCase();
        return hay.includes(filterText);
      })
    : results;

  const gallery = $("gallery");
  const keepIds = new Set(filtered.map((r) => r.id));

  for (const id of Array.from(resultCardCache.keys())) {
    if (!results.some((r) => r.id === id)) {
      resultCardCache.delete(id);
    }
  }
  for (const node of Array.from(gallery.children)) {
    if (!keepIds.has(node.dataset.resId)) {
      node.remove();
    }
  }

  for (let i = 0; i < filtered.length; i++) {
    const res = filtered[i];
    let card = resultCardCache.get(res.id);
    if (!card) {
      card = createResultCard(res);
      resultCardCache.set(res.id, card);
    }
    const atIdx = gallery.children[i];
    if (atIdx !== card) {
      gallery.insertBefore(card, atIdx || null);
    }
  }

  if (filtered.length === 0) {
    $("emptyState").style.display = "block";
    $("emptyState").textContent = results.length > 0
      ? "No history items match the current filter."
      : "Generated, edited, and upscaled images will appear here and persist across tabs and restarts.";
  } else {
    $("emptyState").style.display = "none";
  }
}

$("historyFilter").oninput = () => renderGallery();
$("lightboxReuseBtn").onclick = () => {
  const target = activeLightboxRes;
  $("lightbox").close();
  if (target) reuseResultSettings(target);
};
$("lightboxCloseBtn").onclick = () => $("lightbox").close();
$("lightbox").onclick = (e) => {
  if (e.target === $("lightbox")) $("lightbox").close();
};
$("clearBtn").onclick = async () => {
  if ((queueState.results || []).length === 0) return;
  if (!confirm("Clear all saved image history across all tabs?")) return;
  try {
    const resp = await fetch("/api/results/clear", { method: "POST" });
    if (resp.ok) {
      const snap = await resp.json();
      applySnapshot(snap);
      notifyOtherTabs();
    }
  } catch {}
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

function queueTabLabel(tab) {
  if (tab === "edit") return "Edit";
  if (tab === "upscale") return "Upscale";
  if (tab === "diffusion-upscale") return "Diffusion";
  return "Generate";
}

function buildQueueMetaLine(item) {
  const parts = [];
  if (item.tab === "upscale") {
    parts.push(item.upscale_mode || "quality");
    if (item.upscale_target) parts.push(item.upscale_target);
  } else {
    if (item.size) parts.push(item.size);
    if (item.steps) parts.push(`${item.steps} steps`);
    if (item.count && item.count > 1) parts.push(`x${item.count}`);
    if (item.model) parts.push(item.model);
    if (item.ref_count > 0) parts.push(`${item.ref_count} ref${item.ref_count === 1 ? "" : "s"}`);
    if (item.has_init_image) parts.push("img2img");
    if (Array.isArray(item.loras) && item.loras.length > 0) {
      parts.push(`LoRA: ${item.loras.map((l) => `${l.name} (${l.scale})`).join(", ")}`);
    }
    if (item.post_upscale_scale && item.post_upscale_scale !== "none") {
      parts.push(`+up ${item.post_upscale_scale}x`);
    }
  }
  return parts.join(" · ");
}

function estimateRunningProgress(item) {
  let pct = typeof item.progress === "number" ? item.progress : 0;
  const baseText = item.status_text || "";
  if (
    item.tab !== "upscale" &&
    pct <= 15 &&
    item.est_total_sec > 1 &&
    item.started_at &&
    !baseText.startsWith("Post-upscaling")
  ) {
    const elapsed = Math.max(0, (Date.now() - item.started_at) / 1000);
    pct = Math.max(8, Math.min(95, Math.round((elapsed / item.est_total_sec) * 90)));
  }
  return Math.max(0, Math.min(100, pct));
}

function formatRunningSummary(item) {
  const elapsed = item.started_at ? Math.max(0, (Date.now() - item.started_at) / 1000) : 0;
  const baseText = item.status_text || "Running...";
  const pct = estimateRunningProgress(item);
  if (item.tab === "upscale" || (item.progress && item.progress > 15)) {
    return `${baseText} (${formatDuration(elapsed)})`;
  }
  const est = item.est_total_sec || 0;
  if (est > 1) {
    const rem = est - elapsed;
    const eta = rem > 1 ? `ETA ~${formatDuration(rem)}` : "finishing up...";
    return `${baseText} ${pct}% · Elapsed ${formatDuration(elapsed)} | ${eta}`;
  }
  return `${baseText} ${pct}% · Elapsed ${formatDuration(elapsed)}`;
}

function updateLiveQueueTimers() {
  const queue = Array.isArray(queueState.queue) ? queueState.queue : [];
  const active = queue.find((q) => q.status === "running") || null;
  if (!active) return;

  const summary = formatRunningSummary(active);
  const pct = estimateRunningProgress(active);
  $("queueProgressWrap").style.display = "block";
  $("queueProgressBar").style.width = `${pct}%`;
  $("queueStatusBar").className = "status-bar";
  $("queueStatusBar").textContent = summary;

  const elNode = document.querySelector(".queue-item.running .queue-live-time");
  if (elNode) {
    elNode.textContent = summary;
  }
}

async function queueAction(url, method = "POST", bodyObj = null) {
  const opts = { method };
  if (bodyObj !== null) {
    opts.headers = { "Content-Type": "application/json" };
    opts.body = JSON.stringify(bodyObj);
  }
  const resp = await fetch(url, opts);
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error((data && data.error && data.error.message) || `HTTP ${resp.status}`);
  }
  applySnapshot(data);
  notifyOtherTabs();
  return data;
}

function renderQueue() {
  const queue = Array.isArray(queueState.queue) ? queueState.queue : [];
  const queueActive = Boolean(queueState.queue_active);
  const active = queue.find((q) => q.status === "running") || null;
  const queuedItems = queue.filter((q) => q.status === "queued");

  $("queueCount").textContent = String(queue.length);
  $("toggleQueueBtn").textContent = queueActive ? "Pause Queue" : "Resume Queue";
  $("cancelActiveBtn").style.display = active ? "inline-block" : "none";
  $("cancelActiveBtn").disabled = Boolean(active && active.cancelled);
  $("clearQueueBtn").disabled = !queue.some((q) => q.status !== "running");

  if (active) {
    updateLiveQueueTimers();
  } else {
    $("queueProgressWrap").style.display = "none";
    $("queueProgressBar").style.width = "0%";
    if (!queueActive && queuedItems.length > 0) {
      $("queueStatusBar").className = "status-bar";
      $("queueStatusBar").textContent = `Queue paused (${queuedItems.length} pending). Click "Resume Queue" to run.`;
    } else if (queueState.last_message) {
      $("queueStatusBar").className = queueState.last_error ? "status-bar error" : "status-bar";
      $("queueStatusBar").textContent = queueState.last_message;
    } else {
      $("queueStatusBar").className = "status-bar";
      $("queueStatusBar").textContent = "";
    }
  }

  const sig = JSON.stringify({
    q: queue.map((x) => [x.id, x.status, x.cancelled, x.status_text, x.error, x.prompt, x.progress]),
    a: queueActive,
  });
  if (sig === lastQueueSig) {
    return;
  }
  lastQueueSig = sig;

  const list = $("queueList");
  list.innerHTML = "";
  if (queue.length === 0) {
    $("queueEmptyState").style.display = "block";
    return;
  }
  $("queueEmptyState").style.display = "none";

  let queuedIdx = 0;
  for (const item of queue) {
    const row = document.createElement("div");
    row.className = `queue-item ${item.status}`;

    const main = document.createElement("div");
    main.className = "queue-main";

    const head = document.createElement("div");
    head.className = "queue-head";

    const stBadge = document.createElement("span");
    stBadge.className = `queue-badge ${item.status === "running" ? "running" : (item.status === "failed" ? "failed" : (!queueActive && item.status === "queued" ? "paused" : ""))}`;
    if (item.status === "running") {
      stBadge.textContent = item.cancelled ? "Cancelling" : "Running";
    } else if (item.status === "failed") {
      stBadge.textContent = "Failed";
    } else {
      queuedIdx += 1;
      stBadge.textContent = queueActive ? `Queued #${queuedIdx}` : `Paused #${queuedIdx}`;
    }

    const modeBadge = document.createElement("span");
    modeBadge.className = "queue-badge";
    modeBadge.textContent = queueTabLabel(item.tab);

    head.append(stBadge, modeBadge);

    const promptEl = document.createElement("div");
    promptEl.className = "queue-prompt";
    promptEl.textContent = item.prompt || "";
    promptEl.title = item.prompt || "";

    const subEl = document.createElement("div");
    subEl.className = "queue-sub";
    subEl.textContent = buildQueueMetaLine(item);

    main.append(head, promptEl, subEl);

    if (item.status === "running") {
      const liveEl = document.createElement("div");
      liveEl.className = "queue-sub queue-live-time";
      liveEl.style.color = "var(--accent)";
      liveEl.textContent = formatRunningSummary(item);
      main.appendChild(liveEl);
    }
    if (item.status === "failed" && item.error) {
      const errEl = document.createElement("div");
      errEl.className = "queue-err";
      errEl.textContent = item.error;
      main.appendChild(errEl);
    }

    const acts = document.createElement("div");
    acts.className = "queue-item-actions";

    if (item.status === "queued") {
      const qOnly = queue.filter((q) => q.status === "queued");
      const qPos = qOnly.findIndex((q) => q.id === item.id);

      const upBtn = document.createElement("button");
      upBtn.type = "button";
      upBtn.className = "mini-btn";
      upBtn.textContent = "Up";
      upBtn.disabled = qPos <= 0;
      upBtn.onclick = () => queueAction(`/api/queue/${encodeURIComponent(item.id)}/move`, "POST", { direction: "up" }).catch(() => {});

      const dnBtn = document.createElement("button");
      dnBtn.type = "button";
      dnBtn.className = "mini-btn";
      dnBtn.textContent = "Down";
      dnBtn.disabled = qPos < 0 || qPos >= qOnly.length - 1;
      dnBtn.onclick = () => queueAction(`/api/queue/${encodeURIComponent(item.id)}/move`, "POST", { direction: "down" }).catch(() => {});

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "mini-btn danger";
      rmBtn.textContent = "Cancel";
      rmBtn.onclick = () => queueAction(`/api/queue/${encodeURIComponent(item.id)}`, "DELETE").catch(() => {});

      acts.append(upBtn, dnBtn, rmBtn);
    } else if (item.status === "running") {
      const cancelBtn = document.createElement("button");
      cancelBtn.type = "button";
      cancelBtn.className = "mini-btn danger";
      cancelBtn.textContent = item.cancelled ? "Cancelling..." : "Cancel";
      cancelBtn.disabled = Boolean(item.cancelled);
      cancelBtn.onclick = () => queueAction(`/api/queue/${encodeURIComponent(item.id)}`, "DELETE").catch(() => {});
      acts.appendChild(cancelBtn);
    } else if (item.status === "failed") {
      const retryBtn = document.createElement("button");
      retryBtn.type = "button";
      retryBtn.className = "mini-btn";
      retryBtn.textContent = "Retry";
      retryBtn.onclick = () => queueAction(`/api/queue/${encodeURIComponent(item.id)}/retry`, "POST").catch(() => {});

      const rmBtn = document.createElement("button");
      rmBtn.type = "button";
      rmBtn.className = "mini-btn danger";
      rmBtn.textContent = "x";
      rmBtn.onclick = () => queueAction(`/api/queue/${encodeURIComponent(item.id)}`, "DELETE").catch(() => {});

      acts.append(retryBtn, rmBtn);
    }

    row.append(main, acts);
    list.appendChild(row);
  }
}

function applySnapshot(snap) {
  if (!snap || typeof snap !== "object") return;
  const results = Array.isArray(snap.results) ? snap.results : [];
  if (hasInitialSync) {
    for (const r of results) {
      if (!lastSeenCompletedIds.has(r.id) && (r.mode === "generate" || r.mode === "edit") && r.elapsed_sec > 0 && r.size && r.steps) {
        recordTiming(r.mode === "edit", r.size, r.steps, r.guidance_scale || 1, 1, r.elapsed_sec);
      }
    }
  }
  lastSeenCompletedIds = new Set(results.map((r) => r.id));
  hasInitialSync = true;

  queueState = {
    queue: Array.isArray(snap.queue) ? snap.queue : [],
    results,
    queue_active: snap.queue_active !== undefined ? Boolean(snap.queue_active) : true,
    last_message: snap.last_message || "",
    last_error: Boolean(snap.last_error),
  };

  renderQueue();
  renderGallery();
  updateRunButtonLabel();
}

async function syncQueue() {
  if (syncInFlight) {
    syncQueued = true;
    return;
  }
  syncInFlight = true;
  try {
    const resp = await fetch("/api/queue");
    if (resp.ok) {
      const data = await resp.json();
      applySnapshot(data);
    }
  } catch {} finally {
    syncInFlight = false;
    if (syncQueued) {
      syncQueued = false;
      syncQueue();
    }
  }
}

function scheduleQueueSync() {
  if (queueSyncTimer) clearTimeout(queueSyncTimer);
  const hasActive = queueState.queue.some((q) => q.status === "running" || q.status === "queued");
  queueSyncTimer = setTimeout(async () => {
    await syncQueue();
    scheduleQueueSync();
  }, hasActive ? 800 : 2000);
}

$("toggleQueueBtn").onclick = () => {
  const endpoint = queueState.queue_active ? "/api/queue/pause" : "/api/queue/start";
  queueAction(endpoint, "POST").catch(() => {});
};
$("cancelActiveBtn").onclick = () => {
  const active = queueState.queue.find((q) => q.status === "running");
  if (!active) return;
  queueAction(`/api/queue/${encodeURIComponent(active.id)}`, "DELETE").catch(() => {});
};
$("clearQueueBtn").onclick = () => {
  queueAction("/api/queue/clear", "POST").catch(() => {});
};

async function enqueueJsonJob(payload) {
  const resp = await fetch("/api/queue", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error((data && data.error && data.error.message) || `HTTP ${resp.status}`);
  }
  applySnapshot(data);
  notifyOtherTabs();
  $("statusBar").className = "status-bar";
  $("statusBar").textContent = queueState.queue_active
    ? `Queued job ${data.id}.`
    : `Queued job ${data.id} (queue is paused).`;
  scheduleQueueSync();
  return data;
}

async function enqueueFormJob(formData) {
  const resp = await fetch("/api/queue", {
    method: "POST",
    body: formData,
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error((data && data.error && data.error.message) || `HTTP ${resp.status}`);
  }
  applySnapshot(data);
  notifyOtherTabs();
  $("statusBar").className = "status-bar";
  $("statusBar").textContent = queueState.queue_active
    ? `Queued job ${data.id}.`
    : `Queued job ${data.id} (queue is paused).`;
  scheduleQueueSync();
  return data;
}

$("studioForm").onsubmit = async (e) => {
  e.preventDefault();
  if (submitting) return;

  $("statusBar").className = "status-bar";
  if (mode === "upscale") {
    if (!upscaleFile) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = "Select an image to upscale.";
      return;
    }
    const upMode = $("upscaleMode").value;
    const targetVal = $("upscaleTarget").value;
    submitting = true;
    $("runBtn").disabled = true;
    updateRunButtonLabel();
    try {
      const form = new FormData();
      if (upMode === "diffusion") {
        const model = $("modelName").value.trim() || "qwen-image-2.1-turbo";
        const w = upscaleSrcDims.w || 1024;
        const h = upscaleSrcDims.h || 1024;
        const dims = computeTargetDimsClient(w, h, targetVal, "diffusion");
        const targetSize = `${dims.w}x${dims.h}`;
        const stepsStr = $("steps").value.trim();
        const stepsNum = stepsStr ? parseInt(stepsStr, 10) : (/turbo/i.test(model) ? 8 : 16);
        const guidance = parseFloat($("guidance").value || "1");
        const neg = $("negativePrompt").value.trim();
        const bg = $("background").value;
        const seedStr = $("seed").value.trim();
        const promptText = $("prompt").value.trim() || "high resolution detailed image";
        form.append("tab", "diffusion-upscale");
        form.append("source_image", upscaleFile);
        form.append("model", model);
        form.append("prompt", promptText);
        form.append("size", targetSize);
        form.append("steps", String(stepsNum));
        form.append("guidance_scale", String(guidance));
        form.append("strength", "0.35");
        form.append("background", bg);
        form.append("upscale_target", targetVal);
        form.append("est_total_sec", String(estimateTotalSec(false, targetSize, stepsNum, guidance, 1)));
        if (seedStr) form.append("seed", seedStr);
        if (neg) form.append("negative_prompt", neg);
        const loras = selectedLoras();
        if (loras !== null) form.append("loras", JSON.stringify(loras));
      } else {
        form.append("tab", "upscale");
        form.append("source_image", upscaleFile);
        form.append("upscale_mode", upMode);
        form.append("upscale_target", targetVal);
        form.append("prompt", upscaleFile.name || "Upscaled image");
        const seedStr = $("upscaleSeed").value.trim();
        if (seedStr) form.append("seed", seedStr);
      }
      await enqueueFormJob(form);
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Error: ${err.message}`;
    } finally {
      submitting = false;
      $("runBtn").disabled = false;
      updateRunButtonLabel();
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
  const stepsNum = stepsStr ? parseInt(stepsStr, 10) : (/turbo/i.test(model) ? 8 : (/ming/i.test(model) ? 12 : 40));
  const guidance = parseFloat($("guidance").value || "1");
  const strength = parseFloat($("strength").value || "1");
  const count = parseInt($("count").value || "1", 10);
  const seedStr = $("seed").value.trim();
  const neg = $("negativePrompt").value.trim();
  const bg = $("background").value;
  const postScale = $("postUpscaleScale").value;
  const postMode = $("postUpscaleMode").value;

  if (mode === "edit" && editFiles.length === 0) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = "Add at least one reference image to edit.";
    return;
  }

  const estTotal = estimateTotalSec(mode === "edit", size, stepsNum, guidance, count);
  submitting = true;
  $("runBtn").disabled = true;
  updateRunButtonLabel();
  try {
    const loras = selectedLoras();
    const initInput = mode === "generate" ? (initFileObj || ($("initFile").files && $("initFile").files[0]) || null) : null;
    if (mode === "generate" && !initInput) {
      const payload = {
        tab: "generate",
        model,
        prompt,
        size,
        count,
        background: bg,
        guidance_scale: guidance,
        post_upscale_scale: postScale,
        post_upscale_mode: postMode,
        est_total_sec: estTotal,
      };
      if (stepsStr) payload.steps = parseInt(stepsStr, 10);
      if (seedStr) payload.seed = parseInt(seedStr, 10);
      if (neg) payload.negative_prompt = neg;
      if (loras !== null) payload.loras = loras;
      await enqueueJsonJob(payload);
    } else {
      const form = new FormData();
      form.append("tab", mode);
      form.append("model", model);
      form.append("prompt", prompt);
      form.append("size", size);
      form.append("count", String(count));
      form.append("background", bg);
      form.append("guidance_scale", String(guidance));
      form.append("strength", String(strength));
      form.append("post_upscale_scale", postScale);
      form.append("post_upscale_mode", postMode);
      form.append("est_total_sec", String(estTotal));
      if (stepsStr) form.append("steps", stepsStr);
      if (seedStr) form.append("seed", seedStr);
      if (neg) form.append("negative_prompt", neg);
      if (loras !== null) form.append("loras", JSON.stringify(loras));
      if (initInput) {
        form.append("init_image", initInput);
      } else {
        for (const f of editFiles) form.append("image[]", f);
      }
      await enqueueFormJob(form);
    }
  } catch (err) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Error: ${err.message}`;
  } finally {
    submitting = false;
    $("runBtn").disabled = false;
    updateRunButtonLabel();
  }
};

window.addEventListener("focus", () => syncQueue());
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) syncQueue();
});
setInterval(updateLiveQueueTimers, 250);
syncQueue().then(() => scheduleQueueSync());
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
                    m_done = re.search(r"\bdone\s+(\d{1,3})(?:\.\d+)?%", line_s)
                    m_pct = m_done or re.search(r"(\d{1,3})(?:\.\d+)?%", line_s)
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


def _parse_multipart_items(
    content_type: str, body: bytes
) -> tuple[dict[str, str], list[tuple[str, str, bytes]]]:
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_block + body)
    if not msg.is_multipart():
        raise ValueError("Invalid multipart/form-data payload")
    fields: dict[str, str] = {}
    files: list[tuple[str, str, bytes]] = []
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        payload = part.get_payload(decode=True) or b""
        filename = part.get_filename()
        if filename is not None or name in ("image", "image[]"):
            files.append((name, filename or f"{name}.png", payload))
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[name] = payload.decode(charset, errors="replace")
    return fields, files


def _parse_multipart_form(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, bytes]]:
    fields, file_items = _parse_multipart_items(content_type, body)
    files: dict[str, bytes] = {}
    for name, _filename, payload in file_items:
        files[name] = payload
    return fields, files


def _multipart_encode(fields: dict[str, str], files: list[tuple[str, str, str]]) -> tuple[str, bytes]:
    boundary = f"----GufoImageBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(str(v).encode("utf-8"))
        chunks.append(b"\r\n")
    for field_name, filename, path in files:
        safe_name = os.path.basename(filename or "image.png").replace('"', "_")
        ext = os.path.splitext(safe_name)[1].lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{safe_name}"\r\n'
            f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
        )
        with open(path, "rb") as f:
            chunks.append(f.read())
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


_QUEUE_COND = threading.Condition(threading.RLock())
_SHARED_QUEUE_LOCK = _QUEUE_COND
_SHARED_QUEUE: list[dict] = []
_SHARED_RESULTS: list[dict] = []
_QUEUE_SEQ = 1
_RESULTS_SEQ = 1
_QUEUE_ACTIVE = True
_QUEUE_LAST_MESSAGE = ""
_QUEUE_LAST_ERROR = False
_QUEUE_WORKER_STARTED = False
_QUEUE_RUNTIME_CFG: dict[str, str] = {
    "backend_url": "http://127.0.0.1:8081",
    "gufo_exe": "",
    "seedvr2_dir": "",
    "upscale_cache_dir": "",
    "default_upscaler": "quality",
}


def _state_db_path() -> str:
    explicit = os.environ.get("GUFO_IMAGE_WEBUI_DB_PATH")
    if explicit:
        return explicit
    state_path = os.environ.get("GUFO_IMAGE_WEBUI_STATE_PATH")
    if state_path:
        base, _ = os.path.splitext(state_path)
        return f"{base}.db"
    return os.path.join(os.path.expanduser("~"), ".cache", "gufo", "image_webui_state.db")


def _results_files_dir() -> str:
    return os.path.join(os.path.dirname(_state_db_path()), "image_webui_results")


def _queue_files_dir() -> str:
    return os.path.join(os.path.dirname(_state_db_path()), "image_webui_queue_files")


def _open_state_db() -> sqlite3.Connection:
    db_path = _state_db_path()
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS queue_items (pos INTEGER NOT NULL, id TEXT PRIMARY KEY, payload_json TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS completed_results (pos INTEGER NOT NULL, id TEXT PRIMARY KEY, payload_json TEXT NOT NULL)"
    )
    return conn


def _save_persistent_state_locked() -> None:
    try:
        conn = _open_state_db()
        try:
            with conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    [
                        ("queue_seq", str(_QUEUE_SEQ)),
                        ("results_seq", str(_RESULTS_SEQ)),
                        ("last_message", str(_QUEUE_LAST_MESSAGE)),
                        ("last_error", "1" if _QUEUE_LAST_ERROR else "0"),
                    ],
                )
                conn.execute("DELETE FROM queue_items")
                conn.executemany(
                    "INSERT INTO queue_items (pos, id, payload_json) VALUES (?, ?, ?)",
                    [
                        (idx, str(item.get("id") or f"q_{idx}"), json.dumps(item))
                        for idx, item in enumerate(_SHARED_QUEUE)
                        if isinstance(item, dict)
                    ],
                )
                conn.execute("DELETE FROM completed_results")
                conn.executemany(
                    "INSERT INTO completed_results (pos, id, payload_json) VALUES (?, ?, ?)",
                    [
                        (idx, str(res.get("id") or f"img_{idx}"), json.dumps(res))
                        for idx, res in enumerate(_SHARED_RESULTS)
                        if isinstance(res, dict)
                    ],
                )
        finally:
            conn.close()
    except Exception:
        pass


def _load_persistent_state() -> None:
    global _QUEUE_SEQ, _RESULTS_SEQ, _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR, _QUEUE_ACTIVE
    meta: dict[str, str] = {}
    loaded_q: list[dict] = []
    loaded_res: list[dict] = []
    try:
        conn = _open_state_db()
        try:
            for k, v in conn.execute("SELECT key, value FROM meta"):
                meta[str(k)] = str(v)
            for (raw,) in conn.execute("SELECT payload_json FROM queue_items ORDER BY pos ASC"):
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and "id" in obj:
                        loaded_q.append(obj)
                except Exception:
                    pass
            for (raw,) in conn.execute("SELECT payload_json FROM completed_results ORDER BY pos ASC"):
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and "id" in obj:
                        loaded_res.append(obj)
                except Exception:
                    pass
        finally:
            conn.close()
    except Exception:
        return

    with _SHARED_QUEUE_LOCK:
        _QUEUE_SEQ = max(_QUEUE_SEQ, int(meta.get("queue_seq", "1") or 1))
        _RESULTS_SEQ = max(_RESULTS_SEQ, int(meta.get("results_seq", "1") or 1))
        _QUEUE_LAST_MESSAGE = str(meta.get("last_message", "") or "")
        _QUEUE_LAST_ERROR = meta.get("last_error", "0") == "1"

        restored_q: list[dict] = []
        restored_pending = 0
        for item in loaded_q:
            if item.get("status") in ("running", "queued"):
                if item.get("status") == "running":
                    item["status"] = "queued"
                    item["progress"] = 0
                    item["started_at"] = 0
                    item["status_text"] = "Queued (restored)"
                restored_pending += 1
            item["cancelled"] = False
            restored_q.append(item)
        _SHARED_QUEUE[:] = restored_q
        _SHARED_RESULTS[:] = loaded_res
        if restored_pending > 0:
            _QUEUE_ACTIVE = False
            _QUEUE_LAST_MESSAGE = (
                f"Queue paused ({restored_pending} restored job{'s' if restored_pending != 1 else ''}). "
                "Click Resume Queue to run."
            )
            _QUEUE_LAST_ERROR = False
        else:
            _QUEUE_ACTIVE = True


def _cleanup_queue_item_files(item: dict) -> None:
    temp_dir = str(item.get("temp_dir") or "")
    if temp_dir and os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)


def _cleanup_result_files(res: dict) -> None:
    fp = str(res.get("file_path") or "")
    if fp and os.path.isfile(fp):
        try:
            os.remove(fp)
        except OSError:
            pass
    inputs_dir = str(res.get("inputs_dir") or "")
    if inputs_dir and os.path.isdir(inputs_dir):
        shutil.rmtree(inputs_dir, ignore_errors=True)
    for inp in res.get("input_files") or []:
        if isinstance(inp, dict):
            ip = str(inp.get("path") or "")
            if ip and os.path.isfile(ip):
                try:
                    os.remove(ip)
                except OSError:
                    pass


def _normalize_loras(raw_loras) -> list[dict] | None:
    if raw_loras is None:
        return None
    if isinstance(raw_loras, str):
        txt = raw_loras.strip()
        if not txt:
            return None
        raw_loras = json.loads(txt)
    if not isinstance(raw_loras, list):
        raise ValueError("loras must be a list")
    out: list[dict] = []
    for entry in raw_loras:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        scale_raw = entry.get("scale", 0.8)
        scale = float(scale_raw) if scale_raw is not None and str(scale_raw).strip() != "" else 0.8
        if not math.isfinite(scale):
            scale = 0.8
        out.append({"name": name, "scale": scale})
    return out


def _public_queue_item(item: dict) -> dict:
    return {
        "id": item.get("id", ""),
        "tab": item.get("tab", "generate"),
        "prompt": item.get("prompt", ""),
        "negative_prompt": item.get("negative_prompt", ""),
        "model": item.get("model", ""),
        "size": item.get("size", ""),
        "steps": item.get("steps"),
        "guidance_scale": item.get("guidance_scale", 1.0),
        "strength": item.get("strength", 1.0),
        "count": item.get("count", 1),
        "seed": item.get("seed"),
        "background": item.get("background", "auto"),
        "loras": item.get("loras"),
        "post_upscale_scale": item.get("post_upscale_scale", "none"),
        "post_upscale_mode": item.get("post_upscale_mode", "quality"),
        "upscale_mode": item.get("upscale_mode", "quality"),
        "upscale_target": item.get("upscale_target", "2x"),
        "source_result_id": item.get("source_result_id", ""),
        "source_name": item.get("source_name", ""),
        "has_init_image": bool(item.get("init_file")),
        "ref_count": len(item.get("ref_files") or []),
        "status": item.get("status", "queued"),
        "progress": item.get("progress", 0),
        "status_text": item.get("status_text", ""),
        "started_at": item.get("started_at", 0),
        "est_total_sec": item.get("est_total_sec", 0),
        "error": item.get("error", ""),
        "cancelled": bool(item.get("cancelled")),
        "created_at": item.get("created_at", 0),
    }


def _public_result_entry(res: dict) -> dict:
    pub_inputs = []
    res_id = str(res.get("id", ""))
    res_id_enc = urllib.parse.quote(res_id, safe="")
    for idx, inp in enumerate(res.get("input_files") or []):
        if not isinstance(inp, dict):
            continue
        p = str(inp.get("path") or "")
        if p and os.path.isfile(p):
            pub_inputs.append({
                "index": idx,
                "kind": str(inp.get("kind") or "ref"),
                "name": str(inp.get("name") or f"input_{idx}.png"),
                "url": f"/api/results/{res_id_enc}/files/{idx}",
            })
    return {
        "id": res_id,
        "prompt": res.get("prompt", ""),
        "negative_prompt": res.get("negative_prompt", ""),
        "meta": res.get("meta", ""),
        "mode": res.get("mode", "generate"),
        "model": res.get("model", ""),
        "requested_size": res.get("requested_size", ""),
        "size": res.get("size", ""),
        "width": res.get("width", 0),
        "height": res.get("height", 0),
        "steps": res.get("steps"),
        "guidance_scale": res.get("guidance_scale", 1.0),
        "strength": res.get("strength", 1.0),
        "count": res.get("count", 1),
        "seed": res.get("seed"),
        "background": res.get("background", "auto"),
        "loras": res.get("loras"),
        "post_upscale_scale": res.get("post_upscale_scale", "none"),
        "post_upscale_mode": res.get("post_upscale_mode", "quality"),
        "upscale_mode": res.get("upscale_mode", ""),
        "upscale_target": res.get("upscale_target", ""),
        "source_result_id": res.get("source_result_id", ""),
        "source_name": res.get("source_name", ""),
        "input_files": pub_inputs,
        "elapsed_sec": res.get("elapsed_sec", 0.0),
        "created_at": res.get("created_at", 0.0),
        "image_url": res.get("image_url", ""),
        "filename": res.get("filename", "gufo-image.png"),
    }


def _public_queue_snapshot() -> dict:
    with _SHARED_QUEUE_LOCK:
        return {
            "queue": [_public_queue_item(item) for item in _SHARED_QUEUE],
            "results": [_public_result_entry(r) for r in _SHARED_RESULTS],
            "queue_active": _QUEUE_ACTIVE,
            "last_message": _QUEUE_LAST_MESSAGE,
            "last_error": _QUEUE_LAST_ERROR,
        }


def _start_queue() -> dict:
    global _QUEUE_ACTIVE, _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR
    with _SHARED_QUEUE_LOCK:
        _QUEUE_ACTIVE = True
        _QUEUE_LAST_MESSAGE = "Queue resumed."
        _QUEUE_LAST_ERROR = False
        _QUEUE_COND.notify_all()
    return _public_queue_snapshot()


def _pause_queue() -> dict:
    global _QUEUE_ACTIVE, _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR
    with _SHARED_QUEUE_LOCK:
        _QUEUE_ACTIVE = False
        _QUEUE_LAST_MESSAGE = "Queue paused."
        _QUEUE_LAST_ERROR = False
        _QUEUE_COND.notify_all()
    return _public_queue_snapshot()


def _move_queue_item(item_id: str, direction: str) -> bool:
    with _SHARED_QUEUE_LOCK:
        queued_indices = [i for i, q in enumerate(_SHARED_QUEUE) if q.get("status") == "queued"]
        idx = next((i for i, q in enumerate(_SHARED_QUEUE) if q.get("id") == item_id), -1)
        if idx not in queued_indices:
            return False
        q_pos = queued_indices.index(idx)
        if direction == "up" and q_pos > 0:
            other = queued_indices[q_pos - 1]
            _SHARED_QUEUE[other], _SHARED_QUEUE[idx] = _SHARED_QUEUE[idx], _SHARED_QUEUE[other]
            _save_persistent_state_locked()
            return True
        if direction == "down" and q_pos < len(queued_indices) - 1:
            other = queued_indices[q_pos + 1]
            _SHARED_QUEUE[other], _SHARED_QUEUE[idx] = _SHARED_QUEUE[idx], _SHARED_QUEUE[other]
            _save_persistent_state_locked()
            return True
        return False


def _save_result_png_bytes(
    img_bytes: bytes,
    *,
    prompt: str,
    meta: str,
    mode: str,
    model: str = "",
    width: int = 0,
    height: int = 0,
    steps: int | None = None,
    guidance_scale: float = 1.0,
    seed: int | None = None,
    elapsed_sec: float = 0.0,
    negative_prompt: str = "",
    requested_size: str = "",
    strength: float = 1.0,
    count: int = 1,
    background: str = "auto",
    loras: list[dict] | None = None,
    post_upscale_scale: str = "none",
    post_upscale_mode: str = "quality",
    upscale_mode: str = "",
    upscale_target: str = "",
    source_result_id: str = "",
    source_name: str = "",
    input_files: list[tuple[str, str, str]] | None = None,
) -> dict:
    global _RESULTS_SEQ
    if width <= 0 or height <= 0:
        try:
            width, height = _image_dims_from_bytes(img_bytes)
        except Exception:
            width, height = 0, 0

    results_dir = _results_files_dir()
    os.makedirs(results_dir, exist_ok=True)
    with _SHARED_QUEUE_LOCK:
        seq = _RESULTS_SEQ
        _RESULTS_SEQ += 1
        res_id = f"img_{seq}_{uuid.uuid4().hex[:6]}"
        file_path = os.path.join(results_dir, f"{res_id}.png")
        with open(file_path, "wb") as f:
            f.write(img_bytes)
        saved_inputs: list[dict] = []
        inputs_dir = ""
        if input_files:
            candidate_inputs = [
                (str(kind), str(orig_name), str(src_path))
                for kind, orig_name, src_path in input_files
                if src_path and os.path.isfile(src_path)
            ]
            if candidate_inputs:
                inputs_dir = os.path.join(results_dir, f"{res_id}_inputs")
                os.makedirs(inputs_dir, exist_ok=True)
                for idx, (kind, orig_name, src_path) in enumerate(candidate_inputs):
                    safe_fn = os.path.basename(orig_name or f"{kind}_{idx}.png") or f"{kind}_{idx}.png"
                    dest_path = os.path.join(inputs_dir, f"{idx}_{safe_fn}")
                    shutil.copy2(src_path, dest_path)
                    saved_inputs.append({
                        "kind": kind,
                        "name": safe_fn,
                        "path": dest_path,
                    })
        entry = {
            "id": res_id,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "meta": meta,
            "mode": mode,
            "model": model,
            "requested_size": requested_size,
            "size": f"{width}x{height}" if (width > 0 and height > 0) else "",
            "width": width,
            "height": height,
            "steps": steps,
            "guidance_scale": guidance_scale,
            "strength": strength,
            "count": count,
            "seed": seed,
            "background": background,
            "loras": _normalize_loras(loras) if loras is not None else None,
            "post_upscale_scale": post_upscale_scale,
            "post_upscale_mode": post_upscale_mode,
            "upscale_mode": upscale_mode,
            "upscale_target": upscale_target,
            "source_result_id": source_result_id,
            "source_name": source_name,
            "inputs_dir": inputs_dir,
            "input_files": saved_inputs,
            "elapsed_sec": round(float(elapsed_sec), 2),
            "created_at": time.time(),
            "file_path": file_path,
            "image_url": f"/api/results/{res_id}/content",
            "filename": f"gufo-{res_id}.png",
        }
        _SHARED_RESULTS.insert(0, entry)
        _save_persistent_state_locked()
        return entry


def _format_duration_py(sec: float) -> str:
    s = max(0.0, float(sec))
    if s < 60.0:
        return f"{s:.1f}s"
    m = int(s // 60)
    rem = int(s % 60)
    return f"{m}m {rem:02d}s"


def _parse_upscale_target_choice(target_val: str) -> tuple[int, int, str]:
    tv = (target_val or "2x").strip().lower()
    if tv == "2k":
        return 2, 2048, "2K"
    if tv == "4k":
        return 4, 3840, "4K"
    m = re.match(r"^(\d+)", tv)
    scale = int(m.group(1)) if m else 2
    scale = max(1, min(4, scale))
    return scale, 0, f"{scale}x"


def _file_to_data_url(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else ("image/webp" if ext == ".webp" else "image/png")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _post_backend_request(
    backend_url: str,
    path: str,
    body: bytes,
    content_type: str,
    timeout_sec: float = 3600.0,
) -> dict:
    parsed = urllib.parse.urlsplit(backend_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn = http.client.HTTPConnection(host, port, timeout=timeout_sec)
    try:
        headers = {
            "Content-Type": content_type,
            "Content-Length": str(len(body)),
            "Connection": "close",
        }
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
    except OSError as exc:
        raise RuntimeError(f"Backend unreachable: {exc}") from exc
    finally:
        conn.close()

    try:
        data = json.loads(raw.decode("utf-8")) if raw else {}
    except Exception:
        data = {}

    if resp.status < 200 or resp.status >= 300:
        msg = (
            (data.get("error") or {}).get("message")
            if isinstance(data, dict) and isinstance(data.get("error"), dict)
            else None
        ) or (data.get("error") if isinstance(data, dict) else None) or f"HTTP {resp.status}"
        raise RuntimeError(str(msg))
    return data if isinstance(data, dict) else {}


def _resolve_queue_source_bytes(item: dict) -> bytes:
    src_file = str(item.get("source_file") or "")
    if src_file and os.path.isfile(src_file):
        with open(src_file, "rb") as f:
            return f.read()
    src_res_id = str(item.get("source_result_id") or "")
    if src_res_id:
        with _SHARED_QUEUE_LOCK:
            res = next((r for r in _SHARED_RESULTS if r.get("id") == src_res_id), None)
            fp = str(res.get("file_path") or "") if res else ""
        if fp and os.path.isfile(fp):
            with open(fp, "rb") as f:
                return f.read()
        raise RuntimeError("Source image from history is no longer available on disk.")
    raise RuntimeError("Missing source image for upscale.")


def _run_queue_upscale_bytes(
    img_bytes: bytes,
    up_mode: str,
    target_val: str,
    seed: int | None,
    cfg: dict[str, str],
    progress_cb=None,
    backend_cb=None,
    is_cancelled=None,
) -> tuple[bytes, int, int, int, int, str]:
    scale, target_long_edge, _ = _parse_upscale_target_choice(target_val)
    with _UPSCALE_RUN_LOCK:
        if is_cancelled and is_cancelled():
            raise RuntimeError("Upscale cancelled")
        if up_mode in ("seedvr2-3b", "seedvr2-7b"):
            return _upscale_image_seedvr2(
                img_bytes,
                mode=up_mode,
                scale=scale,
                target_long_edge=target_long_edge,
                req_out_w=0,
                req_out_h=0,
                gufo_exe=cfg.get("gufo_exe", ""),
                seedvr2_dir=cfg.get("seedvr2_dir", ""),
                seed=seed,
                progress_cb=progress_cb,
                backend_cb=backend_cb,
                is_cancelled=is_cancelled,
            )
        return _upscale_image_onnx(
            img_bytes,
            mode=up_mode,
            scale=scale,
            target_long_edge=target_long_edge,
            req_out_w=0,
            req_out_h=0,
            cache_dir=_resolve_upscale_cache_dir(cfg.get("upscale_cache_dir", "")),
            progress_cb=progress_cb,
            backend_cb=backend_cb,
            is_cancelled=is_cancelled,
        )


def _execute_queue_item(item: dict, cfg: dict[str, str]) -> None:
    global _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR
    item_id = item["id"]
    tab = item.get("tab", "generate")
    backend_url = cfg.get("backend_url") or "http://127.0.0.1:8081"
    t0 = time.monotonic()

    def _is_cancelled() -> bool:
        with _SHARED_QUEUE_LOCK:
            cur = next((q for q in _SHARED_QUEUE if q.get("id") == item_id), None)
            return bool(cur and cur.get("cancelled"))

    def _set_progress(pct: int, status_text: str | None = None) -> None:
        with _SHARED_QUEUE_LOCK:
            cur = next((q for q in _SHARED_QUEUE if q.get("id") == item_id), None)
            if cur and not cur.get("cancelled"):
                cur["progress"] = max(0, min(100, int(pct)))
                if status_text is not None:
                    cur["status_text"] = status_text

    try:
        if tab == "upscale":
            img_bytes = _resolve_queue_source_bytes(item)
            up_mode = str(item.get("upscale_mode") or "quality")
            target_val = str(item.get("upscale_target") or "2x")
            _, _, label = _parse_upscale_target_choice(target_val)
            seed = item.get("seed")
            backend_name = [up_mode]

            def _on_backend(lbl: str) -> None:
                backend_name[0] = lbl
                _set_progress(item.get("progress", 5), f"Upscaling with {lbl}...")

            def _on_prog(pct: int) -> None:
                _set_progress(pct, f"Upscaling with {backend_name[0]}... {pct}%")

            _set_progress(5, f"Upscaling with {up_mode}...")
            out_bytes, in_w, in_h, out_w, out_h, backend_label = _run_queue_upscale_bytes(
                img_bytes,
                up_mode=up_mode,
                target_val=target_val,
                seed=seed,
                cfg=cfg,
                progress_cb=_on_prog,
                backend_cb=_on_backend,
                is_cancelled=_is_cancelled,
            )
            if _is_cancelled():
                raise RuntimeError("Job cancelled")
            elapsed = time.monotonic() - t0
            dt = _format_duration_py(elapsed)
            prompt_text = str(item.get("prompt") or f"Upscale {label}")
            src_inputs: list[tuple[str, str, str]] = []
            src_file = str(item.get("source_file") or "")
            if src_file and os.path.isfile(src_file):
                src_inputs.append(("source", str(item.get("source_name") or os.path.basename(src_file) or "source.png"), src_file))
            _save_result_png_bytes(
                out_bytes,
                prompt=prompt_text,
                meta=f"{backend_label} | {out_w}x{out_h} | {dt}",
                mode="upscale",
                model=backend_label,
                width=out_w,
                height=out_h,
                seed=seed,
                elapsed_sec=elapsed,
                upscale_mode=up_mode,
                upscale_target=target_val,
                source_result_id=str(item.get("source_result_id") or ""),
                source_name=str(item.get("source_name") or ""),
                input_files=src_inputs,
            )
            done_msg = f"Upscaled to {out_w}x{out_h} in {dt}."

        elif tab == "diffusion-upscale":
            img_bytes = _resolve_queue_source_bytes(item)
            b64_src = base64.b64encode(img_bytes).decode("ascii")
            model = str(item.get("model") or "qwen-image-2.1-turbo")
            target_size = str(item.get("size") or "2048x2048")
            prompt_text = str(item.get("prompt") or "high resolution detailed image")
            steps = item.get("steps")
            guidance = float(item.get("guidance_scale", 1.0))
            strength = float(item.get("strength", 0.35))
            seed = item.get("seed")
            neg = str(item.get("negative_prompt") or "")
            bg = str(item.get("background") or "auto")
            loras = item.get("loras")

            payload: dict = {
                "model": model,
                "prompt": prompt_text,
                "size": target_size,
                "n": 1,
                "background": bg,
                "guidance_scale": guidance,
                "image": f"data:image/png;base64,{b64_src}",
                "strength": strength,
            }
            if steps is not None:
                payload["steps"] = int(steps)
            if seed is not None:
                payload["seed"] = int(seed)
            if neg:
                payload["negative_prompt"] = neg
            if loras is not None:
                payload["loras"] = loras

            _set_progress(10, f"Diffusion upscaling to {target_size}...")
            data = _post_backend_request(
                backend_url,
                "/v1/images/generations",
                json.dumps(payload).encode("utf-8"),
                "application/json",
            )
            if _is_cancelled():
                raise RuntimeError("Job cancelled")
            elapsed = time.monotonic() - t0
            dt = _format_duration_py(elapsed)
            items = data.get("data") or []
            src_inputs_diff: list[tuple[str, str, str]] = []
            src_file_diff = str(item.get("source_file") or "")
            if src_file_diff and os.path.isfile(src_file_diff):
                src_inputs_diff.append(("source", str(item.get("source_name") or os.path.basename(src_file_diff) or "source.png"), src_file_diff))
            saved_count = 0
            for res_item in items:
                b64_out = res_item.get("b64_json") if isinstance(res_item, dict) else None
                if not b64_out:
                    continue
                out_bytes = base64.b64decode(b64_out)
                _save_result_png_bytes(
                    out_bytes,
                    prompt=prompt_text,
                    meta=f"diffusion upscale | {target_size} | {dt}",
                    mode="diffusion",
                    model=model,
                    steps=steps,
                    guidance_scale=guidance,
                    seed=seed,
                    elapsed_sec=elapsed,
                    negative_prompt=neg,
                    requested_size=target_size,
                    strength=strength,
                    count=1,
                    background=bg,
                    loras=loras,
                    upscale_mode="diffusion",
                    upscale_target=str(item.get("upscale_target") or "2x"),
                    source_result_id=str(item.get("source_result_id") or ""),
                    source_name=str(item.get("source_name") or ""),
                    input_files=src_inputs_diff,
                )
                saved_count += 1
            if saved_count == 0:
                raise RuntimeError("Backend returned no image data.")
            done_msg = f"Upscaled to {target_size} in {dt}."

        else:
            model = str(item.get("model") or "qwen-image-2.1-turbo")
            prompt_text = str(item.get("prompt") or "")
            size = str(item.get("size") or "1024x1024")
            count = max(1, int(item.get("count", 1) or 1))
            steps = item.get("steps")
            guidance = float(item.get("guidance_scale", 1.0))
            strength = float(item.get("strength", 1.0))
            seed = item.get("seed")
            neg = str(item.get("negative_prompt") or "")
            bg = str(item.get("background") or "auto")
            loras = item.get("loras")
            post_scale = str(item.get("post_upscale_scale") or "none")
            post_mode = str(item.get("post_upscale_mode") or "quality")
            saved_input_files: list[tuple[str, str, str]] = []

            if tab == "edit":
                _set_progress(10, "Running image edit...")
                fields: dict[str, str] = {
                    "model": model,
                    "prompt": prompt_text,
                    "size": size,
                    "n": str(count),
                    "background": bg,
                    "guidance_scale": str(guidance),
                    "strength": str(strength),
                }
                if steps is not None:
                    fields["steps"] = str(int(steps))
                if seed is not None:
                    fields["seed"] = str(int(seed))
                if neg:
                    fields["negative_prompt"] = neg
                if loras is not None:
                    fields["loras"] = json.dumps(loras)
                ref_files = [
                    (f[0], f[1], f[2])
                    for f in (item.get("ref_files") or [])
                    if len(f) >= 3 and os.path.isfile(f[2])
                ]
                if not ref_files:
                    raise RuntimeError("Reference images missing for edit job.")
                saved_input_files = [("ref", orig_fn, disk_path) for _field, orig_fn, disk_path in ref_files]
                ctype, body = _multipart_encode(fields, ref_files)
                data = _post_backend_request(backend_url, "/v1/images/edits", body, ctype)
            else:
                _set_progress(10, "Generating image...")
                payload = {
                    "model": model,
                    "prompt": prompt_text,
                    "size": size,
                    "n": count,
                    "background": bg,
                    "guidance_scale": guidance,
                }
                if steps is not None:
                    payload["steps"] = int(steps)
                if seed is not None:
                    payload["seed"] = int(seed)
                if neg:
                    payload["negative_prompt"] = neg
                if loras is not None:
                    payload["loras"] = loras
                init_file = str(item.get("init_file") or "")
                if init_file and os.path.isfile(init_file):
                    payload["image"] = _file_to_data_url(init_file)
                    payload["strength"] = strength
                    init_name = str(item.get("init_name") or os.path.basename(init_file) or "init.png")
                    saved_input_files = [("init", init_name, init_file)]
                data = _post_backend_request(
                    backend_url,
                    "/v1/images/generations",
                    json.dumps(payload).encode("utf-8"),
                    "application/json",
                )

            if _is_cancelled():
                raise RuntimeError("Job cancelled")

            elapsed = time.monotonic() - t0
            dt = _format_duration_py(elapsed)
            items = data.get("data") or []
            generated_bytes_list: list[bytes] = []
            saved_base_entries: list[dict] = []
            for idx_out, res_item in enumerate(items):
                b64_out = res_item.get("b64_json") if isinstance(res_item, dict) else None
                if not b64_out:
                    continue
                out_bytes = base64.b64decode(b64_out)
                generated_bytes_list.append(out_bytes)
                item_seed = ((int(seed) + idx_out) & ((1 << 53) - 1)) if seed is not None else None
                item_meta = f"{tab} | {size} | {dt}" + (f" | seed {item_seed}" if item_seed is not None else "")
                saved_entry = _save_result_png_bytes(
                    out_bytes,
                    prompt=prompt_text,
                    meta=item_meta,
                    mode=tab,
                    model=model,
                    steps=steps,
                    guidance_scale=guidance,
                    seed=item_seed,
                    elapsed_sec=elapsed,
                    negative_prompt=neg,
                    requested_size=size,
                    strength=strength,
                    count=count,
                    background=bg,
                    loras=loras,
                    post_upscale_scale=post_scale,
                    post_upscale_mode=post_mode,
                    input_files=saved_input_files,
                )
                saved_base_entries.append(saved_entry)
            if not generated_bytes_list:
                raise RuntimeError("Backend returned no image data.")

            if post_scale != "none":
                total_post = len(generated_bytes_list)
                for idx, gen_bytes in enumerate(generated_bytes_list):
                    if _is_cancelled():
                        raise RuntimeError("Job cancelled")
                    up_t0 = time.monotonic()

                    def _post_prog(pct: int, i=idx) -> None:
                        overall = int(((i + (pct / 100.0)) / max(1, total_post)) * 100)
                        _set_progress(overall, f"Post-upscaling {i + 1}/{total_post} ({post_scale}x)... {pct}%")

                    _set_progress(int((idx / max(1, total_post)) * 100), f"Post-upscaling {idx + 1}/{total_post} ({post_scale}x)...")
                    base_entry = saved_base_entries[idx]
                    item_seed = base_entry.get("seed")
                    up_bytes, _, _, out_w, out_h, backend_label = _run_queue_upscale_bytes(
                        gen_bytes,
                        up_mode=post_mode,
                        target_val=f"{post_scale}x",
                        seed=item_seed,
                        cfg=cfg,
                        progress_cb=_post_prog,
                        is_cancelled=_is_cancelled,
                    )
                    if _is_cancelled():
                        raise RuntimeError("Job cancelled")
                    up_dt = _format_duration_py(time.monotonic() - up_t0)
                    _save_result_png_bytes(
                        up_bytes,
                        prompt=f"{prompt_text} (upscale {post_scale}x)",
                        meta=f"{backend_label} | {out_w}x{out_h} | {up_dt}",
                        mode="upscale",
                        model=backend_label,
                        width=out_w,
                        height=out_h,
                        seed=item_seed,
                        elapsed_sec=time.monotonic() - up_t0,
                        upscale_mode=post_mode,
                        upscale_target=f"{post_scale}x",
                        source_result_id=str(base_entry.get("id") or ""),
                    )
                done_msg = f"Done + upscaled {post_scale}x ({len(generated_bytes_list)} image{'' if len(generated_bytes_list) == 1 else 's'})."
            else:
                done_msg = f"Done in {dt} ({len(generated_bytes_list)} image{'' if len(generated_bytes_list) == 1 else 's'})."

        with _SHARED_QUEUE_LOCK:
            _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q.get("id") != item_id]
            _cleanup_queue_item_files(item)
            _QUEUE_LAST_MESSAGE = done_msg
            _QUEUE_LAST_ERROR = False
            _save_persistent_state_locked()

    except Exception as exc:
        with _SHARED_QUEUE_LOCK:
            cur = next((q for q in _SHARED_QUEUE if q.get("id") == item_id), None)
            was_cancelled = bool(cur and cur.get("cancelled")) or "cancelled" in str(exc).lower()
            if was_cancelled:
                _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q.get("id") != item_id]
                _cleanup_queue_item_files(item)
                _QUEUE_LAST_MESSAGE = "Job cancelled."
                _QUEUE_LAST_ERROR = False
            elif cur is not None:
                cur["status"] = "failed"
                cur["error"] = str(exc)
                cur["status_text"] = f"Error: {exc}"
                _QUEUE_LAST_MESSAGE = f"Error: {exc}"
                _QUEUE_LAST_ERROR = True
            _save_persistent_state_locked()


def _queue_worker_loop() -> None:
    while True:
        with _SHARED_QUEUE_LOCK:
            while True:
                next_item = (
                    next((q for q in _SHARED_QUEUE if q.get("status") == "queued"), None)
                    if _QUEUE_ACTIVE
                    else None
                )
                if next_item is not None:
                    next_item["status"] = "running"
                    next_item["error"] = ""
                    next_item["progress"] = 0
                    next_item["started_at"] = time.time() * 1000.0
                    next_item["status_text"] = "Starting..."
                    cfg = dict(_QUEUE_RUNTIME_CFG)
                    _save_persistent_state_locked()
                    break
                _QUEUE_COND.wait(timeout=1.0)
        _execute_queue_item(next_item, cfg)


def _ensure_queue_worker(
    backend_url: str,
    gufo_exe: str,
    seedvr2_dir: str,
    upscale_cache_dir: str,
    default_upscaler: str,
) -> None:
    global _QUEUE_WORKER_STARTED
    with _SHARED_QUEUE_LOCK:
        _QUEUE_RUNTIME_CFG["backend_url"] = backend_url
        _QUEUE_RUNTIME_CFG["gufo_exe"] = gufo_exe
        _QUEUE_RUNTIME_CFG["seedvr2_dir"] = seedvr2_dir
        _QUEUE_RUNTIME_CFG["upscale_cache_dir"] = upscale_cache_dir
        _QUEUE_RUNTIME_CFG["default_upscaler"] = default_upscaler
        if _QUEUE_WORKER_STARTED:
            return
    _load_persistent_state()
    with _SHARED_QUEUE_LOCK:
        if _QUEUE_WORKER_STARTED:
            return
        _QUEUE_WORKER_STARTED = True
    t = threading.Thread(target=_queue_worker_loop, daemon=True)
    t.start()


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
    _ensure_queue_worker(
        backend_url=backend_url,
        gufo_exe=gufo_exe,
        seedvr2_dir=seedvr2_dir,
        upscale_cache_dir=upscale_cache_dir,
        default_upscaler=default_upscaler,
    )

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

        def _handle_queue_post(self) -> None:
            global _QUEUE_SEQ
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                self._send_json(400, {"error": {"message": "Empty request body"}})
                return
            if length > 128 * 1024 * 1024:
                self._send_json(413, {"error": {"message": "Queue request exceeds 128 MB limit"}})
                return

            body = self.rfile.read(length)
            content_type = self.headers.get("Content-Type", "")
            temp_dir = ""
            init_file = ""
            init_name = ""
            source_file = ""
            source_name = ""
            ref_files: list[tuple[str, str, str]] = []

            try:
                if content_type.lower().startswith("multipart/form-data"):
                    fields, file_items = _parse_multipart_items(content_type, body)
                    tab = str(fields.get("tab") or "generate").strip().lower()
                    if file_items:
                        os.makedirs(_queue_files_dir(), exist_ok=True)
                        temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
                        os.makedirs(temp_dir, exist_ok=True)
                    for idx, (fname_field, orig_name, payload_bytes) in enumerate(file_items):
                        if not payload_bytes:
                            continue
                        safe_fn = os.path.basename(orig_name or f"{fname_field}.png") or f"{fname_field}.png"
                        dest = os.path.join(temp_dir, f"{idx}_{safe_fn}")
                        with open(dest, "wb") as f:
                            f.write(payload_bytes)
                        if fname_field in ("image[]", "ref_image"):
                            ref_files.append(("image[]", safe_fn, dest))
                        elif fname_field == "init_image":
                            init_file = dest
                            init_name = safe_fn
                        elif fname_field in ("source_image", "image"):
                            source_file = dest
                            source_name = safe_fn
                    if not source_file and fields.get("source_image_data"):
                        raw_img = _decode_base64_image(fields["source_image_data"])
                        os.makedirs(_queue_files_dir(), exist_ok=True)
                        if not temp_dir:
                            temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
                            os.makedirs(temp_dir, exist_ok=True)
                        source_file = os.path.join(temp_dir, "source.png")
                        with open(source_file, "wb") as f:
                            f.write(raw_img)
                        source_name = "source.png"
                    loras_raw = fields.get("loras", "")
                    loras = _normalize_loras(loras_raw)
                else:
                    req = json.loads(body.decode("utf-8") or "{}")
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    fields = {k: str(v) for k, v in req.items() if v is not None and k not in ("loras", "image")}
                    tab = str(req.get("tab") or "generate").strip().lower()
                    loras = _normalize_loras(req.get("loras"))
                    raw_data_url = str(req.get("image") or "")
                    if raw_data_url:
                        raw_img = _decode_base64_image(raw_data_url)
                        os.makedirs(_queue_files_dir(), exist_ok=True)
                        temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
                        os.makedirs(temp_dir, exist_ok=True)
                        dest = os.path.join(temp_dir, "input.png")
                        with open(dest, "wb") as f:
                            f.write(raw_img)
                        if tab in ("upscale", "diffusion-upscale"):
                            source_file = dest
                            source_name = str(req.get("source_name") or "input.png")
                        else:
                            init_file = dest
                            init_name = str(req.get("init_name") or "init.png")

                if tab not in ("generate", "edit", "upscale", "diffusion-upscale"):
                    raise ValueError(f"Unsupported queue tab '{tab}'")

                prompt = str(fields.get("prompt") or "").strip()
                source_result_id = str(fields.get("source_result_id") or "").strip()
                if tab in ("generate", "edit") and not prompt:
                    raise ValueError("Prompt is required.")
                if tab == "diffusion-upscale" and not prompt:
                    prompt = "high resolution detailed image"
                if tab == "edit" and not ref_files:
                    raise ValueError("Add at least one reference image to edit.")
                if tab in ("upscale", "diffusion-upscale") and not source_file and not source_result_id:
                    raise ValueError("Select a source image to upscale.")

                upscale_mode = str(fields.get("upscale_mode") or default_upscaler or "quality").strip().lower()
                if tab == "upscale" and upscale_mode not in ("quality", "fast", "seedvr2-3b", "seedvr2-7b"):
                    raise ValueError(f"Unsupported upscale mode '{upscale_mode}'")
                upscale_target = str(fields.get("upscale_target") or "2x").strip().lower()
                if not prompt and tab == "upscale":
                    _, _, label = _parse_upscale_target_choice(upscale_target)
                    prompt = source_name or f"Upscale {label}"

                steps_raw = str(fields.get("steps") or "").strip()
                steps = int(steps_raw) if steps_raw else None
                seed_raw = str(fields.get("seed") or "").strip()
                seed = int(seed_raw) if seed_raw else None
                guidance = float(fields.get("guidance_scale") or 1.0)
                strength = float(fields.get("strength") or (0.35 if tab == "diffusion-upscale" else 1.0))
                count = max(1, min(10, int(fields.get("count") or fields.get("n") or 1)))
                est_total = float(fields.get("est_total_sec") or 0.0)
                model = str(fields.get("model") or default_model or "qwen-image-2.1-turbo").strip()
                size = str(fields.get("size") or ("auto" if tab == "edit" else "1024x1024")).strip()
                neg = str(fields.get("negative_prompt") or "").strip()
                bg = str(fields.get("background") or "auto").strip()
                post_scale = str(fields.get("post_upscale_scale") or "none").strip().lower()
                if post_scale not in ("none", "2", "3", "4"):
                    post_scale = "none"
                post_mode = str(fields.get("post_upscale_mode") or "quality").strip().lower()
                if post_mode not in ("quality", "fast", "seedvr2-3b", "seedvr2-7b"):
                    post_mode = "quality"
            except ValueError as exc:
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                self._send_json(400, {"error": {"message": str(exc)}})
                return
            except Exception as exc:
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                self._send_json(400, {"error": {"message": f"Invalid queue request: {exc}"}})
                return

            with _SHARED_QUEUE_LOCK:
                qid = f"q_{_QUEUE_SEQ}"
                _QUEUE_SEQ += 1
                item = {
                    "id": qid,
                    "tab": tab,
                    "prompt": prompt,
                    "negative_prompt": neg,
                    "model": model,
                    "size": size,
                    "steps": steps,
                    "guidance_scale": guidance,
                    "strength": strength,
                    "count": count,
                    "seed": seed,
                    "background": bg,
                    "loras": loras,
                    "post_upscale_scale": post_scale,
                    "post_upscale_mode": post_mode,
                    "upscale_mode": upscale_mode,
                    "upscale_target": upscale_target,
                    "source_result_id": source_result_id,
                    "source_name": source_name,
                    "source_file": source_file,
                    "init_file": init_file,
                    "init_name": init_name,
                    "ref_files": ref_files,
                    "temp_dir": temp_dir,
                    "status": "queued",
                    "progress": 0,
                    "status_text": "Queued" if _QUEUE_ACTIVE else "Queued (paused)",
                    "started_at": 0,
                    "est_total_sec": est_total,
                    "error": "",
                    "cancelled": False,
                    "created_at": time.time(),
                }
                _SHARED_QUEUE.append(item)
                _save_persistent_state_locked()
                _QUEUE_COND.notify_all()
            self._send_json(202, {"id": qid, **_public_queue_snapshot()})

        def _handle_queue_action(self, path: str) -> None:
            rest = path[len("/api/queue/"):]
            parts = rest.split("/", 1)
            item_id = urllib.parse.unquote(parts[0])
            action = parts[1] if len(parts) > 1 else ""

            if action == "move":
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8") or "{}")
                except Exception as exc:
                    self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                    return
                _move_queue_item(item_id, str((req or {}).get("direction", "")))
                self._send_json(200, _public_queue_snapshot())
                return

            if action == "retry":
                with _SHARED_QUEUE_LOCK:
                    item = next((q for q in _SHARED_QUEUE if q.get("id") == item_id), None)
                    if item and item.get("status") == "failed":
                        item["status"] = "queued"
                        item["error"] = ""
                        item["progress"] = 0
                        item["started_at"] = 0
                        item["status_text"] = "Queued"
                        _save_persistent_state_locked()
                        _QUEUE_COND.notify_all()
                self._send_json(200, _public_queue_snapshot())
                return

            self._send_json(404, {"error": {"message": "Unknown queue action"}})

        def _handle_result_content_get(self, res_id: str, download: bool = False) -> None:
            with _SHARED_QUEUE_LOCK:
                res = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                fp = str(res.get("file_path") or "") if res else ""
                fn = str(res.get("filename") or f"gufo-{res_id}.png") if res else ""
            if not res or not fp or not os.path.isfile(fp):
                self._send_json(404, {"error": {"message": "Result image not found"}})
                return
            try:
                with open(fp, "rb") as f:
                    data = f.read()
            except OSError:
                self._send_json(404, {"error": {"message": "Result image unreadable"}})
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, max-age=86400")
            if download:
                safe_fn = re.sub(r"[^A-Za-z0-9_.-]+", "_", fn) or "gufo-image.png"
                self.send_header("Content-Disposition", f'attachment; filename="{safe_fn}"')
            self.end_headers()
            self.wfile.write(data)

        def _handle_result_input_file_get(self, res_id: str, idx_part: str) -> None:
            try:
                file_idx = int(idx_part)
            except ValueError:
                self._send_json(400, {"error": {"message": "Invalid input file index"}})
                return
            fp = ""
            orig_name = ""
            with _SHARED_QUEUE_LOCK:
                res = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                inputs = (res or {}).get("input_files") or []
                if 0 <= file_idx < len(inputs):
                    inp = inputs[file_idx]
                    if isinstance(inp, dict):
                        cand = str(inp.get("path") or "")
                        if cand and os.path.isfile(cand):
                            fp = cand
                            orig_name = str(inp.get("name") or os.path.basename(cand))
            if not fp:
                self._send_json(404, {"error": {"message": "Saved input image not found"}})
                return
            try:
                with open(fp, "rb") as f:
                    data = f.read()
            except OSError:
                self._send_json(404, {"error": {"message": "Saved input image unreadable"}})
                return
            ctype, _ = mimetypes.guess_type(orig_name or fp)
            if not ctype:
                ctype = "image/png"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, max-age=86400")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            query = urllib.parse.parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
            if path == "/" or path == "/index.html":
                self._send_html()
            elif path == "/api/queue":
                self._send_json(200, _public_queue_snapshot())
            elif path.startswith("/api/results/") and path.endswith("/content"):
                res_id = urllib.parse.unquote(path[len("/api/results/"):-len("/content")].strip("/"))
                download = query.get("download", [""])[0] == "1"
                self._handle_result_content_get(res_id, download=download)
            elif path.startswith("/api/results/") and "/files/" in path:
                rest = path[len("/api/results/"):]
                rid_part, idx_part = rest.split("/files/", 1)
                res_id = urllib.parse.unquote(rid_part)
                self._handle_result_input_file_get(res_id, urllib.parse.unquote(idx_part.strip("/")))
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
            if path == "/api/queue":
                self._handle_queue_post()
            elif path == "/api/queue/start":
                self._send_json(200, _start_queue())
            elif path == "/api/queue/pause":
                self._send_json(200, _pause_queue())
            elif path == "/api/queue/clear":
                with _SHARED_QUEUE_LOCK:
                    kept = []
                    for q in _SHARED_QUEUE:
                        if q.get("status") == "running":
                            kept.append(q)
                        else:
                            _cleanup_queue_item_files(q)
                    _SHARED_QUEUE[:] = kept
                    _save_persistent_state_locked()
                self._send_json(200, _public_queue_snapshot())
            elif path.startswith("/api/queue/"):
                self._handle_queue_action(path)
            elif path == "/api/results/clear":
                with _SHARED_QUEUE_LOCK:
                    for r in _SHARED_RESULTS:
                        _cleanup_result_files(r)
                    _SHARED_RESULTS.clear()
                    _save_persistent_state_locked()
                self._send_json(200, _public_queue_snapshot())
            elif path == "/api/upscale-image":
                self._handle_upscale_post()
            elif path.startswith("/api/upscale-image/") and path.endswith("/cancel"):
                task_id = path[len("/api/upscale-image/"):-len("/cancel")].strip("/")
                self._handle_upscale_cancel_post(task_id)
            else:
                self._proxy()

        def do_DELETE(self) -> None:
            path = self.path.split("?", 1)[0]
            if path.startswith("/api/queue/"):
                item_id = urllib.parse.unquote(path[len("/api/queue/"):].strip("/"))
                with _SHARED_QUEUE_LOCK:
                    item = next((q for q in _SHARED_QUEUE if q.get("id") == item_id), None)
                    if item:
                        if item.get("status") == "running":
                            item["cancelled"] = True
                            item["status_text"] = "Cancelling..."
                            _save_persistent_state_locked()
                        else:
                            _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q.get("id") != item_id]
                            _cleanup_queue_item_files(item)
                            _save_persistent_state_locked()
                self._send_json(200, _public_queue_snapshot())
                return
            if path.startswith("/api/results/"):
                res_id = urllib.parse.unquote(path[len("/api/results/"):].strip("/"))
                with _SHARED_QUEUE_LOCK:
                    removed = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                    if removed:
                        _cleanup_result_files(removed)
                        _SHARED_RESULTS[:] = [r for r in _SHARED_RESULTS if r.get("id") != res_id]
                        _save_persistent_state_locked()
                self._send_json(200, _public_queue_snapshot())
                return
            self._send_json(404, {"error": {"message": "Not found"}})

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
