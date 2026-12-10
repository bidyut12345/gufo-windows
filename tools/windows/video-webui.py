#!/usr/bin/env python3
"""Minimal WebUI and reverse proxy for Gufo's OpenAI-compatible Video API.

Serves a self-contained video generation UI on --port (default 8080) and
proxies /v1/*, /ready, and /health to the Gufo video server (--backend,
default http://127.0.0.1:8081). Uses only Python stdlib.
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import copy
import ctypes
import email.parser
import email.policy
import glob
import http.client
import json
import math
import mimetypes
import os
import queue
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gufo Video Studio (DEFAULT_MODEL_LABEL_PLACEHOLDER)</title>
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
.dot { width: 8px; height: 8px; border-radius: 50%; background: var(--warn); }
.dot.ok { background: var(--ok); }
.dot.err { background: var(--err); }
main {
  max-width: 1280px;
  margin: 0 auto;
  padding: 20px 24px 40px;
  display: grid;
  grid-template-columns: 420px 1fr;
  gap: 20px;
  align-items: start;
}
@media (max-width: 960px) { main { grid-template-columns: 1fr; } }
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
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
textarea { min-height: 104px; resize: vertical; }
.row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.actions { display: flex; gap: 10px; margin-top: 16px; }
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
.btn.danger { background: var(--err); flex: 0 0 auto; }
.btn.secondary {
  flex: 0 0 auto;
  background: var(--panel-2);
  color: var(--fg);
  border: 1px solid var(--border);
}
.progress-wrap {
  margin-top: 12px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  height: 10px;
  overflow: hidden;
  display: none;
}
.progress-bar {
  height: 100%;
  width: 0%;
  background: var(--accent);
  transition: width .25s;
}
.status-bar { margin-top: 10px; font-size: 13px; color: var(--muted); min-height: 20px; }
.status-bar.error { color: var(--err); }
.empty {
  text-align: center;
  padding: 64px 20px;
  color: var(--muted);
  border: 1px dashed var(--border);
  border-radius: 10px;
}
.video-list { display: flex; flex-direction: column; gap: 16px; }
.left-col, .right-col { display: flex; flex-direction: column; gap: 20px; min-width: 0; }
.queue-list { display: flex; flex-direction: column; gap: 8px; }
.queue-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 12px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.queue-item.running { border-color: var(--accent); }
.queue-item.failed { border-color: var(--err); }
.queue-main { flex: 1; min-width: 0; }
.queue-head { display: flex; align-items: center; gap: 8px; margin-bottom: 3px; }
.queue-badge {
  font-size: 11px;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 999px;
  background: var(--panel);
  border: 1px solid var(--border);
  color: var(--muted);
}
.queue-badge.running { color: var(--accent); border-color: var(--accent); }
.queue-badge.paused { color: var(--warn); border-color: var(--warn); }
.queue-badge.failed { color: var(--err); border-color: var(--err); }
.queue-prompt {
  font-size: 13px;
  font-weight: 500;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.queue-sub { font-size: 11px; color: var(--muted); }
.queue-err { font-size: 11px; color: var(--err); margin-top: 2px; }
.terminal-details { grid-column: 1 / -1; }
.terminal-details summary {
  cursor: pointer;
  font-size: 15px;
  font-weight: 700;
  list-style: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.terminal-details summary::-webkit-details-marker { display: none; }
.terminal-details summary::before {
  content: "▸";
  display: inline-block;
  margin-right: 6px;
  transition: transform .15s;
}
.terminal-details[open] summary::before { transform: rotate(90deg); }
.terminal-log {
  margin: 10px 0 0;
  padding: 10px 12px;
  background: #0b0d12;
  color: #d1d5db;
  border: 1px solid var(--border);
  border-radius: 8px;
  font: 12px/1.45 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  max-height: 280px;
  overflow-y: auto;
  white-space: pre-wrap;
  word-break: break-word;
}
.queue-item.editable .queue-main { cursor: pointer; }
.queue-item.editable .queue-main:hover .queue-prompt { color: var(--accent); }
.modal-backdrop {
  position: fixed;
  inset: 0;
  background: rgba(0, 0, 0, .6);
  display: none;
  align-items: center;
  justify-content: center;
  padding: 16px;
  z-index: 1000;
}
.modal-card {
  width: 100%;
  max-width: 520px;
  max-height: 90vh;
  overflow-y: auto;
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px;
  box-shadow: 0 20px 50px rgba(0, 0, 0, .45);
}
.video-tile {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 12px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  cursor: pointer;
}
.video-tile:hover { border-color: var(--accent); }
.video-tile-thumb {
  width: 96px;
  height: 60px;
  border-radius: 7px;
  background: #000;
  object-fit: cover;
  flex-shrink: 0;
}
.video-tile-dev {
  width: 96px;
  height: 60px;
  border-radius: 7px;
  background: var(--panel);
  border: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 11px;
  font-weight: 700;
  color: var(--muted);
  flex-shrink: 0;
}
.video-tile-info { flex: 1; min-width: 0; }
.video-tile .video-prompt {
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.detail-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px 12px;
  margin-top: 12px;
  padding: 10px 12px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  font-size: 12px;
}
.detail-label { color: var(--muted); font-size: 11px; font-weight: 600; }
.detail-media-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
  gap: 10px;
}
.detail-media-card {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.detail-media-role {
  font-size: 11px;
  font-weight: 700;
  color: var(--accent);
}
.detail-media-thumb {
  width: 100%;
  height: 110px;
  object-fit: contain;
  background: #0b0d12;
  border-radius: 6px;
  display: block;
}
.detail-media-name {
  font-size: 11px;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.video-item {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
}
.video-item video {
  width: 100%;
  max-height: 540px;
  display: block;
  background: #000;
}
.video-meta {
  padding: 12px 14px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.video-prompt { font-size: 13px; font-weight: 500; }
.video-sub { font-size: 12px; color: var(--muted); }
.dl {
  text-decoration: none;
  font-size: 12px;
  font-weight: 600;
  padding: 6px 12px;
  border-radius: 7px;
  background: var(--panel);
  color: var(--fg);
  border: 1px solid var(--border);
}
.ref-list { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; }
.ref-item {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 6px 8px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 8px;
}
.ref-item img {
  width: 40px;
  height: 40px;
  object-fit: cover;
  border-radius: 6px;
  flex-shrink: 0;
}
.ref-info { flex: 1; min-width: 0; }
.ref-tag { font-size: 11px; font-weight: 700; color: var(--accent); }
.ref-name {
  font-size: 12px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.ref-btns { display: flex; gap: 4px; flex-shrink: 0; }
.mini-btn {
  border: 1px solid var(--border);
  background: var(--panel);
  color: var(--fg);
  border-radius: 6px;
  padding: 4px 8px;
  font-size: 12px;
  cursor: pointer;
}
.mini-btn:disabled { opacity: .4; cursor: not-allowed; }
.mini-btn.del { color: var(--err); }
.tabs { display: flex; gap: 6px; margin-bottom: 14px; }
.tab {
  flex: 1;
  padding: 8px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--panel-2);
  color: var(--muted);
  font: inherit;
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
}
.tab.active {
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
}
.video-preview {
  width: 100%;
  max-height: 180px;
  margin-top: 8px;
  border-radius: 8px;
  background: #000;
  display: none;
}
.char-list { display: flex; flex-direction: column; gap: 10px; margin-top: 10px; }
.char-card {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.char-card.selected { border-color: var(--accent); }
.char-head { display: flex; align-items: center; gap: 8px; }
.char-head input[type="checkbox"] { width: auto; margin: 0; }
.char-upload {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 8px;
  background: var(--panel);
  border: 1px dashed var(--border);
  border-radius: 8px;
}
.char-thumb {
  width: 52px;
  height: 52px;
  object-fit: cover;
  border-radius: 6px;
  background: var(--panel-2);
  flex-shrink: 0;
  display: none;
}
.swap-opts {
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 12px;
  margin-top: 10px;
}
.swap-check {
  display: flex;
  align-items: center;
  gap: 8px;
  margin: 5px 0;
  font-size: 12px;
  font-weight: 500;
  color: var(--fg);
  cursor: pointer;
}
.swap-check input[type="checkbox"] { width: auto; margin: 0; }
.small-note { font-size: 11px; color: var(--muted); }
.frame-picker {
  margin-top: 10px;
  padding: 10px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
  display: none;
}
.frame-strip {
  display: flex;
  gap: 6px;
  overflow-x: auto;
  padding-bottom: 6px;
  margin-bottom: 8px;
}
.frame-thumb {
  height: 48px;
  border-radius: 6px;
  border: 2px solid transparent;
  cursor: pointer;
  flex-shrink: 0;
}
.frame-thumb.active { border-color: var(--accent); }
.crop-stage {
  position: relative;
  display: inline-block;
  max-width: 100%;
  user-select: none;
  cursor: crosshair;
}
.crop-stage canvas {
  display: block;
  max-width: 100%;
  height: auto;
  border-radius: 8px;
}
.preset-bar {
  margin-bottom: 12px;
  padding: 10px 12px;
  background: var(--panel-2);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.preset-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin-top: 6px;
}
@media (max-width: 680px) { .preset-grid { grid-template-columns: 1fr; } }
.preset-card {
  text-align: left;
  padding: 8px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: var(--panel);
  color: var(--text);
  cursor: pointer;
  transition: border-color .15s, background .15s;
}
.preset-card:hover { border-color: var(--accent); }
.preset-card.active {
  border-color: var(--accent);
  background: rgba(124, 92, 255, .14);
}
.preset-title { font-size: 12px; font-weight: 700; display: block; }
.preset-desc { font-size: 11px; color: var(--muted); display: block; margin-top: 2px; line-height: 1.3; }
.warn-note {
  margin-top: 6px;
  padding: 7px 10px;
  border-radius: 7px;
  font-size: 11px;
  background: rgba(245, 158, 11, .12);
  border: 1px solid rgba(245, 158, 11, .45);
  color: #fbbf24;
  display: none;
}
</style>
</head>
<body>
<header>
  <div class="brand">Gufo Video Studio — DEFAULT_MODEL_LABEL_PLACEHOLDER</div>
  <div class="badge">
    <span class="dot" id="healthDot"></span>
    <span id="healthText">Checking server...</span>
  </div>
</header>

<main>
  <section class="card">
    <div class="tabs">
      <button type="button" class="tab active" id="tabGen">Create Video</button>
      <button type="button" class="tab" id="tabEdit">Video Edit</button>
      <button type="button" class="tab" id="tabSwap">Character Swap</button>
      <button type="button" class="tab" id="tabUpscale">Upscale</button>
      <button type="button" class="tab" id="tabFaceRefine">Face Refine</button>
    </div>
    <form id="videoForm">
      <div id="faceRefineSection" style="display:none;margin-bottom:12px;">
        <label for="frTabVideo">Source Video to Face Refine (MP4/MOV/WebM)</label>
        <div style="display:flex;gap:8px;align-items:center;">
          <input id="frTabVideo" type="file" accept="video/mp4,video/webm,video/quicktime" style="flex:1;">
          <button class="btn secondary" id="clearFrTabVideoBtn" type="button" style="padding:7px 10px;font-size:12px;">Clear</button>
        </div>
        <video id="frTabVideoPreview" class="video-preview" controls muted></video>
        <label style="margin-top:10px;">Reference Face Image(s) (1–9 required)</label>
        <input id="frTabRefPicker" type="file" accept="image/png,image/jpeg,image/webp" multiple style="display:none;">
        <div style="display:flex;gap:8px;margin-top:4px;align-items:center;flex-wrap:wrap;">
          <button class="btn secondary" id="frTabAddRefBtn" type="button" style="padding:7px 12px;font-size:12px;">+ Add Reference Image(s)</button>
          <button class="btn secondary" id="frTabClearRefBtn" type="button" style="padding:7px 12px;font-size:12px;">Clear All</button>
          <label class="swap-check" style="margin:0;"><input id="frTabAutoFaceCrop" type="checkbox" checked><span>Auto-crop face from wide photos</span></label>
        </div>
        <div class="ref-list" id="frTabRefList"></div>
        <div id="frTabRefWarning" class="warn-note" style="display:block;">Add at least one Reference Image to match face identity during refinement.</div>
        <div class="row" style="margin-top:10px;grid-template-columns:1fr 1fr 1fr;">
          <div>
            <label for="frTabSize">Face Refine Size</label>
            <select id="frTabSize">
              <option value="256">256&times;256 (Fast)</option>
              <option value="384" selected>384&times;384 (Balanced)</option>
              <option value="512">512&times;512 (High)</option>
              <option value="768">768&times;768 (Ultra)</option>
              <option value="1024">1024&times;1024 (Max)</option>
            </select>
          </div>
          <div>
            <label for="frTabDenoise">Denoise (0.05–0.95)</label>
            <input id="frTabDenoise" type="number" min="0.05" max="0.95" step="0.05" value="0.45">
          </div>
          <div>
            <label for="frTabSteps">Steps (2–32)</label>
            <input id="frTabSteps" type="number" min="2" max="32" step="1" value="6">
          </div>
        </div>
        <div class="row" style="margin-top:8px;">
          <div>
            <label for="frTabSeed">Seed</label>
            <input id="frTabSeed" type="number" min="0" value="42">
          </div>
          <div>
            <label for="frTabName">Output Name (optional)</label>
            <input id="frTabName" type="text" placeholder="e.g. clip_face_refined">
          </div>
        </div>
        <div class="small-note" style="margin-top:8px;">Runs MiniMax H3 Face RoI Refine (Ref2VA) directly on the uploaded video and preserves original audio.</div>
      </div>
      <div id="upscaleSection" style="display:none;margin-bottom:12px;">
        <label for="upscaleVideo">Source Video to Upscale (MP4/MOV/WebM)</label>
        <div style="display:flex;gap:8px;align-items:center;">
          <input id="upscaleVideo" type="file" accept="video/mp4,video/webm,video/quicktime" style="flex:1;">
          <button class="btn secondary" id="clearUpscaleVideoBtn" type="button" style="padding:7px 10px;font-size:12px;">Clear</button>
        </div>
        <video id="upscaleVideoPreview" class="video-preview" controls muted></video>
        <div class="row" style="margin-top:10px;">
          <div>
            <label for="upscaleFactor">Scale Factor</label>
            <select id="upscaleFactor">
              <option value="2" selected>2x (Fast)</option>
              <option value="3">3x (High Res)</option>
            </select>
          </div>
          <div>
            <label for="upscaleMode">AI Upscaler Model</label>
            <select id="upscaleMode">
              <option value="fast" selected>Fast AI (ESPCN)</option>
              <option value="quality">Quality AI (Real-ESRGAN)</option>
              <option value="seedvr2-3b">SeedVR2 3B (BF16/FP16, Gufo)</option>
              <option value="seedvr2-7b">SeedVR2 7B (BF16/FP16, Gufo)</option>
            </select>
          </div>
        </div>
        <div class="small-note" style="margin-top:8px;">Streams frames directly through Python AI + FFmpeg and preserves original audio.</div>
      </div>

      <div id="genFieldsWrap">
      <div class="preset-bar" id="quickProfileBar">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span style="font-size:12px;font-weight:700;color:var(--text);">Quick Quality Profile</span>
          <span id="qProfileSummary" class="small-note" style="margin:0;">35 steps · CFG 3.0 · High-Res Refs · Hybrid Attention · TeaCache On · HF 0.18</span>
        </div>
        <div class="preset-grid">
          <button type="button" class="preset-card active" data-qprofile="balanced">
            <span class="preset-title">Balanced (Recommended)</span>
            <span class="preset-desc">35 steps · CFG 3.0 · Hybrid Attn · TeaCache on</span>
          </button>
          <button type="button" class="preset-card" data-qprofile="comfy">
            <span class="preset-title">ComfyUI Max Face Fidelity</span>
            <span class="preset-desc">35 steps · CFG 3.5 · Dense Attn · TeaCache off</span>
          </button>
          <button type="button" class="preset-card" data-qprofile="fast">
            <span class="preset-title">Fast Preview</span>
            <span class="preset-desc">20 steps · CFG 1.0 · TeaCache on · Quick draft</span>
          </button>
        </div>
      </div>
      <div id="editSection" style="display:none;margin-bottom:12px;">
        <label for="editVideo">Source Video to Edit (&lt;Video 1&gt;, MP4/MOV/WebM)</label>
        <div style="display:flex;gap:8px;align-items:center;">
          <input id="editVideo" type="file" accept="video/mp4,video/webm,video/quicktime" style="flex:1;">
          <button class="btn secondary" id="clearEditVideoBtn" type="button" style="padding:7px 10px;font-size:12px;">Clear</button>
        </div>
        <video id="editVideoPreview" class="video-preview" controls muted></video>
      </div>

      <div id="swapSection" style="display:none;margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <label for="swapVideo" style="margin:0;">1. Source Video (&lt;Video 1&gt;)</label>
          <span id="swapVideoMeta" class="small-note"></span>
        </div>
        <div style="display:flex;gap:8px;align-items:center;margin-top:5px;">
          <input id="swapVideo" type="file" accept="video/mp4,video/webm,video/quicktime" style="flex:1;">
          <button class="btn secondary" id="clearSwapVideoBtn" type="button" style="padding:7px 10px;font-size:12px;">Clear</button>
        </div>
        <video id="swapVideoPreview" class="video-preview" controls muted></video>
        <div id="swapVideoMatchBar" style="display:none;flex-wrap:wrap;gap:10px;align-items:center;margin-top:8px;">
          <label class="swap-check" style="margin:0;"><input id="swapMatchVideoRes" type="checkbox"><span>Use Reference Video Resolution (<span id="swapMatchedResLabel">-</span>)</span></label>
          <label class="swap-check" style="margin:0;"><input id="swapMatchVideoDur" type="checkbox" checked><span>Match Video Duration</span></label>
        </div>

        <div id="swapCharActions" style="display:none;flex-wrap:wrap;gap:8px;align-items:center;margin-top:10px;">
          <select id="detectorMode" title="Character detection mode" style="width:auto;padding:6px 8px;font-size:12px;">
            <option value="auto" selected>Auto (Qwen3.8 VLM)</option>
            <option value="local">Fast Local (No VLM — YuNet + SFace)</option>
            <option value="h3">MiniMax H3 VL</option>
          </select>
          <button class="btn" id="detectCharsBtn" type="button" style="padding:7px 12px;font-size:12px;">List Characters in Video</button>
          <button class="btn secondary" id="pickFromFrameBtn" type="button" style="padding:7px 12px;font-size:12px;">Select Characters from Frame</button>
          <button class="btn secondary" id="addManualCharBtn" type="button" style="padding:7px 12px;font-size:12px;">+ Add Character</button>
          <button class="btn secondary" id="clearCharsBtn" type="button" style="padding:7px 10px;font-size:12px;">Clear List</button>
        </div>
        <div id="detectStatus" class="small-note" style="margin-top:6px;"></div>

        <div id="framePicker" class="frame-picker">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
            <span class="small-note" style="font-weight:600;color:var(--fg);">Drag a box around each character to separate them</span>
            <button class="mini-btn" id="closeFramePickerBtn" type="button">Done</button>
          </div>
          <div class="frame-strip" id="frameStrip"></div>
          <div class="crop-stage" id="cropStage">
            <canvas id="cropCanvas"></canvas>
          </div>
          <div id="cropHint" class="small-note" style="margin-top:6px;">Draw a rectangle around one character at a time. Each selection adds a separate character card below.</div>
        </div>

        <details style="margin-top:8px;">
          <summary class="small-note" style="cursor:pointer;">Character Detection VLM Settings (optional)</summary>
          <div style="margin-top:6px;display:flex;flex-direction:column;gap:6px;">
            <input id="visionUrl" type="text" placeholder="VLM URL (e.g. http://127.0.0.1:8082/v1/chat/completions)" value="DEFAULT_VISION_URL_PLACEHOLDER">
            <input id="visionModel" type="text" placeholder="VLM Model ID (optional)" value="DEFAULT_VISION_MODEL_PLACEHOLDER">
            <div class="small-note">Uses Qwen3.8-Flash-Next VLM on-demand when available. You can also select characters manually on the frame.</div>
          </div>
        </details>

        <div class="char-list" id="swapCharList"></div>

        <div class="swap-opts">
          <label for="swapScope" style="margin-top:0;">3. Swap Mode &amp; Scene Fidelity</label>
          <select id="swapScope">
            <option value="full" selected>Full Character Swap (face, body, hair &amp; outfit)</option>
            <option value="identity">Face &amp; Identity Only (keep original clothing)</option>
            <option value="outfit">Character + Custom Outfit / Style</option>
          </select>

          <div style="margin-top:8px;display:grid;grid-template-columns:1fr 1fr;gap:2px 10px;">
            <label class="swap-check"><input id="optKeepOthers" type="checkbox" checked><span>Keep other characters</span></label>
            <label class="swap-check"><input id="optKeepPose" type="checkbox" checked><span>Keep pose &amp; motion</span></label>
            <label class="swap-check"><input id="optKeepCamera" type="checkbox" checked><span>Keep camera &amp; framing</span></label>
            <label class="swap-check"><input id="optKeepLighting" type="checkbox" checked><span>Match lighting &amp; color</span></label>
            <label class="swap-check"><input id="optKeepBackground" type="checkbox" checked><span>Keep background &amp; props</span></label>
            <label class="swap-check"><input id="optKeepExpression" type="checkbox" checked><span>Keep facial expression</span></label>
            <label class="swap-check"><input id="optKeepOcclusion" type="checkbox" checked><span>Keep occlusions</span></label>
            <label class="swap-check"><input id="optHighRealism" type="checkbox" checked><span>Seamless realism</span></label>
          </div>
          <label class="swap-check" style="margin-top:8px;"><input id="optAutoFaceCrop" type="checkbox" checked><span>Auto face close-up reference (crop wide/full-body photos for stronger face swap)</span></label>
          <div class="small-note" style="margin-top:4px;">Tip: Ref2VA Character Swap works best with <code>h3_character_swap_v1.5</code> LoRA (auto-selected when available) and <b>CFG Scale 1.0</b>.</div>

          <label for="swapAudioMode">Audio Output</label>
          <select id="swapAudioMode">
            <option value="silent" selected>Silent / No Audio (disable audio generation)</option>
            <option value="preserve">Preserve Original Video Audio</option>
            <option value="custom">Custom Audio / Voice Description</option>
          </select>
          <div id="swapAudioNoteWrap" style="display:none;">
            <label for="swapAudioNote">Custom Audio / Voice Description</label>
            <input id="swapAudioNote" type="text" placeholder="e.g. speaking in a calm warm voice">
          </div>

          <label for="swapExtraPrompt">Additional Swap Instructions (optional)</label>
          <input id="swapExtraPrompt" type="text" placeholder="e.g. wearing a tailored black coat, natural motion blur">

          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:10px;">
            <label class="swap-check" style="margin:0;"><input id="autoSyncSwapPrompt" type="checkbox" checked><span>Auto-update Prompt below</span></label>
            <button class="btn secondary" id="buildSwapPromptBtn" type="button" style="padding:6px 10px;font-size:12px;">Rebuild Prompt</button>
          </div>
        </div>
      </div>

      <label for="systemPromptSelect">System Prompt (optional prefix applied to queued prompts)</label>
      <div style="display:flex;gap:6px;align-items:center;">
        <select id="systemPromptSelect" style="flex:1;"></select>
        <button class="mini-btn" id="addSysPromptBtn" type="button" title="Add a new system prompt">+ Add</button>
        <button class="mini-btn" id="editSysPromptBtn" type="button" title="Edit selected system prompt" disabled>Edit</button>
        <button class="mini-btn del" id="delSysPromptBtn" type="button" title="Delete selected system prompt" disabled>×</button>
      </div>
      <div id="sysPromptPreview" class="small-note" style="display:none;margin-top:5px;padding:6px 8px;background:var(--panel-2);border:1px solid var(--border);border-radius:6px;white-space:pre-wrap;max-height:72px;overflow-y:auto;"></div>
      <div id="sysPromptEditor" style="display:none;margin-top:8px;padding:10px;background:var(--panel-2);border:1px solid var(--border);border-radius:8px;">
        <input id="sysPromptNameInput" type="text" placeholder="System prompt name (e.g. Cinematic 4K)" style="margin-bottom:6px;">
        <textarea id="sysPromptTextInput" style="min-height:64px;" placeholder="Enter system prompt text..."></textarea>
        <div style="display:flex;gap:6px;justify-content:flex-end;margin-top:6px;">
          <button class="mini-btn" id="cancelSysPromptBtn" type="button">Cancel</button>
          <button class="mini-btn" id="saveSysPromptBtn" type="button" style="background:var(--accent);color:#fff;border-color:var(--accent);">Save</button>
        </div>
      </div>

      <label for="prompt">Prompt (video + audio description)</label>
      <textarea id="prompt" placeholder="A red fox walking through fresh snow in a quiet pine forest, soft crunching footsteps" required></textarea>

      <div class="row">
        <div>
          <label for="resolution">Resolution</label>
          <select id="resolution">
            <optgroup label="1:1 Square">
              <option value="512x512" selected>512x512 (1:1 Standard)</option>
              <option value="768x768">768x768 (1:1 High)</option>
              <option value="1024x1024">1024x1024 (1:1 Native Max)</option>
              <option value="1536x1536">1536x1536 (1:1 1.5K)</option>
              <option value="2048x2048">2048x2048 (1:1 2K)</option>
            </optgroup>
            <optgroup label="16:9 Widescreen (Landscape)">
              <option value="640x352">640x352 (16:9 360p Fast)</option>
              <option value="832x480">832x480 (16:9 480p)</option>
              <option value="896x512">896x512 (16:9 512p)</option>
              <option value="1024x576">1024x576 (16:9 576p)</option>
              <option value="1280x704">1280x704 (16:9 720p HD)</option>
              <option value="1344x768">1344x768 (16:9 Native Max)</option>
              <option value="1920x1088">1920x1088 (16:9 1080p Full HD)</option>
              <option value="2560x1440">2560x1440 (16:9 1440p QHD)</option>
              <option value="3840x2144">3840x2144 (16:9 4K UHD)</option>
            </optgroup>
            <optgroup label="9:16 Vertical (Portrait)">
              <option value="352x640">352x640 (9:16 360p Fast)</option>
              <option value="480x832">480x832 (9:16 480p)</option>
              <option value="512x896">512x896 (9:16 512p)</option>
              <option value="576x1024">576x1024 (9:16 576p)</option>
              <option value="704x1280">704x1280 (9:16 720p HD)</option>
              <option value="768x1344">768x1344 (9:16 Native Max)</option>
              <option value="1088x1920">1088x1920 (9:16 1080p Full HD)</option>
              <option value="1440x2560">1440x2560 (9:16 1440p QHD)</option>
              <option value="2144x3840">2144x3840 (9:16 4K UHD)</option>
            </optgroup>
            <optgroup label="4:3 &amp; 3:4 Classic">
              <option value="640x480">640x480 (4:3 VGA)</option>
              <option value="896x672">896x672 (4:3 Landscape)</option>
              <option value="1024x768">1024x768 (4:3 High)</option>
              <option value="1536x1152">1536x1152 (4:3 1.5K)</option>
              <option value="2048x1536">2048x1536 (4:3 2K)</option>
              <option value="480x640">480x640 (3:4 Portrait)</option>
              <option value="672x896">672x896 (3:4 Portrait)</option>
              <option value="768x1024">768x1024 (3:4 High)</option>
              <option value="1152x1536">1152x1536 (3:4 1.5K)</option>
              <option value="1536x2048">1536x2048 (3:4 2K)</option>
            </optgroup>
            <optgroup label="3:2, 2:3 &amp; 21:9 Cinema">
              <option value="768x512">768x512 (3:2 Landscape)</option>
              <option value="1152x768">1152x768 (3:2 High)</option>
              <option value="1536x1024">1536x1024 (3:2 1.5K)</option>
              <option value="512x768">512x768 (2:3 Portrait)</option>
              <option value="768x1152">768x1152 (2:3 High)</option>
              <option value="1024x1536">1024x1536 (2:3 1.5K)</option>
              <option value="1344x576">1344x576 (21:9 Ultrawide)</option>
              <option value="1664x704">1664x704 (21:9 Native Max)</option>
              <option value="2560x1088">2560x1088 (21:9 UW-FHD)</option>
            </optgroup>
            <optgroup label="Diagnostics">
              <option value="256x256">256x256 (Dev PPM check)</option>
            </optgroup>
          </select>
        </div>
        <div>
          <label for="steps">Steps</label>
          <select id="steps">
            <option value="50">50 steps (Exact)</option>
            <option value="45">45 steps (Very High)</option>
            <option value="40">40 steps (High)</option>
            <option value="35" selected>35 steps (Detailed)</option>
            <option value="30">30 steps (Balanced)</option>
            <option value="25">25 steps (Standard)</option>
            <option value="20">20 steps (Fast)</option>
            <option value="15">15 steps (Preview)</option>
            <option value="12">12 steps (Quick)</option>
            <option value="10">10 steps (Draft)</option>
            <option value="8">8 steps (LTX-2.5 Distilled)</option>
            <option value="5">5 steps (Dev)</option>
          </select>
        </div>
      </div>

      <div class="row">
        <div>
          <label for="seconds">Duration (seconds: 1, or 5–14.375)</label>
          <input id="seconds" type="number" min="1" max="14.375" step="0.125" value="5">
        </div>
        <div>
          <label for="seed">Seed (empty = 42)</label>
          <input id="seed" type="number" min="0" placeholder="42">
        </div>
      </div>

      <label for="cfgScale">CFG Scale (1.0 = off; 3.0–3.5 prevents duplicate people/limbs + clears audio)</label>
      <input id="cfgScale" type="number" min="1" max="20" step="0.5" value="3.0">

      <label for="negativePrompt">Negative Prompt (used when CFG &gt; 1.0)</label>
      <textarea id="negativePrompt" style="min-height:54px;">duplicate person, extra limbs, extra fingers, fused bodies, deformed anatomy, distorted face, waxy plastic skin, blurry, out of focus, low quality, worst quality, artifacts, watermark, text, overexposed, flickering</textarea>

      <label for="modelName">Model ID</label>
      <input id="modelName" type="text" value="DEFAULT_MODEL_PLACEHOLDER">

      <div id="keyframeSection">
        <div class="row">
          <div>
            <label for="firstFrame">First Frame (FL2VA, optional)</label>
            <input id="firstFrame" type="file" accept="image/png,image/jpeg,image/webp">
            <input id="firstFrameVideoUpload" type="file" accept="video/mp4,video/webm,video/quicktime,video/*" style="display:none;">
            <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">
              <button class="mini-btn" id="useLastGenFrameBtn" type="button" title="Grab the last frame of the latest completed video in history">Last Frame from Generated</button>
              <button class="mini-btn" id="uploadVideoLastFrameBtn" type="button" title="Upload any video file to extract its last frame">Last Frame from Video...</button>
              <button class="mini-btn del" id="clearFirstFrameBtn" type="button" style="display:none;" title="Clear first frame">×</button>
            </div>
            <label class="swap-check" style="margin-top:6px;">
              <input id="chainPrevLastFrame" type="checkbox">
              <span>Chain: auto-use last frame from previous queued video</span>
            </label>
            <div id="firstFramePreviewWrap" style="display:none;margin-top:6px;padding:6px;background:var(--panel-2);border:1px solid var(--border);border-radius:8px;align-items:center;gap:8px;">
              <img id="firstFramePreview" alt="First frame preview" style="width:64px;height:40px;object-fit:cover;border-radius:4px;border:1px solid var(--border);">
              <span id="firstFramePreviewLabel" class="small-note" style="margin:0;"></span>
            </div>
          </div>
          <div>
            <label for="lastFrame">Last Frame (FL2VA, optional)</label>
            <input id="lastFrame" type="file" accept="image/png,image/jpeg,image/webp">
          </div>
        </div>
        <label style="display:flex;align-items:center;gap:8px;margin-top:8px;cursor:pointer;">
          <input id="matchFirstAspect" type="checkbox" style="width:auto;">
          <span>Match first/last frame aspect ratio (off = keep selected Resolution)</span>
        </label>
      </div>
      <div class="row" style="margin-top:6px;">
        <div>
          <label for="activeBlocks">Active DiT Blocks (3–50; lower saves VRAM &amp; speed on 8s+)</label>
          <input id="activeBlocks" type="number" min="3" max="50" step="1" value="50">
        </div>
        <div style="display:flex;align-items:flex-end;gap:14px;flex-wrap:wrap;">
          <label style="display:flex;align-items:center;gap:8px;margin:0 0 8px;cursor:pointer;">
            <input id="stepReuse" type="checkbox" style="width:auto;">
            <span>Step reuse (~2× faster)</span>
          </label>
          <label style="display:flex;align-items:center;gap:8px;margin:0 0 8px;cursor:pointer;">
            <input id="teaCache" type="checkbox" checked style="width:auto;">
            <span title="TeaCache reuses block residuals across similar adjacent denoising steps for faster generation. Uncheck to compute all 50 DiT blocks on every step.">TeaCache (faster)</span>
          </label>
        </div>
      </div>

      <details style="margin-top:10px;padding:10px 12px;background:var(--panel-2);border:1px solid var(--border);border-radius:8px;">
        <summary style="cursor:pointer;font-size:12px;font-weight:600;color:var(--text);">Ref2VA Identity, Precision &amp; Face Detailer Controls</summary>
        <div style="margin-top:8px;display:grid;grid-template-columns:1fr 1fr;gap:6px 12px;">
          <label class="swap-check"><input id="vaeFp32" type="checkbox"><span>FP32 3D VAE Decoder (slow debug; BF16 default)</span></label>
          <label class="swap-check"><input id="refTokenUpscale" type="checkbox" checked><span>Preserve High-Res Reference Latents (&ge;768px)</span></label>
          <label class="swap-check"><input id="denseAttention" type="checkbox"><span>Force Dense Attention (every step)</span></label>
          <label class="swap-check"><input id="s3Corrector" type="checkbox"><span>S3 Velocity Corrector (Sulphur-3)</span></label>
        </div>
        <div id="s3CorrectorStatus" class="small-note" style="margin:6px 0 0;color:var(--muted);"></div>
        <div class="row" style="margin-top:8px;">
          <div>
            <label for="hfDetailBoost">Late-Step HF Detail Boost (0–1.5, default 0.18)</label>
            <input id="hfDetailBoost" type="number" min="0" max="1.5" step="0.02" value="0.18">
          </div>
          <div style="display:flex;align-items:flex-end;">
            <label class="swap-check" style="margin:0 0 8px;"><input id="faceRefine" type="checkbox"><span>Enable Face RoI Refine Pass</span></label>
          </div>
        </div>
        <div class="row" style="margin-top:4px;grid-template-columns:1fr 1fr 1fr;">
          <div>
            <label for="faceRefineSize">Face Refine Size</label>
            <select id="faceRefineSize">
              <option value="256">256&times;256 (Fast)</option>
              <option value="384" selected>384&times;384 (Balanced)</option>
              <option value="512">512&times;512 (High)</option>
            </select>
          </div>
          <div>
            <label for="faceRefineDenoise">Face Refine Denoise (0.05–0.95)</label>
            <input id="faceRefineDenoise" type="number" min="0.05" max="0.95" step="0.05" value="0.45">
          </div>
          <div>
            <label for="faceRefineSteps">Face Refine Steps (2–32)</label>
            <input id="faceRefineSteps" type="number" min="2" max="32" step="1" value="6">
          </div>
        </div>
        <div id="faceRefineWarning" class="warn-note">Face RoI Refine requires at least one Reference Image below (otherwise face refinement has no target identity to match).</div>
        <details id="ref2vaGuideDetails" style="margin-top:10px;padding:8px 10px;background:var(--panel);border:1px solid var(--border);border-radius:6px;">
          <summary style="cursor:pointer;font-size:11px;font-weight:600;color:var(--muted);">Guide: What these controls do</summary>
          <ul style="margin:6px 0 0 16px;padding:0;font-size:11px;line-height:1.45;color:var(--muted);">
            <li><strong>Preserve High-Res Reference Latents (&ge;768px)</strong>: Keeps reference photos crisp in latent space so eyes/skin stay sharp (recommended ON).</li>
            <li><strong>Hybrid vs Force Dense Attention</strong>: By default, Gufo automatically uses exact dense attention on early face/layout steps and late skin-detail steps, and fast sparse attention in between. Check <em>Force Dense Attention</em> to run dense on every step (matching ComfyUI).</li>
            <li><strong>TeaCache</strong>: Caches and reuses DiT block residuals across similar adjacent denoising steps for speed (checked by default). Uncheck <em>TeaCache</em> to compute all 50 DiT blocks on every step for maximum fidelity.</li>
            <li><strong>Late-Step HF Detail Boost (0&ndash;1.5)</strong>: Adds natural pore/eye crispness in late steps (<code>0.18</code> default; set <code>0</code> to turn off).</li>
            <li><strong>S3 Velocity Corrector (Sulphur-3)</strong>: Automatically enabled when serving Sulphur-3 models to refine post-CFG latent velocities (unless started with <code>--no-s3-corrector</code>); toggle here per job.</li>
            <li><strong>Face RoI Refine Pass</strong>: Tracks each face, crops/upscales to Face Refine Size (default <code>384&times;384</code>), runs a <code>6</code>-step conditioned portrait pass (<code>0.45</code> denoise), and blends seamlessly.</li>
          </ul>
        </details>
      </details>

      <label>Reference Images — Characters / Location / Objects (Ref2VA, up to 9)</label>
      <input id="refPicker" type="file" accept="image/png,image/jpeg,image/webp" multiple style="display:none;">
      <div style="display:flex;gap:8px;margin-top:4px;">
        <button class="btn secondary" id="addRefBtn" type="button" style="padding:7px 12px;font-size:12px;">+ Add Reference Image(s)</button>
        <button class="btn secondary" id="clearRefBtn" type="button" style="padding:7px 12px;font-size:12px;">Clear All</button>
      </div>
      <div class="ref-list" id="refList"></div>

      <div id="loraSection" style="display:none; margin-top:12px;">
        <div style="display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:5px;">
          <label id="loraLabel" style="margin:0;">LoRA Adapters</label>
          <input id="loraFilter" type="text" placeholder="Filter LoRAs..." style="width:160px; padding:4px 8px; font-size:12px;">
        </div>
        <div id="loraList" style="display:flex; flex-direction:column; gap:6px; max-height:200px; overflow-y:auto;"></div>
      </div>

      <div id="genUpscaleSection" class="row" style="margin-top:12px;">
        <div>
          <label for="genUpscaleTarget">Post-Gen Upscale</label>
          <select id="genUpscaleTarget">
            <option value="none" selected>No Upscale</option>
            <option value="720p">720p (1280&times;720)</option>
            <option value="1080p">1080p (1920&times;1080)</option>
            <option value="1440p">1440p (2560&times;1440)</option>
          </select>
        </div>
        <div>
          <label for="genUpscaleMode">Upscaler Model</label>
          <select id="genUpscaleMode">
            <option value="quality" selected>Quality AI (Real-ESRGAN)</option>
            <option value="fast">Fast AI (ESPCN)</option>
            <option value="seedvr2-3b">SeedVR2 3B (BF16/FP16, Gufo)</option>
            <option value="seedvr2-7b">SeedVR2 7B (BF16/FP16, Gufo)</option>
          </select>
        </div>
      </div>
      </div>

      <div class="actions">
        <button class="btn" id="runBtn" type="button">Add to Queue</button>
      </div>
    </form>
  </section>

  <div class="right-col">
    <section class="card" id="queueCard">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:12px;">
        <h2 style="margin:0;font-size:16px;">Generation Queue (<span id="queueCount">0</span>)</h2>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <button class="btn" id="startQueueBtn" type="button" style="width:auto;padding:6px 12px;font-size:12px;">Start Queue</button>
          <button class="btn secondary" id="pauseAfterCurrentBtn" type="button" style="display:none;padding:6px 12px;font-size:12px;">Pause After Current</button>
          <button class="btn secondary" id="clearQueueBtn" type="button" style="padding:6px 12px;font-size:12px;">Clear Queue</button>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px;">
        <div class="progress-wrap" id="progressWrap" style="flex:1;margin:0;"><div class="progress-bar" id="progressBar"></div></div>
        <button class="btn secondary" id="pauseBtn" type="button" style="display:none;padding:6px 12px;font-size:12px;">Pause</button>
        <button class="btn" id="resumeBtn" type="button" style="display:none;padding:6px 12px;font-size:12px;flex:0 0 auto;">Resume</button>
        <button class="btn danger" id="cancelBtn" type="button" style="display:none;padding:6px 12px;font-size:12px;">Cancel</button>
      </div>
      <div class="status-bar" id="statusBar" style="margin:0 0 12px;"></div>
      <div class="empty" id="queueEmptyState" style="padding:20px;">Queue is empty. Click "Add to Queue" to queue jobs, then click "Start Queue".</div>
      <div class="queue-list" id="queueList"></div>
    </section>

    <section class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
        <h2 style="margin:0;font-size:16px;">Generated Videos</h2>
        <button class="btn secondary" id="clearBtn" type="button">Clear</button>
      </div>
      <div class="empty" id="emptyState">Generated MP4 videos will appear here.</div>
      <div class="video-list" id="gallery"></div>
    </section>
  </div>

  <details class="card terminal-details" id="terminalLogCard">
    <summary>
      <span>Terminal Log</span>
      <span class="small-note" id="terminalLogCount">0 lines</span>
    </summary>
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:10px;">
      <label class="swap-check" style="margin:0;"><input id="logAutoScroll" type="checkbox" checked><span>Auto-scroll</span></label>
      <button class="mini-btn" id="clearLogsBtn" type="button">Clear Log</button>
    </div>
    <pre class="terminal-log" id="terminalLogBody">No logs yet.</pre>
  </details>
</main>

<div class="modal-backdrop" id="queueEditModal">
  <div class="modal-card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <h3 id="queueEditModalTitle" style="margin:0;font-size:16px;">Edit Queued Job</h3>
      <button class="mini-btn" id="closeQueueEditBtn" type="button">×</button>
    </div>
    <div style="margin-bottom:10px;">
      <label for="editQName" style="margin-top:0;">Name / Serial (used for output .mp4 filename)</label>
      <input id="editQName" type="text" placeholder="e.g. 001 or intro_shot" />
    </div>
    <div id="editQUpscaleFields" style="display:none;">
      <div class="row">
        <div>
          <label for="editQUpscaleScale">Scale Factor</label>
          <select id="editQUpscaleScale">
            <option value="2">2x (Fast)</option>
            <option value="3">3x (High Res)</option>
          </select>
        </div>
        <div>
          <label for="editQUpscaleMode">AI Upscaler Model</label>
          <select id="editQUpscaleMode">
            <option value="fast">Fast AI (ESPCN)</option>
            <option value="quality">Quality AI (Real-ESRGAN)</option>
            <option value="seedvr2-3b">SeedVR2 3B (BF16/FP16, Gufo)</option>
            <option value="seedvr2-7b">SeedVR2 7B (BF16/FP16, Gufo)</option>
          </select>
        </div>
      </div>
    </div>
    <div id="editQFaceRefineFields" style="display:none;">
      <div class="row" style="grid-template-columns:1fr 1fr 1fr;">
        <div>
          <label for="editQFrOnlySize">Face Refine Size</label>
          <select id="editQFrOnlySize">
            <option value="256">256&times;256</option>
            <option value="384">384&times;384</option>
            <option value="512">512&times;512</option>
            <option value="768">768&times;768</option>
            <option value="1024">1024&times;1024</option>
          </select>
        </div>
        <div>
          <label for="editQFrOnlyDenoise">Denoise (0.05–0.95)</label>
          <input id="editQFrOnlyDenoise" type="number" min="0.05" max="0.95" step="0.05" value="0.45">
        </div>
        <div>
          <label for="editQFrOnlySteps">Steps (2–32)</label>
          <input id="editQFrOnlySteps" type="number" min="2" max="32" step="1" value="6">
        </div>
      </div>
      <div class="row" style="margin-top:8px;">
        <div>
          <label for="editQFrOnlySeed">Seed</label>
          <input id="editQFrOnlySeed" type="number" min="0" value="42">
        </div>
        <div style="display:flex;align-items:flex-end;">
          <label class="swap-check" style="margin:0 0 8px;"><input id="editQFrOnlyVaeFp32" type="checkbox"><span>FP32 3D VAE Decoder</span></label>
        </div>
      </div>
    </div>
    <div id="editQGenFields">
      <label for="editQPrompt">Prompt</label>
      <textarea id="editQPrompt" style="min-height:84px;"></textarea>
      <label for="editQNegativePrompt">Negative Prompt</label>
      <textarea id="editQNegativePrompt" style="min-height:50px;"></textarea>
      <div class="row">
        <div>
          <label for="editQSize">Resolution</label>
          <select id="editQSize"></select>
        </div>
        <div>
          <label for="editQSteps">Steps</label>
          <select id="editQSteps">
            <option value="50">50 steps (Exact)</option>
            <option value="45">45 steps (Very High)</option>
            <option value="40">40 steps (High)</option>
            <option value="35">35 steps (Detailed)</option>
            <option value="30">30 steps (Balanced)</option>
            <option value="25">25 steps (Standard)</option>
            <option value="20">20 steps (Fast)</option>
            <option value="15">15 steps (Preview)</option>
            <option value="12">12 steps (Quick)</option>
            <option value="10">10 steps (Draft)</option>
            <option value="8">8 steps (LTX-2.5 Distilled)</option>
            <option value="5">5 steps (Dev)</option>
          </select>
        </div>
      </div>
      <div class="row">
        <div>
          <label for="editQSeconds">Duration (seconds: 1, or 5–14.375)</label>
          <input id="editQSeconds" type="number" min="1" max="14.375" step="0.125">
        </div>
        <div>
          <label for="editQSeed">Seed (empty = 42)</label>
          <input id="editQSeed" type="number" min="0" placeholder="42">
        </div>
      </div>
      <div class="row">
        <div>
          <label for="editQCfgScale">CFG Scale</label>
          <input id="editQCfgScale" type="number" min="1" max="20" step="0.5">
        </div>
        <div>
          <label for="editQActiveBlocks">Active DiT Blocks</label>
          <input id="editQActiveBlocks" type="number" min="3" max="50" step="1">
        </div>
      </div>
      <label for="editQModel">Model ID</label>
      <input id="editQModel" type="text">
      <div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:10px;">
        <label class="swap-check" style="margin:0;"><input id="editQStepReuse" type="checkbox"><span>Step reuse (~2× faster)</span></label>
        <label class="swap-check" style="margin:0;"><input id="editQMatchAspect" type="checkbox"><span>Match first/last frame aspect</span></label>
      </div>
      <div id="editQKeyframeSection" style="margin-top:10px;">
        <div class="row">
          <div>
            <label for="editQFirstFrame">First Frame (FL2VA, optional)</label>
            <input id="editQFirstFrame" type="file" accept="image/png,image/jpeg,image/webp">
            <label class="swap-check" style="margin-top:6px;">
              <input id="editQChainPrevLastFrame" type="checkbox">
              <span>Chain: auto-use last frame from previous queued video</span>
            </label>
            <div id="editQFirstFramePreviewWrap" style="display:none;margin-top:6px;padding:6px;background:var(--panel-2);border:1px solid var(--border);border-radius:8px;align-items:center;gap:8px;">
              <img id="editQFirstFramePreview" alt="First frame preview" style="width:64px;height:40px;object-fit:cover;border-radius:4px;border:1px solid var(--border);">
              <span id="editQFirstFramePreviewLabel" class="small-note" style="margin:0;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
              <button class="mini-btn del" id="editQClearFirstFrameBtn" type="button" title="Remove first frame">×</button>
            </div>
          </div>
          <div>
            <label for="editQLastFrame">Last Frame (FL2VA, optional)</label>
            <input id="editQLastFrame" type="file" accept="image/png,image/jpeg,image/webp">
            <div id="editQLastFramePreviewWrap" style="display:none;margin-top:6px;padding:6px;background:var(--panel-2);border:1px solid var(--border);border-radius:8px;align-items:center;gap:8px;">
              <img id="editQLastFramePreview" alt="Last frame preview" style="width:64px;height:40px;object-fit:cover;border-radius:4px;border:1px solid var(--border);">
              <span id="editQLastFramePreviewLabel" class="small-note" style="margin:0;flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"></span>
              <button class="mini-btn del" id="editQClearLastFrameBtn" type="button" title="Remove last frame">×</button>
            </div>
          </div>
        </div>
      </div>
      <div id="editQRefSection" style="margin-top:10px;">
        <label style="margin-top:0;">Reference Images — Characters / Location / Objects (Ref2VA, up to 9)</label>
        <input id="editQRefPicker" type="file" accept="image/png,image/jpeg,image/webp" multiple style="display:none;">
        <div style="display:flex;gap:8px;margin-top:4px;">
          <button class="btn secondary" id="editQAddRefBtn" type="button" style="padding:7px 12px;font-size:12px;">+ Add Reference Image(s)</button>
          <button class="btn secondary" id="editQClearRefBtn" type="button" style="padding:7px 12px;font-size:12px;">Clear All</button>
        </div>
        <div class="ref-list" id="editQRefList"></div>
      </div>
      <div id="editQLoraSection" style="display:none;margin-top:10px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:5px;">
          <label id="editQLoraLabel" style="margin:0;">LoRA Adapters</label>
          <input id="editQLoraFilter" type="text" placeholder="Filter LoRAs..." style="width:160px;padding:4px 8px;font-size:12px;">
        </div>
        <div id="editQLoraList" style="display:flex;flex-direction:column;gap:6px;max-height:160px;overflow-y:auto;"></div>
      </div>
      <div id="editQPostUpscaleSection" class="row" style="margin-top:10px;">
        <div>
          <label for="editQPostUpscaleTarget">Post-Gen Upscale</label>
          <select id="editQPostUpscaleTarget">
            <option value="none">No Upscale</option>
            <option value="720p">720p (1280&times;720)</option>
            <option value="1080p">1080p (1920&times;1080)</option>
            <option value="1440p">1440p (2560&times;1440)</option>
          </select>
        </div>
        <div>
          <label for="editQPostUpscaleMode">Upscaler Model</label>
          <select id="editQPostUpscaleMode">
            <option value="quality">Quality AI (Real-ESRGAN)</option>
            <option value="fast">Fast AI (ESPCN)</option>
            <option value="seedvr2-3b">SeedVR2 3B (BF16/FP16, Gufo)</option>
            <option value="seedvr2-7b">SeedVR2 7B (BF16/FP16, Gufo)</option>
          </select>
        </div>
      </div>
      <div style="margin-top:10px;padding:8px 10px;background:var(--panel-2);border:1px solid var(--border);border-radius:8px;">
        <div class="small-note" style="margin:0 0 6px;font-weight:600;">Ref2VA Identity, Precision &amp; Face Detailer</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 10px;">
          <label class="swap-check" style="margin:0;"><input id="editQVaeFp32" type="checkbox"><span>FP32 3D VAE</span></label>
          <label class="swap-check" style="margin:0;"><input id="editQRefTokenUpscale" type="checkbox" checked><span>High-Res Refs (&ge;768px)</span></label>
          <label class="swap-check" style="margin:0;"><input id="editQTeaCache" type="checkbox" checked><span title="TeaCache reuses block residuals across similar adjacent steps; uncheck to run all 50 DiT blocks every step.">TeaCache (faster)</span></label>
          <label class="swap-check" style="margin:0;"><input id="editQDenseAttention" type="checkbox"><span>Dense Attention</span></label>
          <label class="swap-check" style="margin:0;"><input id="editQS3Corrector" type="checkbox"><span>S3 Corrector (Sulphur-3)</span></label>
        </div>
        <div class="row" style="margin-top:6px;">
          <div>
            <label for="editQHfDetailBoost">HF Detail Boost</label>
            <input id="editQHfDetailBoost" type="number" min="0" max="1.5" step="0.02" value="0.18">
          </div>
          <div style="display:flex;align-items:flex-end;">
            <label class="swap-check" style="margin:0 0 8px;"><input id="editQFaceRefine" type="checkbox"><span>Face RoI Refine</span></label>
          </div>
        </div>
        <div class="row" style="margin-top:4px;grid-template-columns:1fr 1fr 1fr;">
          <div>
            <label for="editQFaceRefineSize">Face Refine Size</label>
            <select id="editQFaceRefineSize">
              <option value="256">256&times;256 (Fast)</option>
              <option value="384" selected>384&times;384 (Balanced)</option>
              <option value="512">512&times;512 (High)</option>
            </select>
          </div>
          <div>
            <label for="editQFaceRefineDenoise">Face Refine Denoise</label>
            <input id="editQFaceRefineDenoise" type="number" min="0.05" max="0.95" step="0.05" value="0.45">
          </div>
          <div>
            <label for="editQFaceRefineSteps">Face Refine Steps</label>
            <input id="editQFaceRefineSteps" type="number" min="2" max="32" step="1" value="6">
          </div>
        </div>
      </div>
      <div id="regenExtraOptions" style="display:none;margin-top:10px;padding:8px 10px;background:var(--panel-2);border:1px solid var(--border);border-radius:8px;">
        <div id="editQAttachedFilesNote" class="small-note" style="margin:0 0 6px;"></div>
        <label id="editQKeepFilesWrap" class="swap-check" style="margin:0 0 4px;"><input id="editQKeepFiles" type="checkbox" checked><span>Keep original attached images / references</span></label>
        <label id="editQUseResLastFrameWrap" class="swap-check" style="margin:0;"><input id="editQUseResLastFrame" type="checkbox"><span>Use this completed video's last frame as First Frame</span></label>
      </div>
    </div>
    <div class="actions" style="margin-top:16px;">
      <button class="btn secondary" id="cancelQueueEditBtn" type="button">Cancel</button>
      <button class="btn" id="saveQueueEditBtn" type="button">Save Changes</button>
    </div>
  </div>
</div>

<div class="modal-backdrop" id="videoDetailModal">
  <div class="modal-card" style="max-width:720px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <h3 style="margin:0;font-size:16px;">Video Details</h3>
      <button class="mini-btn" id="closeVideoDetailBtn" type="button">×</button>
    </div>
    <div id="detailVideoWrap"></div>
    <div style="margin-top:12px;">
      <div class="detail-label">Prompt</div>
      <div id="detailPrompt" style="font-size:13px;white-space:pre-wrap;margin-top:2px;"></div>
    </div>
    <div id="detailNegWrap" style="margin-top:8px;display:none;">
      <div class="detail-label">Negative Prompt</div>
      <div id="detailNegPrompt" style="font-size:12px;color:var(--muted);white-space:pre-wrap;margin-top:2px;"></div>
    </div>
    <div class="detail-grid" id="detailMetaGrid"></div>
    <div id="detailInputsWrap" style="display:none;margin-top:12px;">
      <div class="detail-label" style="margin-bottom:6px;">Input Frames &amp; Reference Media</div>
      <div class="detail-media-grid" id="detailInputsGrid"></div>
    </div>
    <div class="actions" id="detailActions" style="margin-top:14px;flex-wrap:wrap;"></div>
  </div>
</div>

<div class="modal-backdrop" id="upscaleDialogModal">
  <div class="modal-card" style="max-width:440px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <h3 style="margin:0;font-size:16px;">Upscale Video</h3>
      <button class="mini-btn" id="closeUpscaleDlgBtn" type="button">×</button>
    </div>
    <div id="upDlgSourceNote" class="small-note" style="margin:0 0 10px;"></div>
    <label for="upDlgTarget" style="margin-top:0;">Target Resolution</label>
    <select id="upDlgTarget">
      <option value="720p">720p (HD)</option>
      <option value="1080p" selected>1080p (Full HD)</option>
      <option value="1440p">1440p (QHD)</option>
      <option value="2160p">4K (2160p UHD)</option>
    </select>
    <label for="upDlgMode">AI Upscaler Model</label>
    <select id="upDlgMode">
      <option value="fast">Fast AI (ESPCN)</option>
      <option value="quality" selected>Quality AI (Real-ESRGAN)</option>
      <option value="seedvr2-3b">SeedVR2 3B (BF16/FP16, Gufo)</option>
      <option value="seedvr2-7b">SeedVR2 7B (BF16/FP16, Gufo)</option>
    </select>
    <div id="upDlgStepsWrap" style="display:none;">
      <label for="upDlgSteps">Steps (SeedVR2 Diffusion Steps)</label>
      <select id="upDlgSteps">
        <option value="1" selected>1 step (Fast / Default)</option>
        <option value="2">2 steps</option>
        <option value="4">4 steps (Balanced)</option>
        <option value="8">8 steps (High Quality)</option>
        <option value="12">12 steps</option>
        <option value="16">16 steps</option>
        <option value="20">20 steps</option>
        <option value="30">30 steps (Max)</option>
      </select>
    </div>
    <div class="actions" style="margin-top:16px;">
      <button class="btn secondary" id="cancelUpscaleDlgBtn" type="button">Cancel</button>
      <button class="btn" id="confirmUpscaleDlgBtn" type="button">Queue Upscale</button>
    </div>
  </div>
</div>

<div class="modal-backdrop" id="faceRefineDialogModal">
  <div class="modal-card" style="max-width:520px;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <h3 style="margin:0;font-size:16px;">Face Refine Video</h3>
      <button class="mini-btn" id="closeFaceRefineDlgBtn" type="button">×</button>
    </div>
    <div id="frDlgSourceNote" class="small-note" style="margin:0 0 8px;"></div>
    <div id="frDlgModeWrap" style="margin-bottom:10px;display:none;">
      <label for="frDlgMode" style="margin-top:0;">Source Pipeline</label>
      <select id="frDlgMode">
        <option value="latents" selected>Saved Post-Denoise Latents (Exact uncompressed VAE + Face Refine)</option>
        <option value="mp4">Generated MP4 Video (Re-encode via --input-video)</option>
      </select>
    </div>
    <label style="margin-top:0;">Reference Face Image(s) (1–9 required)</label>
    <input id="frDlgRefPicker" type="file" accept="image/png,image/jpeg,image/webp" multiple style="display:none;">
    <div style="display:flex;gap:8px;margin-top:4px;align-items:center;flex-wrap:wrap;">
      <button class="btn secondary" id="frDlgAddRefBtn" type="button" style="padding:7px 12px;font-size:12px;">+ Add Reference Image(s)</button>
      <button class="btn secondary" id="frDlgClearRefBtn" type="button" style="padding:7px 12px;font-size:12px;">Clear All</button>
    </div>
    <div class="ref-list" id="frDlgRefList"></div>
    <div id="frDlgRefWarning" class="warn-note">At least one Reference Image is required to run Face Refine.</div>
    <div class="row" style="margin-top:10px;grid-template-columns:1fr 1fr 1fr;">
      <div>
        <label for="frDlgSize">Face Refine Size</label>
        <select id="frDlgSize">
          <option value="256">256&times;256 (Fast)</option>
          <option value="384" selected>384&times;384 (Balanced)</option>
          <option value="512">512&times;512 (High)</option>
          <option value="768">768&times;768 (Ultra)</option>
          <option value="1024">1024&times;1024 (Max)</option>
        </select>
      </div>
      <div>
        <label for="frDlgDenoise">Denoise (0.05–0.95)</label>
        <input id="frDlgDenoise" type="number" min="0.05" max="0.95" step="0.05" value="0.45">
      </div>
      <div>
        <label for="frDlgSteps">Steps (2–32)</label>
        <input id="frDlgSteps" type="number" min="2" max="32" step="1" value="6">
      </div>
    </div>
    <div class="row" style="margin-top:8px;">
      <div>
        <label for="frDlgSeed">Seed</label>
        <input id="frDlgSeed" type="number" min="0" value="42">
      </div>
      <div>
        <label for="frDlgName">Output Name (optional)</label>
        <input id="frDlgName" type="text" placeholder="e.g. clip_face_refined">
      </div>
    </div>
    <div style="margin-top:8px;">
      <label class="swap-check" style="margin:0;"><input id="frDlgVaeFp32" type="checkbox"><span>FP32 3D VAE Decoder</span></label>
    </div>
    <div class="actions" style="margin-top:16px;">
      <button class="btn secondary" id="cancelFaceRefineDlgBtn" type="button">Cancel</button>
      <button class="btn" id="confirmFaceRefineDlgBtn" type="button">Queue Face Refine</button>
    </div>
  </div>
</div>

<script>
"use strict";
const $ = (id) => document.getElementById(id);

let activeJobId = null;
let activeQueueItemId = null;
let isStartingJob = false;
let jobQueue = [];
let nextQueueSeq = 1;
let pollTimer = null;
let elapsedTimer = null;
let jobStartMs = 0;
let lastProgress = 0;
let lastStatusText = "";
let refItems = []; // { file, url }
let activeTab = "gen";
let editVideoUrl = null;
let swapVideoUrl = null;
let upscaleVideoUrl = null;
let frTabVideoUrl = null;
let frTabRefItems = []; // { file, url }
let frDlgRefItems = []; // { kind: "existing" | "new", field?, name, url, file? }
let swapChars = []; // { id, selected, label, description, note, sourceThumbUrl, file, url }
let nextCharSeq = 1;
let lastExtractedFrames = [];
let pickerFrameIdx = 0;
let pickerTargetCharId = null;

const SYS_PROMPTS_KEY = "gufo_video_system_prompts";
const SYS_PROMPT_SEL_KEY = "gufo_video_selected_system_prompt";
let systemPrompts = [];
let editingSysPromptId = null;

function loadSystemPrompts() {
  try {
    const raw = localStorage.getItem(SYS_PROMPTS_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    if (Array.isArray(parsed)) {
      systemPrompts = parsed.filter((p) => p && typeof p.id === "string" && typeof p.text === "string");
    }
  } catch (_) {
    systemPrompts = [];
  }
  const savedSel = (() => {
    try { return localStorage.getItem(SYS_PROMPT_SEL_KEY) || ""; } catch (_) { return ""; }
  })();
  renderSystemPrompts(savedSel);
}

function saveSystemPromptsStorage() {
  try {
    localStorage.setItem(SYS_PROMPTS_KEY, JSON.stringify(systemPrompts));
    localStorage.setItem(SYS_PROMPT_SEL_KEY, $("systemPromptSelect").value || "");
  } catch (_) {}
}

function getSelectedSystemPromptText() {
  const selId = $("systemPromptSelect").value;
  if (!selId) return "";
  const found = systemPrompts.find((p) => p.id === selId);
  return found ? found.text.trim() : "";
}

function renderSystemPrompts(preferId = null) {
  const sel = $("systemPromptSelect");
  const targetId = preferId !== null ? preferId : sel.value;
  sel.innerHTML = "";
  const noneOpt = document.createElement("option");
  noneOpt.value = "";
  noneOpt.textContent = "None (no system prompt)";
  sel.appendChild(noneOpt);
  for (const sp of systemPrompts) {
    const opt = document.createElement("option");
    opt.value = sp.id;
    opt.textContent = sp.name || sp.text.slice(0, 40);
    sel.appendChild(opt);
  }
  sel.value = systemPrompts.some((p) => p.id === targetId) ? targetId : "";
  updateSysPromptSelectionUI();
}

function updateSysPromptSelectionUI() {
  const selId = $("systemPromptSelect").value;
  const found = systemPrompts.find((p) => p.id === selId);
  $("editSysPromptBtn").disabled = !found;
  $("delSysPromptBtn").disabled = !found;
  if (found && found.text.trim()) {
    $("sysPromptPreview").textContent = found.text;
    $("sysPromptPreview").style.display = "block";
  } else {
    $("sysPromptPreview").textContent = "";
    $("sysPromptPreview").style.display = "none";
  }
  saveSystemPromptsStorage();
}

$("systemPromptSelect").onchange = () => updateSysPromptSelectionUI();

$("addSysPromptBtn").onclick = () => {
  editingSysPromptId = null;
  $("sysPromptNameInput").value = "";
  $("sysPromptTextInput").value = "";
  $("sysPromptEditor").style.display = "block";
  $("sysPromptNameInput").focus();
};

$("editSysPromptBtn").onclick = () => {
  const selId = $("systemPromptSelect").value;
  const found = systemPrompts.find((p) => p.id === selId);
  if (!found) return;
  editingSysPromptId = found.id;
  $("sysPromptNameInput").value = found.name || "";
  $("sysPromptTextInput").value = found.text || "";
  $("sysPromptEditor").style.display = "block";
  $("sysPromptTextInput").focus();
};

$("delSysPromptBtn").onclick = () => {
  const selId = $("systemPromptSelect").value;
  if (!selId) return;
  systemPrompts = systemPrompts.filter((p) => p.id !== selId);
  if (editingSysPromptId === selId) {
    editingSysPromptId = null;
    $("sysPromptEditor").style.display = "none";
  }
  renderSystemPrompts("");
};

$("cancelSysPromptBtn").onclick = () => {
  editingSysPromptId = null;
  $("sysPromptEditor").style.display = "none";
};

$("saveSysPromptBtn").onclick = () => {
  const text = $("sysPromptTextInput").value.trim();
  if (!text) {
    $("sysPromptTextInput").focus();
    return;
  }
  const rawName = $("sysPromptNameInput").value.trim();
  const name = rawName || (text.length > 36 ? text.slice(0, 36) + "..." : text);
  let nextSelId = editingSysPromptId;
  if (editingSysPromptId) {
    const target = systemPrompts.find((p) => p.id === editingSysPromptId);
    if (target) {
      target.name = name;
      target.text = text;
    }
  } else {
    nextSelId = `sp_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    systemPrompts.push({ id: nextSelId, name, text });
  }
  editingSysPromptId = null;
  $("sysPromptEditor").style.display = "none";
  renderSystemPrompts(nextSelId);
};

loadSystemPrompts();

function tabRunLabel() {
  if (activeTab === "edit") return "Add Edit to Queue";
  if (activeTab === "swap") return "Add Swap to Queue";
  if (activeTab === "upscale") return "Add Upscale to Queue";
  if (activeTab === "face_refine") return "Add Face Refine to Queue";
  return "Add to Queue";
}

function switchTab(tab) {
  activeTab = tab;
  $("tabGen").className = tab === "gen" ? "tab active" : "tab";
  $("tabEdit").className = tab === "edit" ? "tab active" : "tab";
  $("tabSwap").className = tab === "swap" ? "tab active" : "tab";
  $("tabUpscale").className = tab === "upscale" ? "tab active" : "tab";
  if ($("tabFaceRefine")) $("tabFaceRefine").className = tab === "face_refine" ? "tab active" : "tab";
  $("upscaleSection").style.display = tab === "upscale" ? "block" : "none";
  if ($("faceRefineSection")) $("faceRefineSection").style.display = tab === "face_refine" ? "block" : "none";
  $("genFieldsWrap").style.display = (tab === "upscale" || tab === "face_refine") ? "none" : "block";
  $("editSection").style.display = tab === "edit" ? "block" : "none";
  $("swapSection").style.display = tab === "swap" ? "block" : "none";
  $("keyframeSection").style.display = tab === "gen" ? "block" : "none";
  if (!$("runBtn").disabled) {
    $("runBtn").textContent = tabRunLabel();
  }
  if (tab === "swap") {
    maybeAutoSelectSwapLora();
  }
}
$("tabGen").onclick = () => switchTab("gen");
$("tabEdit").onclick = () => switchTab("edit");
$("tabSwap").onclick = () => switchTab("swap");
$("tabUpscale").onclick = () => switchTab("upscale");
if ($("tabFaceRefine")) $("tabFaceRefine").onclick = () => switchTab("face_refine");

if ($("frTabVideo")) {
  $("frTabVideo").onchange = (e) => {
    if (frTabVideoUrl) { URL.revokeObjectURL(frTabVideoUrl); frTabVideoUrl = null; }
    const f = e.target.files[0];
    if (f) {
      frTabVideoUrl = URL.createObjectURL(f);
      $("frTabVideoPreview").src = frTabVideoUrl;
      $("frTabVideoPreview").style.display = "block";
    } else {
      $("frTabVideoPreview").style.display = "none";
    }
  };
}
if ($("clearFrTabVideoBtn")) {
  $("clearFrTabVideoBtn").onclick = () => {
    $("frTabVideo").value = "";
    if (frTabVideoUrl) { URL.revokeObjectURL(frTabVideoUrl); frTabVideoUrl = null; }
    $("frTabVideoPreview").removeAttribute("src");
    $("frTabVideoPreview").style.display = "none";
  };
}

function renderFrTabRefList() {
  const container = $("frTabRefList");
  if (!container) return;
  container.innerHTML = "";
  frTabRefItems.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "ref-item";
    const img = document.createElement("img");
    img.src = item.url;
    const info = document.createElement("div");
    info.className = "ref-info";
    const tag = document.createElement("div");
    tag.className = "ref-tag";
    tag.textContent = `Ref ${idx + 1}`;
    const name = document.createElement("div");
    name.className = "ref-name";
    name.textContent = item.file.name;
    info.append(tag, name);
    const btns = document.createElement("div");
    btns.className = "ref-btns";
    const del = document.createElement("button");
    del.type = "button";
    del.className = "mini-btn del";
    del.textContent = "×";
    del.onclick = () => {
      URL.revokeObjectURL(item.url);
      frTabRefItems.splice(idx, 1);
      renderFrTabRefList();
    };
    btns.appendChild(del);
    row.append(img, info, btns);
    container.appendChild(row);
  });
  if ($("frTabRefWarning")) {
    $("frTabRefWarning").style.display = frTabRefItems.length === 0 ? "block" : "none";
  }
}

async function maybeCropNormalRefFile(file) {
  try {
    const form = new FormData();
    form.append("image", file);
    const resp = await fetch("/api/crop-face", { method: "POST", body: form });
    if (!resp.ok) return file;
    const data = await resp.json();
    if (!data || !data.cropped || !data.image_b64) return file;
    const bin = atob(data.image_b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const baseName = (file.name || "ref").replace(/\.[^.]+$/, "");
    return new File([bytes], `${baseName}_face.png`, { type: "image/png" });
  } catch {
    return file;
  }
}

if ($("frTabAddRefBtn") && $("frTabRefPicker")) {
  $("frTabAddRefBtn").onclick = () => $("frTabRefPicker").click();
  $("frTabRefPicker").onchange = async (e) => {
    const files = Array.from(e.target.files || []);
    const autoCrop = Boolean($("frTabAutoFaceCrop") && $("frTabAutoFaceCrop").checked);
    for (const rawFile of files) {
      if (frTabRefItems.length >= 9) break;
      const finalFile = autoCrop ? await maybeCropNormalRefFile(rawFile) : rawFile;
      frTabRefItems.push({ file: finalFile, url: URL.createObjectURL(finalFile) });
    }
    e.target.value = "";
    renderFrTabRefList();
  };
}
if ($("frTabClearRefBtn")) {
  $("frTabClearRefBtn").onclick = () => {
    for (const item of frTabRefItems) URL.revokeObjectURL(item.url);
    frTabRefItems = [];
    renderFrTabRefList();
  };
}

$("upscaleVideo").onchange = (e) => {
  if (upscaleVideoUrl) { URL.revokeObjectURL(upscaleVideoUrl); upscaleVideoUrl = null; }
  const f = e.target.files[0];
  if (f) {
    upscaleVideoUrl = URL.createObjectURL(f);
    $("upscaleVideoPreview").src = upscaleVideoUrl;
    $("upscaleVideoPreview").style.display = "block";
  } else {
    $("upscaleVideoPreview").style.display = "none";
  }
};
$("clearUpscaleVideoBtn").onclick = () => {
  $("upscaleVideo").value = "";
  if (upscaleVideoUrl) { URL.revokeObjectURL(upscaleVideoUrl); upscaleVideoUrl = null; }
  $("upscaleVideoPreview").removeAttribute("src");
  $("upscaleVideoPreview").style.display = "none";
};

$("editVideo").onchange = (e) => {
  if (editVideoUrl) { URL.revokeObjectURL(editVideoUrl); editVideoUrl = null; }
  const f = e.target.files[0];
  if (f) {
    editVideoUrl = URL.createObjectURL(f);
    $("editVideoPreview").src = editVideoUrl;
    $("editVideoPreview").style.display = "block";
  } else {
    $("editVideoPreview").style.display = "none";
  }
};
$("clearEditVideoBtn").onclick = () => {
  $("editVideo").value = "";
  if (editVideoUrl) { URL.revokeObjectURL(editVideoUrl); editVideoUrl = null; }
  $("editVideoPreview").removeAttribute("src");
  $("editVideoPreview").style.display = "none";
};

function computeAlignedVideoSize(vw, vh) {
  if (!vw || !vh) return null;
  const maxW = vw >= vh ? 3840 : 2144;
  const maxH = vw >= vh ? 2144 : 3840;
  const scale = Math.min(1, maxW / vw, maxH / vh);
  const round32 = (v, lim) => Math.min(lim, Math.max(256, Math.round((v * scale) / 32) * 32));
  return { w: round32(vw, maxW), h: round32(vh, maxH) };
}

function applyMatchedVideoSettings() {
  const videoEl = $("swapVideoPreview");
  if (!videoEl.src || !videoEl.videoWidth || !videoEl.videoHeight) return;
  const aligned = computeAlignedVideoSize(videoEl.videoWidth, videoEl.videoHeight);
  if (aligned) {
    const val = `${aligned.w}x${aligned.h}`;
    $("swapMatchedResLabel").textContent = val;
    let opt = document.getElementById("refVideoResOption");
    if (!opt) {
      opt = document.createElement("option");
      opt.id = "refVideoResOption";
      $("resolution").prepend(opt);
    }
    opt.value = val;
    opt.textContent = `${val} (Reference Video)`;
    if ($("swapMatchVideoRes").checked) {
      $("resolution").value = val;
    } else {
      const parts = ($("resolution").value || "").split("x").map(Number);
      if (parts.length === 2 && parts[0] > 0 && parts[1] > 0) {
        const videoLandscape = videoEl.videoWidth > videoEl.videoHeight;
        const resLandscape = parts[0] > parts[1];
        if (parts[0] !== parts[1] && videoLandscape !== resLandscape) {
          const flipped = `${parts[1]}x${parts[0]}`;
          if ([...$("resolution").options].some((o) => o.value === flipped)) {
            $("resolution").value = flipped;
          }
        }
      }
    }
  }
  if ($("swapMatchVideoDur").checked && Number.isFinite(videoEl.duration) && videoEl.duration > 0) {
    const dur = videoEl.duration;
    let snapped;
    if (dur < 3) {
      snapped = 1;
    } else {
      snapped = Math.min(60, Math.max(5, Math.round(dur * 8) / 8));
    }
    $("seconds").value = String(snapped);
  }
  const durStr = Number.isFinite(videoEl.duration) ? `${videoEl.duration.toFixed(1)}s` : "";
  $("swapVideoMeta").textContent = `${videoEl.videoWidth}×${videoEl.videoHeight}${durStr ? " · " + durStr : ""}`;
}

$("swapVideoPreview").onloadedmetadata = () => applyMatchedVideoSettings();
$("swapMatchVideoRes").onchange = () => applyMatchedVideoSettings();
$("swapMatchVideoDur").onchange = () => applyMatchedVideoSettings();
$("resolution").addEventListener("change", () => {
  const refOpt = document.getElementById("refVideoResOption");
  if ($("swapMatchVideoRes").checked && (!refOpt || $("resolution").value !== refOpt.value)) {
    $("swapMatchVideoRes").checked = false;
  }
});

$("swapVideo").onchange = (e) => {
  if (swapVideoUrl) { URL.revokeObjectURL(swapVideoUrl); swapVideoUrl = null; }
  const f = e.target.files[0];
  if (f) {
    swapVideoUrl = URL.createObjectURL(f);
    $("swapVideoPreview").src = swapVideoUrl;
    $("swapVideoPreview").style.display = "block";
    $("swapVideoMatchBar").style.display = "flex";
    $("swapCharActions").style.display = "flex";
    $("detectStatus").textContent = "Video loaded. Click 'List Characters in Video' or 'Select Characters from Frame'.";
  } else {
    $("swapVideoPreview").style.display = "none";
    $("swapVideoMatchBar").style.display = "none";
    $("swapCharActions").style.display = "none";
    $("swapVideoMeta").textContent = "";
    $("detectStatus").textContent = "";
  }
};
$("clearSwapVideoBtn").onclick = () => {
  $("swapVideo").value = "";
  if (swapVideoUrl) { URL.revokeObjectURL(swapVideoUrl); swapVideoUrl = null; }
  $("swapVideoPreview").removeAttribute("src");
  $("swapVideoPreview").style.display = "none";
  $("swapVideoMatchBar").style.display = "none";
  $("swapCharActions").style.display = "none";
  $("swapVideoMeta").textContent = "";
  $("detectStatus").textContent = "";
};

function computeSwapPictureIndices() {
  let picIdx = 1;
  const map = new Map();
  for (const ch of swapChars) {
    if (ch.selected && ch.file && picIdx <= 9) {
      map.set(ch.id, picIdx++);
    }
  }
  return map;
}

function buildSwapPrompt(force = false) {
  if (!force && !$("autoSyncSwapPrompt").checked) return;
  const picMap = computeSwapPictureIndices();
  const sentences = [];
  const keptCharacters = [];
  for (const ch of swapChars) {
    const desc = (ch.description || ch.label || "the character").trim();
    if (!ch.selected) {
      if (desc) keptCharacters.push(desc);
      continue;
    }
    const picNum = picMap.get(ch.id);
    if (!picNum) continue;
    const scope = $("swapScope").value;
    let action;
    if (scope === "identity") {
      action = `Replace the face and identity of ${desc} in <Video 1> with the person in <Picture ${picNum}>. Keep the reference person's exact face and hair while preserving the original clothing from <Video 1>`;
    } else if (scope === "outfit") {
      action = `Replace ${desc} in <Video 1> with the character in <Picture ${picNum}>`;
    } else {
      action = `Replace ${desc} in <Video 1> with the character in <Picture ${picNum}>. Keep the reference character's exact face, hair, and clothing`;
    }
    if (ch.note && ch.note.trim()) {
      action += ` (${ch.note.trim()})`;
    }
    sentences.push(`${action}.`);
  }
  if (sentences.length === 0) return;

  const perfParts = [];
  if ($("optKeepPose").checked) perfParts.push("body pose, gestures, timing, and movement");
  if ($("optKeepExpression").checked) perfParts.push("head turns, gaze, and facial expression");
  if (perfParts.length > 0) {
    sentences.push(`Follow the source performance's ${perfParts.join(", and ")} from <Video 1>.`);
  }

  const sceneParts = [];
  if ($("optKeepCamera").checked) sceneParts.push("camera movement, angle, and framing");
  if ($("optKeepLighting").checked) sceneParts.push("scene lighting and shadows");
  if ($("optKeepBackground").checked) sceneParts.push("background, props, and environment");
  if ($("optKeepOcclusion").checked) sceneParts.push("natural occlusions and object interactions");
  if ($("optKeepOthers").checked) {
    if (keptCharacters.length > 0) {
      sceneParts.push(`${keptCharacters.join(" and ")} and all other people in <Video 1>`);
    } else {
      sceneParts.push("all other unswapped people in <Video 1>");
    }
  }
  if (sceneParts.length > 0) {
    sentences.push(`Preserve the ${sceneParts.join(", ")} unchanged.`);
  }
  if ($("optHighRealism").checked) {
    sentences.push("Photorealistic seamless blending with consistent character identity across every frame.");
  }

  let promptText = sentences.join(" ");

  const audioMode = $("swapAudioMode").value;
  if (audioMode === "silent") {
    promptText += " Silent video with no singing, speech, or music.";
  } else if (audioMode === "custom") {
    const audioNote = $("swapAudioNote").value.trim();
    if (audioNote) promptText += ` Audio: ${audioNote}.`;
  } else if (audioMode === "preserve") {
    promptText += " Preserve the original audio from <Video 1>.";
  }

  const extra = $("swapExtraPrompt").value.trim();
  if (extra) {
    promptText += ` ${extra}`;
  }

  $("prompt").value = promptText;
}

function effectiveSwapFile(ch) {
  if ($("optAutoFaceCrop") && $("optAutoFaceCrop").checked && ch.croppedFile) {
    return ch.croppedFile;
  }
  return ch.rawFile || ch.file || null;
}

function effectiveSwapThumbUrl(ch) {
  if ($("optAutoFaceCrop") && $("optAutoFaceCrop").checked && ch.croppedUrl) {
    return ch.croppedUrl;
  }
  return ch.url || null;
}

async function maybeCropCharacterFace(ch) {
  const srcFile = ch.rawFile || ch.file;
  if (!srcFile) return;
  ch.cropAttempted = true;
  if (!$("optAutoFaceCrop") || !$("optAutoFaceCrop").checked) return;
  try {
    const form = new FormData();
    form.append("image", srcFile);
    const resp = await fetch("/api/crop-face", { method: "POST", body: form });
    if (!resp.ok) return;
    const data = await resp.json();
    if (!data || !data.cropped || !data.image_b64) return;
    const bin = atob(data.image_b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const baseName = (srcFile.name || "ref").replace(/\.[^.]+$/, "");
    const croppedFile = new File([bytes], `${baseName}_face.png`, { type: "image/png" });
    if (ch.croppedUrl) URL.revokeObjectURL(ch.croppedUrl);
    ch.croppedFile = croppedFile;
    ch.croppedUrl = URL.createObjectURL(croppedFile);
    ch.faceCropRatio = data.face_area_ratio;
    renderSwapChars();
  } catch {}
}

function renderSwapChars() {
  const container = $("swapCharList");
  container.innerHTML = "";
  const picMap = computeSwapPictureIndices();

  swapChars.forEach((ch, idx) => {
    const card = document.createElement("div");
    card.className = "char-card" + (ch.selected ? " selected" : "");

    const head = document.createElement("div");
    head.className = "char-head";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = ch.selected;
    cb.title = "Select this character to swap";
    cb.onchange = () => {
      ch.selected = cb.checked;
      renderSwapChars();
      buildSwapPrompt();
    };

    const labelInput = document.createElement("input");
    labelInput.type = "text";
    labelInput.value = ch.label;
    labelInput.placeholder = `Character ${idx + 1} name/role`;
    labelInput.style.flex = "1";
    labelInput.oninput = () => {
      ch.label = labelInput.value;
      buildSwapPrompt();
    };

    const picNum = picMap.get(ch.id);
    const badge = document.createElement("span");
    badge.className = "ref-tag";
    badge.textContent = picNum ? `<Picture ${picNum}>` : (ch.selected ? "Needs image" : "Skipped");

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "mini-btn del";
    delBtn.textContent = "×";
    delBtn.title = "Remove character";
    delBtn.onclick = () => {
      if (ch.url) URL.revokeObjectURL(ch.url);
      if (ch.croppedUrl) URL.revokeObjectURL(ch.croppedUrl);
      swapChars = swapChars.filter((item) => item.id !== ch.id);
      renderSwapChars();
      buildSwapPrompt();
    };
    const cropBtn = document.createElement("button");
    cropBtn.type = "button";
    cropBtn.className = "mini-btn";
    cropBtn.textContent = "Crop";
    cropBtn.title = "Select/re-crop this character from a video frame";
    cropBtn.onclick = () => openFramePicker(ch.id);
    head.append(cb, labelInput, badge, cropBtn, delBtn);

    const sourceRow = document.createElement("div");
    sourceRow.style.cssText = "display:flex;align-items:center;gap:10px;";
    if (ch.sourceThumbUrl) {
      const srcWrap = document.createElement("div");
      srcWrap.style.cssText = "display:flex;flex-direction:column;align-items:center;gap:2px;flex-shrink:0;";
      const srcImg = document.createElement("img");
      srcImg.className = "char-thumb";
      srcImg.style.display = "block";
      srcImg.src = ch.sourceThumbUrl;
      srcImg.title = "Character frame from source video";
      const srcCap = document.createElement("span");
      srcCap.className = "small-note";
      srcCap.textContent = "In video";
      srcWrap.append(srcImg, srcCap);
      sourceRow.appendChild(srcWrap);
    }

    const descInput = document.createElement("input");
    descInput.type = "text";
    descInput.style.flex = "1";
    descInput.value = ch.description;
    descInput.placeholder = "Describe this character in <Video 1> (e.g. man in blue jacket on the left)";
    descInput.oninput = () => {
      ch.description = descInput.value;
      buildSwapPrompt();
    };
    sourceRow.appendChild(descInput);

    const uploadBox = document.createElement("div");
    uploadBox.className = "char-upload";
    const thumb = document.createElement("img");
    thumb.className = "char-thumb";
    const thumbUrl = effectiveSwapThumbUrl(ch);
    if (thumbUrl) {
      thumb.src = thumbUrl;
      thumb.style.display = "block";
    }
    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.accept = "image/png,image/jpeg,image/webp";
    fileInput.style.display = "none";
    fileInput.onchange = (ev) => {
      const f = ev.target.files[0];
      if (!f) return;
      if (ch.url) URL.revokeObjectURL(ch.url);
      if (ch.croppedUrl) URL.revokeObjectURL(ch.croppedUrl);
      ch.file = f;
      ch.rawFile = f;
      ch.croppedFile = null;
      ch.croppedUrl = null;
      ch.cropAttempted = false;
      ch.url = URL.createObjectURL(f);
      ch.selected = true;
      renderSwapChars();
      buildSwapPrompt();
      maybeCropCharacterFace(ch);
    };

    const uploadInfo = document.createElement("div");
    uploadInfo.style.cssText = "flex:1;min-width:0;";
    const uploadTitle = document.createElement("div");
    uploadTitle.className = "ref-name";
    const shownFile = effectiveSwapFile(ch);
    uploadTitle.textContent = shownFile ? `New character: ${shownFile.name}` : "Upload replacement character image";
    const uploadHint = document.createElement("div");
    uploadHint.className = "small-note";
    const cropNote = ($("optAutoFaceCrop") && $("optAutoFaceCrop").checked && ch.croppedFile) ? " · Face close-up applied" : "";
    uploadHint.textContent = (picNum ? `Mapped to <Picture ${picNum}>` : "PNG, JPEG, or WebP") + cropNote;
    uploadInfo.append(uploadTitle, uploadHint);

    const uploadBtn = document.createElement("button");
    uploadBtn.type = "button";
    uploadBtn.className = "mini-btn";
    uploadBtn.textContent = ch.file ? "Change" : "Upload Image";
    uploadBtn.onclick = () => fileInput.click();

    uploadBox.append(thumb, fileInput, uploadInfo, uploadBtn);
    if (ch.file) {
      const clrImgBtn = document.createElement("button");
      clrImgBtn.type = "button";
      clrImgBtn.className = "mini-btn del";
      clrImgBtn.textContent = "Clear";
      clrImgBtn.onclick = () => {
        if (ch.url) URL.revokeObjectURL(ch.url);
        if (ch.croppedUrl) URL.revokeObjectURL(ch.croppedUrl);
        ch.file = null;
        ch.rawFile = null;
        ch.croppedFile = null;
        ch.croppedUrl = null;
        ch.cropAttempted = false;
        ch.url = null;
        renderSwapChars();
        buildSwapPrompt();
      };
      uploadBox.appendChild(clrImgBtn);
    }

    const noteInput = document.createElement("input");
    noteInput.type = "text";
    noteInput.value = ch.note || "";
    noteInput.placeholder = "Optional per-character swap note (e.g. wearing sunglasses, smiling)";
    noteInput.oninput = () => {
      ch.note = noteInput.value;
      buildSwapPrompt();
    };

    card.append(head, sourceRow, uploadBox, noteInput);
    container.appendChild(card);
  });
}

function addSwapCharacter(data = {}) {
  const id = `char_${nextCharSeq++}`;
  swapChars.push({
    id,
    selected: data.selected !== undefined ? data.selected : true,
    label: data.label || `Character ${swapChars.length + 1}`,
    description: data.description || "",
    note: data.note || "",
    sourceThumbUrl: data.sourceThumbUrl || null,
    file: null,
    url: null,
  });
  renderSwapChars();
}

$("addManualCharBtn").onclick = () => addSwapCharacter();
$("clearCharsBtn").onclick = () => {
  for (const ch of swapChars) {
    if (ch.url) URL.revokeObjectURL(ch.url);
  }
  swapChars = [];
  renderSwapChars();
  $("detectStatus").textContent = "Character list cleared.";
};

async function extractVideoFrames(videoEl, maxFrames = 4) {
  if (!videoEl.src) throw new Error("No video loaded.");
  if (videoEl.readyState < 1) {
    await new Promise((resolve, reject) => {
      const onLoaded = () => { cleanup(); resolve(); };
      const onErr = () => { cleanup(); reject(new Error("Could not decode video metadata.")); };
      const cleanup = () => {
        videoEl.removeEventListener("loadedmetadata", onLoaded);
        videoEl.removeEventListener("error", onErr);
      };
      videoEl.addEventListener("loadedmetadata", onLoaded);
      videoEl.addEventListener("error", onErr);
    });
  }
  const duration = Number.isFinite(videoEl.duration) && videoEl.duration > 0 ? videoEl.duration : 1;
  const vw = videoEl.videoWidth || 512;
  const vh = videoEl.videoHeight || 512;
  const scale = Math.min(1, 640 / Math.max(vw, vh));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(64, Math.round(vw * scale));
  canvas.height = Math.max(64, Math.round(vh * scale));
  const ctx = canvas.getContext("2d");
  const frames = [];
  const prevTime = videoEl.currentTime;
  for (let i = 0; i < maxFrames; i++) {
    const t = maxFrames === 1 ? 0 : (duration * (i + 0.5)) / maxFrames;
    await new Promise((resolve) => {
      const onSeek = () => { videoEl.removeEventListener("seeked", onSeek); resolve(); };
      videoEl.addEventListener("seeked", onSeek);
      videoEl.currentTime = Math.min(duration - 0.01, Math.max(0, t));
    });
    ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
    frames.push(canvas.toDataURL("image/jpeg", 0.8));
  }
  try { videoEl.currentTime = prevTime; } catch (_) {}
  return frames;
}

function normalizeBbox(rawBbox, imgW = 0, imgH = 0) {
  if (!rawBbox) return null;
  let nums = null;
  if (Array.isArray(rawBbox) && rawBbox.length === 4) {
    nums = rawBbox.map((v) => Number(v));
  } else if (typeof rawBbox === "object") {
    const x1 = rawBbox.x1 ?? rawBbox.xmin ?? rawBbox.left;
    const y1 = rawBbox.y1 ?? rawBbox.ymin ?? rawBbox.top;
    const x2 = rawBbox.x2 ?? rawBbox.xmax ?? rawBbox.right;
    const y2 = rawBbox.y2 ?? rawBbox.ymax ?? rawBbox.bottom;
    if (x1 !== undefined && y1 !== undefined && x2 !== undefined && y2 !== undefined) {
      nums = [Number(x1), Number(y1), Number(x2), Number(y2)];
    }
  }
  if (!nums || nums.some((v) => !Number.isFinite(v))) return null;
  const maxVal = Math.max(...nums);
  let scaleX = 1000;
  let scaleY = 1000;
  if (maxVal <= 1.05) {
    scaleX = 1;
    scaleY = 1;
  } else if (maxVal > 1005 && imgW > 0 && imgH > 0) {
    scaleX = imgW;
    scaleY = imgH;
  }
  const x1 = Math.max(0, Math.min(1, nums[0] / scaleX));
  const y1 = Math.max(0, Math.min(1, nums[1] / scaleY));
  const x2 = Math.max(0, Math.min(1, nums[2] / scaleX));
  const y2 = Math.max(0, Math.min(1, nums[3] / scaleY));
  if (x2 <= x1 || y2 <= y1) return null;
  return [x1, y1, x2, y2];
}

async function cropCharacterFromFrame(frameUrl, rawBbox) {
  if (!frameUrl) return null;
  if (!rawBbox) return frameUrl;
  return await new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      const norm = normalizeBbox(rawBbox, img.width, img.height);
      if (!norm) {
        resolve(frameUrl);
        return;
      }
      let [x1, y1, x2, y2] = norm;
      const padX = (x2 - x1) * 0.12;
      const padY = (y2 - y1) * 0.12;
      x1 = Math.max(0, x1 - padX);
      y1 = Math.max(0, y1 - padY);
      x2 = Math.min(1, x2 + padX);
      y2 = Math.min(1, y2 + padY);
      const sx = Math.floor(x1 * img.width);
      const sy = Math.floor(y1 * img.height);
      const sw = Math.max(16, Math.ceil((x2 - x1) * img.width));
      const sh = Math.max(16, Math.ceil((y2 - y1) * img.height));
      const canvas = document.createElement("canvas");
      canvas.width = sw;
      canvas.height = sh;
      canvas.getContext("2d").drawImage(img, sx, sy, sw, sh, 0, 0, sw, sh);
      resolve(canvas.toDataURL("image/jpeg", 0.85));
    };
    img.onerror = () => resolve(frameUrl);
    img.src = frameUrl;
  });
}

let pickerImg = null;
let pickerDragStart = null;
let pickerDragCurr = null;

function drawPickerCanvas() {
  const canvas = $("cropCanvas");
  if (!pickerImg) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(pickerImg, 0, 0, canvas.width, canvas.height);
  if (pickerDragStart && pickerDragCurr) {
    const x = Math.min(pickerDragStart.x, pickerDragCurr.x);
    const y = Math.min(pickerDragStart.y, pickerDragCurr.y);
    const w = Math.abs(pickerDragCurr.x - pickerDragStart.x);
    const h = Math.abs(pickerDragCurr.y - pickerDragStart.y);
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "rgba(59, 130, 246, 0.2)";
    ctx.fillRect(x, y, w, h);
  }
}

function selectPickerFrame(idx) {
  if (!lastExtractedFrames.length) return;
  pickerFrameIdx = Math.max(0, Math.min(lastExtractedFrames.length - 1, idx));
  const strip = $("frameStrip");
  Array.from(strip.children).forEach((el, i) => {
    el.className = i === pickerFrameIdx ? "frame-thumb active" : "frame-thumb";
  });
  const img = new Image();
  img.onload = () => {
    pickerImg = img;
    const canvas = $("cropCanvas");
    canvas.width = img.width;
    canvas.height = img.height;
    pickerDragStart = null;
    pickerDragCurr = null;
    drawPickerCanvas();
  };
  img.src = lastExtractedFrames[pickerFrameIdx];
}

async function openFramePicker(targetCharId = null) {
  const videoEl = $("swapVideoPreview");
  if (!videoEl.src) {
    $("detectStatus").textContent = "Please load a source video first.";
    return;
  }
  pickerTargetCharId = targetCharId;
  if (!lastExtractedFrames.length) {
    lastExtractedFrames = await extractVideoFrames(videoEl, 6);
  }
  const strip = $("frameStrip");
  strip.innerHTML = "";
  lastExtractedFrames.forEach((url, idx) => {
    const t = document.createElement("img");
    t.src = url;
    t.className = idx === 0 ? "frame-thumb active" : "frame-thumb";
    t.onclick = () => selectPickerFrame(idx);
    strip.appendChild(t);
  });
  $("cropHint").textContent = targetCharId
    ? "Drag a box around the character to update its thumbnail."
    : "Draw a rectangle around one character at a time. Each selection adds a separate character card below.";
  $("framePicker").style.display = "block";
  selectPickerFrame(0);
}

$("pickFromFrameBtn").onclick = () => openFramePicker(null);
$("closeFramePickerBtn").onclick = () => {
  $("framePicker").style.display = "none";
  pickerTargetCharId = null;
};

function canvasCoords(canvas, evt) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: ((evt.clientX - rect.left) / rect.width) * canvas.width,
    y: ((evt.clientY - rect.top) / rect.height) * canvas.height,
  };
}

$("cropCanvas").addEventListener("mousedown", (evt) => {
  if (!pickerImg) return;
  pickerDragStart = canvasCoords($("cropCanvas"), evt);
  pickerDragCurr = pickerDragStart;
  drawPickerCanvas();
});
window.addEventListener("mousemove", (evt) => {
  if (!pickerDragStart) return;
  pickerDragCurr = canvasCoords($("cropCanvas"), evt);
  drawPickerCanvas();
});
window.addEventListener("mouseup", async () => {
  if (!pickerDragStart || !pickerDragCurr || !pickerImg) return;
  const x1 = Math.min(pickerDragStart.x, pickerDragCurr.x);
  const y1 = Math.min(pickerDragStart.y, pickerDragCurr.y);
  const x2 = Math.max(pickerDragStart.x, pickerDragCurr.x);
  const y2 = Math.max(pickerDragStart.y, pickerDragCurr.y);
  pickerDragStart = null;
  pickerDragCurr = null;
  drawPickerCanvas();
  if (x2 - x1 < 12 || y2 - y1 < 12) return;

  const cw = $("cropCanvas").width;
  const ch = $("cropCanvas").height;
  const bbox = [x1 / cw, y1 / ch, x2 / cw, y2 / ch];
  const thumbUrl = await cropCharacterFromFrame(lastExtractedFrames[pickerFrameIdx], bbox);
  const cx = (x1 + x2) / (2 * cw);
  const posLabel = cx < 0.35 ? "on the left" : (cx > 0.65 ? "on the right" : "in the center");

  if (pickerTargetCharId) {
    const target = swapChars.find((c) => c.id === pickerTargetCharId);
    if (target) {
      target.sourceThumbUrl = thumbUrl;
      renderSwapChars();
    }
    $("framePicker").style.display = "none";
    pickerTargetCharId = null;
  } else {
    addSwapCharacter({
      selected: true,
      label: `Character ${swapChars.length + 1}`,
      description: `the person ${posLabel}`,
      sourceThumbUrl: thumbUrl,
    });
    buildSwapPrompt();
  }
});

$("detectCharsBtn").onclick = async () => {
  const videoEl = $("swapVideoPreview");
  if (!videoEl.src) {
    $("detectStatus").textContent = "Please load a source video first.";
    return;
  }
  $("detectCharsBtn").disabled = true;
  $("detectStatus").textContent = "Extracting video frames and separating characters...";
  try {
    const frames = await extractVideoFrames(videoEl, 6);
    lastExtractedFrames = frames;
    const resp = await fetch("/api/detect-characters", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        frames,
        detector_mode: $("detectorMode").value,
        vision_url: $("visionUrl").value.trim(),
        vision_model: $("visionModel").value.trim(),
      }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    const detected = Array.isArray(data.characters) ? data.characters : [];
    if (detected.length === 0) {
      $("detectStatus").textContent = "No characters auto-detected. Drag boxes on the frame below to separate each character.";
      openFramePicker(null);
      return;
    }
    for (const ch of swapChars) { if (ch.url) URL.revokeObjectURL(ch.url); }
    swapChars = [];
    for (const item of detected) {
      const fIdx = Number.isInteger(item.frame_index) && item.frame_index >= 0 && item.frame_index < frames.length
        ? item.frame_index
        : 0;
      const thumbUrl = await cropCharacterFromFrame(frames[fIdx], item.bbox || item.bbox_2d);
      addSwapCharacter({
        selected: true,
        label: item.label || item.name || "Character",
        description: item.description || item.appearance || "",
        sourceThumbUrl: thumbUrl,
      });
    }
    const via = data.detector ? ` (${data.detector})` : "";
    $("detectStatus").textContent = `Detected ${detected.length} character(s) across ${frames.length} frames${via}. Use 'Crop' or 'Select Characters from Frame' to refine.`;
    buildSwapPrompt();
  } catch (err) {
    $("detectStatus").textContent = `Auto-detection unavailable (${err.message}). Drag boxes on the frame below to separate each character.`;
    openFramePicker(null);
  } finally {
    $("detectCharsBtn").disabled = false;
  }
};

$("swapAudioMode").onchange = () => {
  $("swapAudioNoteWrap").style.display = $("swapAudioMode").value === "custom" ? "block" : "none";
  buildSwapPrompt();
};
$("buildSwapPromptBtn").onclick = (e) => {
  e.preventDefault();
  e.stopPropagation();
  buildSwapPrompt(true);
};
for (const id of [
  "swapScope", "optKeepOthers", "optKeepPose", "optKeepCamera", "optKeepLighting",
  "optKeepBackground", "optKeepExpression", "optKeepOcclusion",
  "optHighRealism", "swapAudioNote", "swapExtraPrompt"
]) {
  $(id).addEventListener("change", () => buildSwapPrompt());
  $(id).addEventListener("input", () => buildSwapPrompt());
}
$("optAutoFaceCrop").addEventListener("change", () => {
  if ($("optAutoFaceCrop").checked) {
    for (const ch of swapChars) {
      if ((ch.rawFile || ch.file) && !ch.cropAttempted) {
        maybeCropCharacterFace(ch);
      }
    }
  }
  renderSwapChars();
});

function formatDuration(ms) {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  const pad = (n) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

function updateTimingStatus() {
  if (!activeJobId || !jobStartMs) return;
  const elapsedMs = Date.now() - jobStartMs;
  const elapsedStr = formatDuration(elapsedMs);
  let etaStr = "calculating...";
  if (lastProgress > 0 && lastProgress < 100) {
    const etaMs = (elapsedMs * (100 - lastProgress)) / lastProgress;
    etaStr = `~${formatDuration(etaMs)}`;
  }
  $("statusBar").textContent = `${lastStatusText} | Elapsed: ${elapsedStr} | ETA: ${etaStr}`;
}

function startElapsedTimer() {
  stopElapsedTimer();
  jobStartMs = Date.now();
  elapsedTimer = setInterval(updateTimingStatus, 1000);
}

function stopElapsedTimer() {
  if (elapsedTimer) {
    clearInterval(elapsedTimer);
    elapsedTimer = null;
  }
}

function renderRefList() {
  const container = $("refList");
  container.innerHTML = "";
  refItems.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "ref-item";
    const img = document.createElement("img");
    img.src = item.url;
    const info = document.createElement("div");
    info.className = "ref-info";
    const tag = document.createElement("div");
    tag.className = "ref-tag";
    tag.textContent = `<Picture ${idx + 1}>`;
    const name = document.createElement("div");
    name.className = "ref-name";
    name.textContent = item.file.name;
    info.append(tag, name);

    const btns = document.createElement("div");
    btns.className = "ref-btns";
    const up = document.createElement("button");
    up.type = "button";
    up.className = "mini-btn";
    up.textContent = "↑";
    up.disabled = idx === 0;
    up.onclick = () => {
      [refItems[idx - 1], refItems[idx]] = [refItems[idx], refItems[idx - 1]];
      renderRefList();
    };
    const down = document.createElement("button");
    down.type = "button";
    down.className = "mini-btn";
    down.textContent = "↓";
    down.disabled = idx === refItems.length - 1;
    down.onclick = () => {
      [refItems[idx + 1], refItems[idx]] = [refItems[idx], refItems[idx + 1]];
      renderRefList();
    };
    const del = document.createElement("button");
    del.type = "button";
    del.className = "mini-btn del";
    del.textContent = "×";
    del.onclick = () => {
      URL.revokeObjectURL(item.url);
      refItems.splice(idx, 1);
      renderRefList();
    };
    btns.append(up, down, del);
    row.append(img, info, btns);
    container.appendChild(row);
  });
  if (typeof updateFaceRefineWarning === "function") updateFaceRefineWarning();
}

$("addRefBtn").onclick = () => $("refPicker").click();
$("refPicker").onchange = (e) => {
  const files = Array.from(e.target.files || []);
  for (const file of files) {
    if (refItems.length >= 9) break;
    refItems.push({ file, url: URL.createObjectURL(file) });
  }
  e.target.value = "";
  renderRefList();
};
$("clearRefBtn").onclick = () => {
  for (const item of refItems) URL.revokeObjectURL(item.url);
  refItems = [];
  renderRefList();
};

let lorasLoaded = false;
let loraUserModified = false;

function maybeAutoSelectSwapLora() {
  if (activeTab !== "swap" || loraUserModified || !lorasLoaded) return;
  const rows = $("loraList").children;
  if (!rows.length) return;
  let anyChecked = false;
  let preferredRow = null;
  let fallbackRow = null;
  for (const row of rows) {
    const cb = row.querySelector("input[type=checkbox]");
    if (cb && cb.checked) {
      anyChecked = true;
      break;
    }
    const lower = (row.dataset.loraName || "").toLowerCase();
    if (!preferredRow && lower.includes("h3_character_swap_v1.5")) {
      preferredRow = row;
    } else if (!fallbackRow && lower.includes("character_swap")) {
      fallbackRow = row;
    }
  }
  const target = !anyChecked ? (preferredRow || fallbackRow) : null;
  if (target) {
    const cb = target.querySelector("input[type=checkbox]");
    const sc = target.querySelector("input[type=number]");
    if (cb) cb.checked = true;
    if (sc) sc.value = "1.0";
  }
}

async function loadLoras() {
  if (lorasLoaded) return;
  try {
    const r = await fetch("/v1/videos/loras");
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
    $("loraLabel").textContent = `LoRA Adapters (${list.length})`;
    $("loraFilter").oninput = () => {
      const q = $("loraFilter").value.trim().toLowerCase();
      for (const row of wrap.children) {
        const name = (row.dataset.loraName || "").toLowerCase();
        row.style.display = !q || name.includes(q) ? "flex" : "none";
      }
    };
    for (const item of list) {
      const name = item.name;
      if (!name) continue;
      const row = document.createElement("div");
      row.dataset.loraName = name;
      row.style.cssText = "display:flex; align-items:center; gap:8px; background:var(--panel-2); border:1px solid var(--border); border-radius:8px; padding:6px 10px;";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.style.width = "auto";
      cb.dataset.loraName = name;
      cb.checked = false;
      cb.onchange = () => { loraUserModified = true; };
      const lbl = document.createElement("span");
      lbl.textContent = name;
      lbl.style.cssText = "flex:1; font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;";
      const sc = document.createElement("input");
      sc.type = "number";
      sc.step = "0.05";
      sc.min = "-10";
      sc.max = "10";
      sc.value = "1.0";
      sc.style.width = "72px";
      sc.title = "LoRA scale";
      sc.oninput = () => { loraUserModified = true; };
      row.append(cb, lbl, sc);
      wrap.appendChild(row);
    }
    maybeAutoSelectSwapLora();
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
      out.push({ name: cb.dataset.loraName, scale: parseFloat(sc.value) || 1.0 });
    }
  }
  return out;
}

let s3CorrectorDefault = false;
let s3CorrectorInfoLoaded = false;

async function loadVideoModelCapabilities() {
  if (s3CorrectorInfoLoaded) return;
  try {
    const r = await fetch("/v1/models");
    if (!r.ok) return;
    const data = await r.json();
    const models = Array.isArray(data && data.data) ? data.data : [];
    const rootModel = models.find((m) => m && m.capability === "video" && !m.root) || models.find((m) => m && m.capability === "video");
    if (!rootModel) return;
    s3CorrectorInfoLoaded = true;
    const isSulphur = Boolean(rootModel.is_sulphur);
    s3CorrectorDefault = Boolean(rootModel.s3_corrector_default);
    const available = Boolean(rootModel.s3_corrector_available);
    const disabledByCli = Boolean(rootModel.s3_corrector_disabled_by_cli);
    const cb = $("s3Corrector");
    if (cb && cb.dataset.touched !== "1") {
      cb.checked = s3CorrectorDefault;
    }
    const note = $("s3CorrectorStatus");
    if (note) {
      if (isSulphur) {
        if (s3CorrectorDefault) {
          note.textContent = available
            ? "Sulphur-3 detected: S3 Corrector is enabled by default."
            : "Sulphur-3 detected: S3 Corrector is enabled by default (place s3_corrector.safetensors in model folder).";
        } else if (disabledByCli) {
          note.textContent = "Sulphur-3 detected: disabled by default via --no-s3-corrector (toggle above to re-enable).";
        } else {
          note.textContent = "Sulphur-3 detected: S3 Corrector currently off by default.";
        }
      } else if (s3CorrectorDefault) {
        note.textContent = "S3 Corrector enabled via --s3-corrector.";
      } else if (available) {
        note.textContent = "Standard H3 model: s3_corrector.safetensors found (toggle above to enable).";
      } else {
        note.textContent = "Standard H3 model: S3 Corrector inactive unless Sulphur-3 is served.";
      }
    }
  } catch (_) {}
}

async function pollHealth() {
  try {
    const r = await fetch("/ready");
    if (r.ok) {
      $("healthDot").className = "dot ok";
      $("healthText").textContent = "Server ready";
      loadLoras();
      loadVideoModelCapabilities();
    } else {
      $("healthDot").className = "dot";
      $("healthText").textContent = "Loading model...";
    }
  } catch (_) {
    $("healthDot").className = "dot err";
    $("healthText").textContent = "Server offline";
  }
}
pollHealth();
setInterval(pollHealth, 3000);

function setBusy(isBusy, isPaused = false) {
  $("runBtn").disabled = false;
  $("runBtn").textContent = tabRunLabel();
  $("pauseBtn").style.display = (isBusy && !isPaused) ? "inline-block" : "none";
  $("resumeBtn").style.display = isPaused ? "inline-block" : "none";
  $("cancelBtn").style.display = (isBusy || isPaused) ? "inline-block" : "none";
  $("progressWrap").style.display = (isBusy || isPaused) ? "block" : "none";
}

const DEFAULT_NEGATIVE_PROMPT = "duplicate person, extra limbs, extra fingers, fused bodies, deformed anatomy, distorted face, waxy plastic skin, blurry, out of focus, low quality, worst quality, artifacts, watermark, text, overexposed, flickering";

function closeVideoDetailDialog() {
  $("videoDetailModal").style.display = "none";
  for (const v of $("videoDetailModal").querySelectorAll("video")) {
    try { v.pause(); } catch (_) {}
  }
  $("detailVideoWrap").innerHTML = "";
  if ($("detailInputsGrid")) $("detailInputsGrid").innerHTML = "";
  if ($("detailInputsWrap")) $("detailInputsWrap").style.display = "none";
}
$("closeVideoDetailBtn").onclick = closeVideoDetailDialog;
$("videoDetailModal").onclick = (e) => {
  if (e.target === $("videoDetailModal")) closeVideoDetailDialog();
};

function formatUpscaleModeLabel(mode) {
  if (mode === "seedvr2-3b") return "SeedVR2 3B";
  if (mode === "seedvr2-7b") return "SeedVR2 7B";
  if (mode === "quality") return "Quality AI (Real-ESRGAN)";
  if (mode === "fast") return "Fast AI (ESPCN)";
  return mode || "-";
}

function formatResultFileRole(field, params) {
  if (field === "first_frame") {
    return params && params.chain_last_frame ? "First Frame (Chained)" : "First Frame";
  }
  if (field === "last_frame") return "Last Frame";
  if (field === "reference_video_0") return "Source Video <Video 1>";
  if (field && field.startsWith("reference_")) {
    const idx = parseInt(field.slice("reference_".length), 10);
    if (Number.isFinite(idx)) return `Reference <Picture ${idx + 1}>`;
  }
  return field || "Attachment";
}

function openVideoDetailDialog(job, promptText, preset, resId = "") {
  const res = resId ? (resultsById[resId] || null) : null;
  const activeJob = (res && res.job) ? res.job : (job || {});
  const activePrompt = (res && res.prompt !== undefined) ? res.prompt : (promptText || "");
  const activePreset = (res && res.preset !== undefined) ? res.preset : (preset || "");
  const params = (res && res.params && typeof res.params === "object") ? res.params : null;

  const contentUrl = activeJob.content_url || `/v1/videos/${encodeURIComponent(activeJob.id)}/content`;
  const wrap = $("detailVideoWrap");
  wrap.innerHTML = "";
  if (activeJob.output_format === "mp4") {
    const video = document.createElement("video");
    video.controls = true;
    video.autoplay = false;
    video.loop = true;
    video.style.cssText = "width:100%;max-height:460px;border-radius:8px;background:#000;display:block;";
    video.src = contentUrl;
    wrap.appendChild(video);
  } else {
    const note = document.createElement("div");
    note.style.padding = "16px";
    note.textContent = `Dev output (${activeJob.output_format}) ready for download.`;
    wrap.appendChild(note);
  }

  $("detailPrompt").textContent = activePrompt || "";
  const negPrompt = String((params && params.negative_prompt !== undefined ? params.negative_prompt : activeJob.negative_prompt) || "").trim();
  if (negPrompt && negPrompt !== DEFAULT_NEGATIVE_PROMPT) {
    $("detailNegPrompt").textContent = negPrompt;
    $("detailNegWrap").style.display = "block";
  } else {
    $("detailNegWrap").style.display = "none";
  }

  const grid = $("detailMetaGrid");
  grid.innerHTML = "";
  const addRow = (k, v, fullWidth = false) => {
    const cell = document.createElement("div");
    if (fullWidth) cell.style.gridColumn = "1 / -1";
    const lbl = document.createElement("div");
    lbl.className = "detail-label";
    lbl.textContent = k;
    const val = document.createElement("div");
    val.style.wordBreak = "break-word";
    val.textContent = v;
    cell.append(lbl, val);
    grid.appendChild(cell);
  };

  const tab = (params && params.tab) ? String(params.tab) : (activeJob.upscale_task_id ? "upscale" : "gen");
  const isUpscale = tab === "upscale" || Boolean(activeJob.upscale_task_id);
  const isFaceRefineOnly = tab === "face_refine";
  const outFormat = String((params && params.output_format) || activeJob.output_format || "mp4");

  addRow("Name / File", `${activeJob.name || activeJob.id}.${outFormat}`);
  if (tab !== "gen") {
    addRow("Mode", queueTabLabel(tab));
  }

  if (isUpscale) {
    const p = params || {};
    const outSize = activeJob.size || "-";
    if (p.source_size && p.source_size !== outSize) {
      addRow("Source Resolution", p.source_size);
    }
    addRow("Output Resolution", outSize);
    addRow("Duration", `${activeJob.seconds || "-"}s`);
    if (activeJob.elapsed) addRow("Time Taken", activeJob.elapsed);
    if (p.upscale_mode) addRow("Upscaler Model", formatUpscaleModeLabel(p.upscale_mode));
    if (p.upscale_target) {
      addRow("Target Resolution", p.upscale_target === "2160p" ? "4K (2160p)" : p.upscale_target);
    } else if (p.upscale_scale) {
      addRow("Scale Factor", `${p.upscale_scale}x`);
    }
    if (p.upscale_steps && Number(p.upscale_steps) > 1) {
      addRow("SeedVR2 Steps", String(p.upscale_steps));
    }
    const srcRef = p.upscale_source_file || p.upscale_source_job_id || p.upscale_source_task_id;
    if (srcRef) addRow("Source Video", srcRef);
    if (!params && activePreset) addRow("Preset / Mode", activePreset);
    if (activeJob.id) addRow("Job ID", activeJob.id);
  } else if (isFaceRefineOnly) {
    const p = params || {};
    addRow("Resolution", activeJob.size || p.size || "-");
    addRow("Duration", `${activeJob.seconds || p.seconds || "-"}s`);
    if (activeJob.elapsed) addRow("Time Taken", activeJob.elapsed);
    addRow(
      "Source Pipeline",
      p.face_refine_used_latents ? "Saved Post-Denoise Latents" : "MP4 Video (--input-video)"
    );
    const srcRef = p.face_refine_source_name || p.face_refine_source_job_id;
    if (srcRef) addRow("Source Video", srcRef);
    addRow("Face Refine Size", `${p.face_refine_size || 384}×${p.face_refine_size || 384}`);
    addRow("Face Refine Denoise", String(p.face_refine_denoise !== undefined ? p.face_refine_denoise : 0.45));
    addRow("Face Refine Steps", String(p.face_refine_steps || 6));
    if (p.seed !== undefined && p.seed !== "" && Number(p.seed) !== 42) {
      addRow("Seed", String(p.seed));
    }
    if (p.vae_fp32) addRow("FP32 3D VAE Decoder", "Enabled");
    if (activeJob.id) addRow("Job ID", activeJob.id);
  } else {
    const p = params || {};
    const genSize = String(p.size || activeJob.size || "");
    const outSize = String(activeJob.size || p.size || "");
    if (genSize && outSize && genSize !== outSize) {
      addRow("Generation Size", genSize);
      addRow("Output Size", outSize);
    } else {
      addRow("Resolution", outSize || genSize || "-");
    }
    const durVal = (p.seconds !== undefined && p.seconds !== "") ? p.seconds : activeJob.seconds;
    addRow("Duration", `${durVal || "-"}s`);
    const stepsVal = (p.steps !== undefined && p.steps !== "") ? p.steps : activeJob.steps;
    addRow("Steps", stepsVal ? String(stepsVal) : "-");
    const modelVal = p.model || activeJob.model || "-";
    addRow("Model", modelVal);
    if (activeJob.elapsed) addRow("Time Taken", activeJob.elapsed);
    if (!params && activePreset) addRow("Preset / Mode", activePreset);

    const seedVal = (p.seed !== undefined && p.seed !== null && p.seed !== "")
      ? p.seed
      : (activeJob.seed !== undefined && activeJob.seed !== null ? activeJob.seed : "");
    if (seedVal !== "" && Number(seedVal) !== 42) {
      addRow("Seed", String(seedVal));
    }
    const cfgRaw = (p.cfg_scale !== undefined && p.cfg_scale !== null)
      ? Number(p.cfg_scale)
      : (activeJob.cfg_scale !== undefined && activeJob.cfg_scale !== null ? Number(activeJob.cfg_scale) : 1.0);
    if (Number.isFinite(cfgRaw) && cfgRaw > 1.0) {
      addRow("CFG Scale", String(cfgRaw));
    }
    if (p.active_blocks !== undefined && p.active_blocks !== null && Number(p.active_blocks) !== 50) {
      addRow("Active DiT Blocks", String(p.active_blocks));
    }
    if (p.step_reuse) {
      addRow("Step Reuse", "Enabled (~2× faster)");
    }
    if (p.match_aspect) {
      addRow("Match Frame Aspect", "Enabled");
    }
    if (p.vae_fp32) {
      addRow("FP32 3D VAE Decoder", "Enabled");
    }
    if (p.ref_token_upscale === false) {
      addRow("High-Res Reference Latents", "Disabled");
    }
    addRow(
      "TeaCache",
      p.disable_teacache ? "Disabled (all 50 blocks/step)" : "Enabled (step residual cache)"
    );
    if (p.dense_attention) {
      addRow("Dense Attention", "Forced (every step)");
    }
    if (p.s3_corrector !== undefined && p.s3_corrector !== null) {
      addRow("S3 Corrector (Sulphur-3)", p.s3_corrector ? "Enabled" : "Disabled");
    }
    if (p.hf_detail_boost !== undefined && p.hf_detail_boost !== null && Math.abs(Number(p.hf_detail_boost) - 0.18) > 1e-6) {
      addRow("HF Detail Boost", String(p.hf_detail_boost));
    }
    if (p.face_refine) {
      addRow("Face RoI Refine", "Enabled");
      if (p.face_refine_size !== undefined && Number(p.face_refine_size) !== 384) {
        addRow("Face Refine Size", `${p.face_refine_size}×${p.face_refine_size}`);
      }
      if (p.face_refine_denoise !== undefined && Math.abs(Number(p.face_refine_denoise) - 0.45) > 1e-6) {
        addRow("Face Refine Denoise", String(p.face_refine_denoise));
      }
      if (p.face_refine_steps !== undefined && Number(p.face_refine_steps) !== 6) {
        addRow("Face Refine Steps", String(p.face_refine_steps));
      }
    }
    if (p.decode_audio === false) {
      addRow("Audio Decoding", "Disabled (Silent)");
    }
    if (p.chain_last_frame) {
      addRow("Chain Last Frame", p.chain_after_queue_id ? `After ${p.chain_after_queue_id}` : "Enabled");
    }
    if (p.post_upscale_target && p.post_upscale_target !== "none") {
      addRow("Post-Gen Upscale", `${p.post_upscale_target} (${formatUpscaleModeLabel(p.post_upscale_mode || "quality")})`);
    }
    if (outFormat !== "mp4") {
      addRow("Output Format", outFormat.toUpperCase());
    }
    if (p.gufo_preset && p.gufo_preset !== "exact" && !(genSize === "1344x768" && p.gufo_preset === "exact-1344x768")) {
      addRow("Gufo Preset", String(p.gufo_preset));
    }
    if (Array.isArray(p.loras) && p.loras.length > 0) {
      const loraText = p.loras.map((l) => `${l.name} (${l.scale ?? 1.0})`).join(", ");
      addRow("LoRA Adapters", loraText, true);
    }
    if (p.extra_gufo && typeof p.extra_gufo === "object") {
      for (const [ek, ev] of Object.entries(p.extra_gufo)) {
        const valText = (typeof ev === "object" && ev !== null) ? JSON.stringify(ev) : String(ev);
        addRow(ek, valText);
      }
    }
    if (activeJob.id) addRow("Job ID", activeJob.id);
  }

  const inputsWrap = $("detailInputsWrap");
  const inputsGrid = $("detailInputsGrid");
  if (inputsWrap && inputsGrid) {
    inputsGrid.innerHTML = "";
    const rawFiles = (res && Array.isArray(res.attached_files)) ? res.attached_files : [];
    const fieldOrder = (f) => {
      const fld = String(f.field || "");
      if (fld === "first_frame") return 0;
      if (fld === "last_frame") return 1;
      if (fld === "reference_video_0") return 2;
      if (fld.startsWith("reference_")) {
        const idx = parseInt(fld.slice("reference_".length), 10);
        return 10 + (Number.isFinite(idx) ? idx : 999);
      }
      return 1000;
    };
    const sortedFiles = [...rawFiles].sort((a, b) => fieldOrder(a) - fieldOrder(b));
    if (resId && sortedFiles.length > 0) {
      for (const f of sortedFiles) {
        const field = String(f.field || "");
        const fileName = String(f.name || field || "file");
        const fileUrl = f.url || `/api/results/${encodeURIComponent(resId)}/files/${encodeURIComponent(field)}`;
        const isVideo = field === "reference_video_0" || /\.(mp4|mov|webm|mkv)$/i.test(fileName);

        const card = document.createElement("div");
        card.className = "detail-media-card";

        const roleEl = document.createElement("div");
        roleEl.className = "detail-media-role";
        roleEl.textContent = formatResultFileRole(field, params);
        card.appendChild(roleEl);

        if (isVideo) {
          const vid = document.createElement("video");
          vid.className = "detail-media-thumb";
          vid.controls = true;
          vid.muted = true;
          vid.preload = "metadata";
          vid.src = fileUrl;
          card.appendChild(vid);
        } else {
          const link = document.createElement("a");
          link.href = fileUrl;
          link.target = "_blank";
          link.rel = "noopener";
          link.title = `Open full image: ${fileName}`;
          const img = document.createElement("img");
          img.className = "detail-media-thumb";
          img.src = fileUrl;
          img.alt = fileName;
          link.appendChild(img);
          card.appendChild(link);
        }

        const nameEl = document.createElement("div");
        nameEl.className = "detail-media-name";
        nameEl.textContent = fileName;
        nameEl.title = fileName;
        card.appendChild(nameEl);

        inputsGrid.appendChild(card);
      }
      inputsWrap.style.display = "block";
    } else {
      inputsWrap.style.display = "none";
    }
  }

  const acts = $("detailActions");
  acts.innerHTML = "";
  if (activeJob.output_format === "mp4") {
    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "btn secondary";
    upBtn.textContent = "Upscale";
    upBtn.onclick = () => {
      closeVideoDetailDialog();
      openUpscaleDialog(activeJob, activePrompt);
    };
    acts.appendChild(upBtn);

    const frBtn = document.createElement("button");
    frBtn.type = "button";
    frBtn.className = "btn secondary";
    frBtn.textContent = "Face Refine";
    frBtn.onclick = () => {
      closeVideoDetailDialog();
      openFaceRefineDialog(activeJob, activePrompt, resId);
    };
    acts.appendChild(frBtn);
  }
  const dl = document.createElement("a");
  dl.className = "btn";
  dl.style.cssText = "text-align:center;text-decoration:none;";
  dl.href = contentUrl;
  const dlBase = (activeJob.name || `${activeJob.model || $("modelName").value.trim() || "video"}-${activeJob.id}`).replace(/[^A-Za-z0-9_.-]+/g, "_");
  dl.download = `${dlBase}.${activeJob.output_format || "mp4"}`;
  dl.textContent = `Download ${String(activeJob.output_format || "mp4").toUpperCase()}`;
  acts.appendChild(dl);
  if (resId) {
    const renameWrap = document.createElement("div");
    renameWrap.style.cssText = "display:flex;gap:6px;align-items:center;flex:1 1 220px;";
    const renameInp = document.createElement("input");
    renameInp.type = "text";
    renameInp.value = activeJob.name || "";
    renameInp.placeholder = "Video name...";
    renameInp.style.cssText = "margin:0;padding:6px 8px;font-size:12px;flex:1;";
    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.className = "btn secondary";
    renameBtn.textContent = "Rename";
    renameBtn.onclick = async () => {
      const nextName = renameInp.value.trim();
      if (!nextName) { renameInp.focus(); return; }
      const resp = await fetch(`/api/results/${encodeURIComponent(resId)}/rename`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: nextName }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        alert(err.error || `HTTP ${resp.status}`);
        return;
      }
      const data = await resp.json();
      activeJob.name = data.name || nextName;
      dl.download = `${activeJob.name}.${activeJob.output_format || "mp4"}`;
      await syncQueue();
    };
    renameWrap.append(renameInp, renameBtn);
    acts.appendChild(renameWrap);

    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "btn secondary";
    regenBtn.textContent = "Regenerate";
    regenBtn.onclick = () => {
      closeVideoDetailDialog();
      openRegenerateDialog(resId);
    };
    acts.appendChild(regenBtn);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "btn danger";
    delBtn.textContent = "Remove";
    delBtn.onclick = async () => {
      await fetch(`/api/results/${encodeURIComponent(resId)}`, { method: "DELETE" });
      closeVideoDetailDialog();
      await syncQueue();
    };
    acts.appendChild(delBtn);
  }

  $("videoDetailModal").style.display = "flex";
}

function addVideoResult(job, promptText, preset, resId = "") {
  $("emptyState").style.display = "none";
  const contentUrl = job.content_url || `/v1/videos/${encodeURIComponent(job.id)}/content`;
  const item = document.createElement("div");
  item.className = "video-tile";
  if (resId) item.dataset.resultId = resId;
  item.title = "Tap to view video and all details";
  item.onclick = () => openVideoDetailDialog(job, promptText, preset, resId);

  if (job.output_format === "mp4") {
    const thumb = document.createElement("video");
    thumb.className = "video-tile-thumb";
    thumb.preload = "metadata";
    thumb.muted = true;
    thumb.autoplay = false;
    thumb.playsInline = true;
    thumb.src = contentUrl;
    item.appendChild(thumb);
  } else {
    const devBox = document.createElement("div");
    devBox.className = "video-tile-dev";
    devBox.textContent = String(job.output_format || "DEV").toUpperCase();
    item.appendChild(devBox);
  }

  const info = document.createElement("div");
  info.className = "video-tile-info";
  const p = document.createElement("div");
  p.className = "video-prompt";
  p.textContent = job.name ? `[${job.name}] ${promptText}` : promptText;
  const sub = document.createElement("div");
  sub.className = "video-sub";
  const elapsedPart = job.elapsed ? ` · took ${job.elapsed}` : "";
  sub.textContent = `${job.size} · ${job.seconds}s${elapsedPart} · ${preset}`;
  info.append(p, sub);

  const actionsWrap = document.createElement("div");
  actionsWrap.style.cssText = "display:flex;flex-wrap:wrap;gap:6px;align-items:center;flex-shrink:0;";

  const detailsBtn = document.createElement("button");
  detailsBtn.type = "button";
  detailsBtn.className = "mini-btn";
  detailsBtn.textContent = "Details";
  detailsBtn.title = "View video, generation parameters, and frame/reference images";
  detailsBtn.onclick = (e) => {
    e.stopPropagation();
    openVideoDetailDialog(job, promptText, preset, resId);
  };
  actionsWrap.appendChild(detailsBtn);

  if (job.output_format === "mp4") {
    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "mini-btn";
    upBtn.textContent = "Upscale";
    upBtn.title = "Open upscale options dialog";
    upBtn.onclick = (e) => {
      e.stopPropagation();
      openUpscaleDialog(job, promptText);
    };
    actionsWrap.appendChild(upBtn);

    const frBtn = document.createElement("button");
    frBtn.type = "button";
    frBtn.className = "mini-btn";
    frBtn.textContent = "Face Refine";
    frBtn.title = "Open Face Refine options dialog";
    frBtn.onclick = (e) => {
      e.stopPropagation();
      openFaceRefineDialog(job, promptText, resId);
    };
    actionsWrap.appendChild(frBtn);
  }

  const dl = document.createElement("a");
  dl.className = "dl";
  dl.href = contentUrl;
  dl.download = `${job.model || $("modelName").value.trim() || "video"}-${job.id}.${job.output_format || "mp4"}`;
  dl.textContent = "Download";
  dl.onclick = (e) => e.stopPropagation();
  actionsWrap.appendChild(dl);

  if (resId) {
    const regenBtn = document.createElement("button");
    regenBtn.type = "button";
    regenBtn.className = "mini-btn";
    regenBtn.textContent = "Regenerate";
    regenBtn.title = "Open parameters to edit & queue a new generation (keeps this video)";
    regenBtn.onclick = (e) => {
      e.stopPropagation();
      openRegenerateDialog(resId);
    };
    actionsWrap.appendChild(regenBtn);

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "mini-btn del";
    delBtn.textContent = "×";
    delBtn.title = "Remove from task list";
    delBtn.onclick = async (e) => {
      e.stopPropagation();
      await fetch(`/api/results/${encodeURIComponent(resId)}`, { method: "DELETE" });
      await syncQueue();
    };
    actionsWrap.appendChild(delBtn);
  }

  item.append(info, actionsWrap);
  $("gallery").prepend(item);
}

let renderedResultIds = new Set();
let resultsById = {};
let queueSyncTimer = null;

async function fetchTerminalLogs() {
  try {
    const resp = await fetch("/api/logs");
    if (!resp.ok) return;
    const data = await resp.json();
    const lines = Array.isArray(data.lines) ? data.lines : [];
    $("terminalLogCount").textContent = `${lines.length} line${lines.length === 1 ? "" : "s"}`;
    const body = $("terminalLogBody");
    const nextText = lines.length ? lines.join("\n") : "No logs yet.";
    if (body.textContent !== nextText) {
      body.textContent = nextText;
      if ($("logAutoScroll").checked) {
        body.scrollTop = body.scrollHeight;
      }
    }
  } catch (_) {}
}

$("terminalLogCard").addEventListener("toggle", () => {
  if ($("terminalLogCard").open) {
    fetchTerminalLogs();
  }
});

$("clearLogsBtn").onclick = async () => {
  await fetch("/api/logs/clear", { method: "POST" });
  fetchTerminalLogs();
};

async function syncQueue() {
  try {
    const resp = await fetch("/api/queue");
    if (!resp.ok) return;
    const data = await resp.json();
    jobQueue = Array.isArray(data.queue) ? data.queue : [];
    const queueActive = Boolean(data.queue_active);
    const pauseAfterCurrent = Boolean(data.pause_after_current);
    renderQueue();

    const active = jobQueue.find((q) => q.status === "running" || q.status === "paused") || null;
    const queuedCount = jobQueue.filter((q) => q.status === "queued").length;
    const startBtn = $("startQueueBtn");
    const pauseAfterBtn = $("pauseAfterCurrentBtn");
    if (startBtn) {
      startBtn.style.display = !queueActive ? "inline-block" : "none";
      startBtn.disabled = queuedCount === 0 && !active;
      startBtn.textContent = "Start Queue";
    }
    if (pauseAfterBtn) {
      pauseAfterBtn.style.display = (queueActive || active) ? "inline-block" : "none";
      pauseAfterBtn.textContent = pauseAfterCurrent ? "Will Pause After Current ✓" : "Pause After Current";
      pauseAfterBtn.style.borderColor = pauseAfterCurrent ? "var(--accent)" : "";
      pauseAfterBtn.style.color = pauseAfterCurrent ? "var(--accent)" : "";
    }
    if (active) {
      activeQueueItemId = active.id;
      activeJobId = active.backend_job_id || active.id;
      const isPaused = active.status === "paused";
      setBusy(!isPaused, isPaused);
      const pct = typeof active.progress === "number" ? active.progress : 0;
      lastProgress = pct;
      $("progressBar").style.width = `${pct}%`;
      lastStatusText = (active.status_text || `${active.status} (${pct}%)`)
        + (pauseAfterCurrent ? " · [Will pause queue after this video]" : "");
      if (active.started_at && !isPaused) {
        jobStartMs = active.started_at;
        updateTimingStatus();
      } else {
        $("statusBar").className = "status-bar";
        $("statusBar").textContent = lastStatusText;
      }
      if (isPaused) {
        stopElapsedTimer();
      } else if (!elapsedTimer) {
        elapsedTimer = setInterval(updateTimingStatus, 1000);
      }
    } else {
      const wasActive = Boolean(activeQueueItemId);
      activeQueueItemId = null;
      activeJobId = null;
      stopElapsedTimer();
      setBusy(false, false);
      if (wasActive) {
        $("progressBar").style.width = "100%";
        if (data.last_message) {
          $("statusBar").className = data.last_error ? "status-bar error" : "status-bar";
          $("statusBar").textContent = data.last_message;
        }
      } else if (!queueActive && queuedCount > 0) {
        $("statusBar").className = "status-bar";
        $("statusBar").textContent = `Queue paused (${queuedCount} pending). Click "Start Queue" to run.`;
      }
    }

    const results = Array.isArray(data.results) ? data.results : [];
    const activeResultIds = new Set(results.map((r) => r.id));
    for (const key of Object.keys(resultsById)) {
      if (!activeResultIds.has(key)) delete resultsById[key];
    }
    for (const tile of Array.from($("gallery").children)) {
      const rid = tile.dataset.resultId;
      if (rid && !activeResultIds.has(rid)) {
        tile.remove();
        renderedResultIds.delete(rid);
      }
    }
    for (const res of results) {
      resultsById[res.id] = res;
      if (!renderedResultIds.has(res.id)) {
        renderedResultIds.add(res.id);
        addVideoResult(res.job, res.prompt, res.preset, res.id);
      }
    }
    const useLastGenBtn = $("useLastGenFrameBtn");
    if (useLastGenBtn) {
      const hasMp4 = results.some((r) => r.job && r.job.output_format === "mp4");
      useLastGenBtn.disabled = !hasMp4;
    }
    if (results.length === 0) {
      renderedResultIds.clear();
      resultsById = {};
      $("gallery").innerHTML = "";
      $("emptyState").style.display = "block";
    }
  } catch (_) {}
}

function scheduleQueueSync() {
  if (queueSyncTimer) clearTimeout(queueSyncTimer);
  const hasActive = jobQueue.some((q) => q.status === "running" || q.status === "paused");
  queueSyncTimer = setTimeout(async () => {
    await syncQueue();
    if ($("terminalLogCard").open) {
      await fetchTerminalLogs();
    }
    scheduleQueueSync();
  }, hasActive ? 1000 : 2000);
}

let upscaleDialogCtx = null;

function syncUpscaleDialogStepsVisibility() {
  const m = $("upDlgMode").value;
  const supportsSteps = m === "seedvr2-3b" || m === "seedvr2-7b";
  $("upDlgStepsWrap").style.display = supportsSteps ? "block" : "none";
}

function openUpscaleDialog(job, promptText) {
  upscaleDialogCtx = { job, promptText };
  const label = job.name || job.id || "video";
  $("upDlgSourceNote").textContent = `Source: ${label} (${job.size || "-"}, ${job.seconds || "-"}s)`;
  const curMode = $("upscaleMode") ? $("upscaleMode").value : "quality";
  if ([...$("upDlgMode").options].some((o) => o.value === curMode)) {
    $("upDlgMode").value = curMode;
  }
  syncUpscaleDialogStepsVisibility();
  $("upscaleDialogModal").style.display = "flex";
}

function closeUpscaleDialog() {
  upscaleDialogCtx = null;
  $("upscaleDialogModal").style.display = "none";
}

$("upDlgMode").onchange = syncUpscaleDialogStepsVisibility;
$("closeUpscaleDlgBtn").onclick = closeUpscaleDialog;
$("cancelUpscaleDlgBtn").onclick = closeUpscaleDialog;
$("upscaleDialogModal").onclick = (e) => {
  if (e.target === $("upscaleDialogModal")) closeUpscaleDialog();
};
$("confirmUpscaleDlgBtn").onclick = async () => {
  if (!upscaleDialogCtx) return;
  const ctx = upscaleDialogCtx;
  const targetRes = $("upDlgTarget").value || "1080p";
  const mode = $("upDlgMode").value || "quality";
  const supportsSteps = mode === "seedvr2-3b" || mode === "seedvr2-7b";
  const steps = supportsSteps ? (parseInt($("upDlgSteps").value, 10) || 1) : 0;
  closeUpscaleDialog();
  await enqueueVideoUpscaleFromResult(ctx.job, ctx.promptText, targetRes, mode, steps);
};

async function enqueueVideoUpscaleFromResult(job, promptText, targetRes, mode, steps) {
  const normTarget = String(targetRes || "1080p").toLowerCase();
  const scale = (normTarget === "1440p" || normTarget === "2160p" || normTarget === "4k") ? 3 : 2;
  const labelRes = normTarget === "2160p" ? "4K" : normTarget;
  const baseName = job.name ? `${job.name}_${labelRes}` : "";
  try {
    const resp = await fetch("/api/queue", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tab: "upscale",
        name: baseName,
        prompt: `[Upscale ${labelRes}] ${promptText}`,
        upscale_source_job_id: job.upscale_task_id ? "" : job.id,
        upscale_source_task_id: job.upscale_task_id || "",
        upscale_target: normTarget,
        upscale_scale: scale,
        upscale_mode: mode,
        upscale_steps: steps || 0,
        size: `${labelRes} (from ${job.size})`,
        seconds: String(job.seconds || "-"),
      }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${resp.status}`);
    }
    await syncQueue();
  } catch (err) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Error: ${err.message}`;
  }
}

let faceRefineDialogCtx = null;

function revokeFrDlgObjectUrls() {
  for (const r of frDlgRefItems) {
    if (r.kind === "new" && r.url) URL.revokeObjectURL(r.url);
  }
}

function renderFrDlgRefList() {
  const container = $("frDlgRefList");
  if (!container) return;
  container.innerHTML = "";
  frDlgRefItems.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "ref-item";
    const img = document.createElement("img");
    img.src = item.url;
    const info = document.createElement("div");
    info.className = "ref-info";
    const tag = document.createElement("div");
    tag.className = "ref-tag";
    tag.textContent = item.kind === "existing" ? "Saved Ref" : "Added Ref";
    const name = document.createElement("div");
    name.className = "ref-name";
    name.textContent = item.name || item.field || `ref_${idx + 1}`;
    info.append(tag, name);
    const btns = document.createElement("div");
    btns.className = "ref-btns";
    const del = document.createElement("button");
    del.type = "button";
    del.className = "mini-btn del";
    del.textContent = "×";
    del.onclick = () => {
      if (item.kind === "new" && item.url) URL.revokeObjectURL(item.url);
      frDlgRefItems.splice(idx, 1);
      renderFrDlgRefList();
    };
    btns.appendChild(del);
    row.append(img, info, btns);
    container.appendChild(row);
  });
  if ($("frDlgRefWarning")) {
    $("frDlgRefWarning").style.display = frDlgRefItems.length === 0 ? "block" : "none";
  }
  if ($("confirmFaceRefineDlgBtn")) {
    $("confirmFaceRefineDlgBtn").disabled = frDlgRefItems.length === 0;
  }
}

function openFaceRefineDialog(job, promptText, resId = "") {
  revokeFrDlgObjectUrls();
  frDlgRefItems = [];
  const res = resId ? (resultsById[resId] || null) : null;
  const p = (res && res.params) ? res.params : {};
  const hasLatents = Boolean(res && res.has_latents);
  const hadPostUpscale = Boolean(p.post_upscale_target && p.post_upscale_target !== "none");
  faceRefineDialogCtx = { job, promptText, resId, res, hasLatents };

  const label = job.name || job.id || "video";
  if (hasLatents) {
    $("frDlgSourceNote").textContent = hadPostUpscale
      ? `Source: ${label} (${job.size || "-"}, ${job.seconds || "-"}s) — Saved post-denoise latents available (runs at native generation size) or refine upscaled MP4.`
      : `Source: ${label} (${job.size || "-"}, ${job.seconds || "-"}s) — Saved post-denoise latents found (exact pipeline without MP4 re-encode).`;
    $("frDlgModeWrap").style.display = hadPostUpscale ? "block" : "none";
    $("frDlgMode").value = "latents";
  } else {
    $("frDlgSourceNote").textContent = `Source: ${label} (${job.size || "-"}, ${job.seconds || "-"}s) — No saved latent state; will refine from MP4 (--input-video).`;
    $("frDlgModeWrap").style.display = "none";
    $("frDlgMode").value = "mp4";
  }

  const attached = (res && Array.isArray(res.attached_files)) ? res.attached_files : [];
  for (const f of attached) {
    if (String(f.field || "").startsWith("reference_") && f.field !== "reference_video_0") {
      const fileUrl = f.url || `/api/results/${encodeURIComponent(resId)}/files/${encodeURIComponent(f.field)}`;
      frDlgRefItems.push({ kind: "existing", field: f.field, name: f.name, url: fileUrl });
    }
  }
  const szVal = String(p.face_refine_size || ($("faceRefineSize") ? $("faceRefineSize").value : "384") || "384");
  if ([...$("frDlgSize").options].some((o) => o.value === szVal)) {
    $("frDlgSize").value = szVal;
  }
  $("frDlgDenoise").value = String(p.face_refine_denoise !== undefined ? p.face_refine_denoise : ($("faceRefineDenoise") ? $("faceRefineDenoise").value : "0.45"));
  $("frDlgSteps").value = String(p.face_refine_steps !== undefined ? p.face_refine_steps : ($("faceRefineSteps") ? $("faceRefineSteps").value : "6"));
  const origSeed = (p.seed !== undefined && p.seed !== "") ? p.seed : (job.seed !== undefined && job.seed !== "" ? job.seed : 42);
  $("frDlgSeed").value = String(origSeed);
  $("frDlgVaeFp32").checked = Boolean(p.vae_fp32);
  $("frDlgName").value = job.name ? `${job.name}_face_refine` : "";
  renderFrDlgRefList();
  $("faceRefineDialogModal").style.display = "flex";
}

function closeFaceRefineDialog() {
  revokeFrDlgObjectUrls();
  frDlgRefItems = [];
  faceRefineDialogCtx = null;
  $("faceRefineDialogModal").style.display = "none";
}

if ($("frDlgAddRefBtn") && $("frDlgRefPicker")) {
  $("frDlgAddRefBtn").onclick = () => $("frDlgRefPicker").click();
  $("frDlgRefPicker").onchange = (e) => {
    const files = Array.from(e.target.files || []);
    for (const file of files) {
      if (frDlgRefItems.length >= 9) break;
      frDlgRefItems.push({ kind: "new", file, name: file.name, url: URL.createObjectURL(file) });
    }
    e.target.value = "";
    renderFrDlgRefList();
  };
}
if ($("frDlgClearRefBtn")) {
  $("frDlgClearRefBtn").onclick = () => {
    revokeFrDlgObjectUrls();
    frDlgRefItems = [];
    renderFrDlgRefList();
  };
}
if ($("closeFaceRefineDlgBtn")) $("closeFaceRefineDlgBtn").onclick = closeFaceRefineDialog;
if ($("cancelFaceRefineDlgBtn")) $("cancelFaceRefineDlgBtn").onclick = closeFaceRefineDialog;
if ($("faceRefineDialogModal")) {
  $("faceRefineDialogModal").onclick = (e) => {
    if (e.target === $("faceRefineDialogModal")) closeFaceRefineDialog();
  };
}
if ($("confirmFaceRefineDlgBtn")) {
  $("confirmFaceRefineDlgBtn").onclick = async () => {
    if (!faceRefineDialogCtx || frDlgRefItems.length === 0) return;
    const ctx = faceRefineDialogCtx;
    const frSize = parseInt($("frDlgSize").value, 10) || 384;
    const frDenoiseRaw = parseFloat($("frDlgDenoise").value);
    const frDenoise = Number.isFinite(frDenoiseRaw) ? Math.min(0.95, Math.max(0.05, frDenoiseRaw)) : 0.45;
    const frSteps = Math.min(32, Math.max(2, parseInt($("frDlgSteps").value, 10) || 6));
    const frSeed = parseInt($("frDlgSeed").value, 10);
    const vaeFp32 = Boolean($("frDlgVaeFp32").checked);
    const outName = $("frDlgName").value.trim();
    const mode = ctx.hasLatents ? ($("frDlgMode").value || "latents") : "mp4";

    const keptFields = frDlgRefItems.filter((r) => r.kind === "existing").map((r) => r.field);
    const newFiles = frDlgRefItems.filter((r) => r.kind === "new" && r.file).map((r) => r.file);

    const form = new FormData();
    form.append("tab", "face_refine");
    form.append("name", outName);
    form.append("prompt", `[Face Refine ${frSize}] ${ctx.promptText || ctx.job.name || ctx.job.id}`);
    form.append("size", ctx.job.size || "512x512");
    form.append("seconds", String(ctx.job.seconds || "5"));
    form.append("model", ctx.job.model || $("modelName").value.trim() || "minimax-h3");
    form.append("face_refine_source_res_id", ctx.resId || "");
    form.append("face_refine_source_job_id", ctx.job.upscale_task_id ? "" : (ctx.job.id || ""));
    form.append("face_refine_mode", mode);
    form.append("kept_ref_fields", JSON.stringify(keptFields));
    form.append("gufo", JSON.stringify({
      face_refine: true,
      face_refine_size: frSize,
      face_refine_denoise: frDenoise,
      face_refine_steps: frSteps,
      seed: Number.isFinite(frSeed) && frSeed >= 0 ? frSeed : 42,
      vae_fp32: vaeFp32,
    }));
    newFiles.forEach((f, idx) => form.append(`reference_${idx}`, f));

    closeFaceRefineDialog();
    try {
      const resp = await fetch("/api/queue", { method: "POST", body: form });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
      await syncQueue();
      $("statusBar").className = "status-bar";
      $("statusBar").textContent = "Queued Face Refine job (kept original video in history).";
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Error: ${err.message}`;
    }
  };
}

function queueTabLabel(tab) {
  if (tab === "edit") return "Edit";
  if (tab === "swap") return "Swap";
  if (tab === "upscale") return "Upscale";
  if (tab === "face_refine") return "Face Refine";
  return "Create";
}

function renderQueue() {
  const list = $("queueList");
  list.innerHTML = "";
  $("queueCount").textContent = String(jobQueue.length);
  $("queueEmptyState").style.display = jobQueue.length === 0 ? "block" : "none";

  const queuedIndices = [];
  jobQueue.forEach((item, idx) => {
    if (item.status === "queued") queuedIndices.push(idx);
  });

  jobQueue.forEach((item, idx) => {
    const editable = item.status === "queued" || item.status === "failed";
    const row = document.createElement("div");
    row.className = "queue-item" + (item.status === "running" ? " running" : (item.status === "failed" ? " failed" : "")) + (editable ? " editable" : "");

    const main = document.createElement("div");
    main.className = "queue-main";
    main.style.cursor = "pointer";
    main.title = editable ? "Tap to edit parameters" : "Tap to view parameters (read-only while active)";
    main.onclick = () => openQueueEditDialog(item);

    const head = document.createElement("div");
    head.className = "queue-head";
    const badge = document.createElement("span");
    badge.className = "queue-badge " + item.status;
    badge.textContent = item.status === "running" ? "Generating" : (item.status === "paused" ? "Paused" : (item.status === "failed" ? "Failed" : "Queued"));
    const serialTag = document.createElement("span");
    serialTag.className = "small-note";
    serialTag.style.cssText = "font-family:monospace;font-weight:700;color:var(--text);";
    serialTag.textContent = `#${item.name || item.id}`;
    const mode = document.createElement("span");
    mode.className = "small-note";
    mode.textContent = queueTabLabel(item.tab);
    head.append(badge, serialTag, mode);

    const p = document.createElement("div");
    p.className = "queue-prompt";
    p.textContent = item.prompt;
    p.title = item.prompt;

    const sub = document.createElement("div");
    sub.className = "queue-sub";
    const stepReuse = Boolean(item.step_reuse ?? item.stepReuse);
    const upScale = item.upscale_scale ?? item.upscaleScale;
    const upMode = item.upscale_mode ?? item.upscaleMode;
    const upTarget = item.upscale_target || "";
    const upSteps = parseInt(item.upscale_steps || 0, 10) || 0;
    const upTargetLabel = upTarget === "2160p" ? "4K (2160p)" : (upTarget || `${upScale}x`);
    const upStepsLabel = (upMode === "seedvr2-3b" || upMode === "seedvr2-7b") && upSteps > 0 ? ` · ${upSteps}st` : "";
    sub.textContent = item.tab === "upscale"
      ? `${upTargetLabel} · ${upMode === "seedvr2-3b" ? "SeedVR2 3B" : (upMode === "seedvr2-7b" ? "SeedVR2 7B" : (upMode === "quality" ? "Quality AI" : "Fast AI"))}${upStepsLabel} · ${item.size}`
      : (item.tab === "face_refine"
          ? `${item.face_refine_size || 384}×${item.face_refine_size || 384} · ${item.face_refine_steps || 6} steps · denoise ${item.face_refine_denoise ?? 0.45} · ${item.face_refine_mode === "mp4" || !item.face_refine_source_res_id ? "Video MP4" : "Latents"}`
          : `${item.size} · ${item.seconds}s · ${item.steps} steps${stepReuse ? " · reuse" : ""}`);

    main.append(head, p, sub);
    if (item.status === "failed" && item.error) {
      const errEl = document.createElement("div");
      errEl.className = "queue-err";
      errEl.textContent = item.error;
      main.appendChild(errEl);
    }

    const btns = document.createElement("div");
    btns.className = "ref-btns";

    if (item.status === "queued") {
      const qPos = queuedIndices.indexOf(idx);
      const up = document.createElement("button");
      up.type = "button";
      up.className = "mini-btn";
      up.textContent = "↑";
      up.title = "Move up";
      up.disabled = qPos <= 0;
      up.onclick = async () => {
        await fetch(`/api/queue/${encodeURIComponent(item.id)}/move`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ direction: "up" }),
        });
        await syncQueue();
      };

      const down = document.createElement("button");
      down.type = "button";
      down.className = "mini-btn";
      down.textContent = "↓";
      down.title = "Move down";
      down.disabled = qPos < 0 || qPos >= queuedIndices.length - 1;
      down.onclick = async () => {
        await fetch(`/api/queue/${encodeURIComponent(item.id)}/move`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ direction: "down" }),
        });
        await syncQueue();
      };

      const del = document.createElement("button");
      del.type = "button";
      del.className = "mini-btn del";
      del.textContent = "×";
      del.title = "Remove from queue";
      del.onclick = async () => {
        await fetch(`/api/queue/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        await syncQueue();
      };
      btns.append(up, down, del);
    } else if (item.status === "failed") {
      const retry = document.createElement("button");
      retry.type = "button";
      retry.className = "mini-btn";
      retry.textContent = "Retry";
      retry.onclick = async () => {
        await fetch(`/api/queue/${encodeURIComponent(item.id)}/retry`, { method: "POST" });
        await syncQueue();
      };
      const del = document.createElement("button");
      del.type = "button";
      del.className = "mini-btn del";
      del.textContent = "×";
      del.title = "Remove";
      del.onclick = async () => {
        await fetch(`/api/queue/${encodeURIComponent(item.id)}`, { method: "DELETE" });
        await syncQueue();
      };
      btns.append(retry, del);
    }

    row.append(main, btns);
    list.appendChild(row);
  });
}

$("startQueueBtn").onclick = async () => {
  await fetch("/api/queue/start", { method: "POST" });
  await syncQueue();
};

$("pauseAfterCurrentBtn").onclick = async () => {
  await fetch("/api/queue/pause-after-current", { method: "POST" });
  await syncQueue();
};

$("clearQueueBtn").onclick = async () => {
  await fetch("/api/queue/clear", { method: "POST" });
  await syncQueue();
};

$("clearBtn").onclick = async () => {
  await fetch("/api/results/clear", { method: "POST" });
  renderedResultIds.clear();
  $("gallery").innerHTML = "";
  $("emptyState").style.display = "block";
};

let currentPollFn = null;

$("pauseBtn").onclick = async () => {
  if (!activeQueueItemId) return;
  try {
    $("pauseBtn").disabled = true;
    await fetch(`/api/queue/${encodeURIComponent(activeQueueItemId)}/pause`, { method: "POST" });
    $("statusBar").textContent = "Pausing at next checkpoint...";
    await syncQueue();
  } catch (_) {
    $("pauseBtn").disabled = false;
  }
};

$("resumeBtn").onclick = async () => {
  if (!activeQueueItemId) return;
  try {
    $("resumeBtn").disabled = true;
    const resp = await fetch(`/api/queue/${encodeURIComponent(activeQueueItemId)}/resume`, { method: "POST" });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    $("pauseBtn").disabled = false;
    $("resumeBtn").disabled = false;
    await syncQueue();
  } catch (err) {
    $("resumeBtn").disabled = false;
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Resume error: ${err.message}`;
  }
};

$("cancelBtn").onclick = async () => {
  if (!activeQueueItemId) return;
  try {
    await fetch(`/api/queue/${encodeURIComponent(activeQueueItemId)}`, { method: "DELETE" });
  } catch (_) {}
  $("pauseBtn").disabled = false;
  $("resumeBtn").disabled = false;
  await syncQueue();
};

$("videoForm").onsubmit = (e) => {
  e.preventDefault();
};

function processQueue() {
  syncQueue();
  return true;
}

let editingQueueId = null;
let regeneratingResultId = null;
let firstFramePreviewUrl = null;
$("editQSize").innerHTML = $("resolution").innerHTML;

function updateFirstFramePreview(file, customLabel = "") {
  const wrap = $("firstFramePreviewWrap");
  const img = $("firstFramePreview");
  const lbl = $("firstFramePreviewLabel");
  const clr = $("clearFirstFrameBtn");
  if (firstFramePreviewUrl) {
    URL.revokeObjectURL(firstFramePreviewUrl);
    firstFramePreviewUrl = null;
  }
  if (!file) {
    if (wrap) wrap.style.display = "none";
    if (clr) clr.style.display = "none";
    if (img) img.removeAttribute("src");
    if (lbl) lbl.textContent = "";
    return;
  }
  firstFramePreviewUrl = URL.createObjectURL(file);
  if (img) img.src = firstFramePreviewUrl;
  if (lbl) lbl.textContent = customLabel || file.name;
  if (wrap) wrap.style.display = "flex";
  if (clr) clr.style.display = "inline-block";
}

function setFirstFrameFile(file, label = "") {
  const dt = new DataTransfer();
  if (file) dt.items.add(file);
  $("firstFrame").files = dt.files;
  if (file && $("chainPrevLastFrame")) {
    $("chainPrevLastFrame").checked = false;
  }
  updateFirstFramePreview(file, label);
}

if ($("firstFrame")) {
  $("firstFrame").addEventListener("change", () => {
    const f = $("firstFrame").files[0] || null;
    if (f && $("chainPrevLastFrame")) $("chainPrevLastFrame").checked = false;
    updateFirstFramePreview(f);
  });
}
if ($("clearFirstFrameBtn")) {
  $("clearFirstFrameBtn").onclick = () => {
    setFirstFrameFile(null);
  };
}
if ($("chainPrevLastFrame")) {
  $("chainPrevLastFrame").addEventListener("change", () => {
    if ($("chainPrevLastFrame").checked) {
      const dt = new DataTransfer();
      $("firstFrame").files = dt.files;
      updateFirstFramePreview(null);
    }
  });
}
if ($("useLastGenFrameBtn")) {
  $("useLastGenFrameBtn").onclick = async () => {
    const btn = $("useLastGenFrameBtn");
    const prevText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Extracting...";
    try {
      const resp = await fetch("/api/results/last/last-frame");
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      const srcId = resp.headers.get("X-Source-Result-Id") || "last";
      const f = new File([blob], `${srcId}-last-frame.png`, { type: "image/png" });
      setFirstFrameFile(f, `Last frame from ${srcId}`);
      $("statusBar").className = "status-bar";
      $("statusBar").textContent = `Loaded last frame from generated video (${srcId}) as First Frame.`;
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Error: ${err.message}`;
    } finally {
      btn.textContent = prevText;
      btn.disabled = !Object.values(resultsById).some((r) => r.job && r.job.output_format === "mp4");
    }
  };
}
if ($("uploadVideoLastFrameBtn") && $("firstFrameVideoUpload")) {
  $("uploadVideoLastFrameBtn").onclick = () => {
    $("firstFrameVideoUpload").value = "";
    $("firstFrameVideoUpload").click();
  };
  $("firstFrameVideoUpload").addEventListener("change", async () => {
    const vid = $("firstFrameVideoUpload").files[0] || null;
    if (!vid) return;
    const btn = $("uploadVideoLastFrameBtn");
    const prevText = btn.textContent;
    btn.disabled = true;
    btn.textContent = "Extracting...";
    $("statusBar").className = "status-bar";
    $("statusBar").textContent = `Extracting last frame from ${vid.name}...`;
    try {
      const form = new FormData();
      form.append("video", vid);
      const resp = await fetch("/api/extract-last-frame", { method: "POST", body: form });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      const base = vid.name.replace(/\.[^.]+$/, "") || "video";
      const f = new File([blob], `${base}-last-frame.png`, { type: "image/png" });
      setFirstFrameFile(f, `Last frame from ${vid.name}`);
      $("statusBar").className = "status-bar";
      $("statusBar").textContent = `Extracted last frame from ${vid.name} as First Frame.`;
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Extract error: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = prevText;
    }
  });
}

let editModalReadOnly = false;
let editFirstFrameState = { file: null, url: "", name: "", removed: false, isObjectUrl: false };
let editLastFrameState = { file: null, url: "", name: "", removed: false, isObjectUrl: false };
let editRefItems = [];

function revokeEditModalObjectUrls() {
  if (editFirstFrameState.isObjectUrl && editFirstFrameState.url) {
    URL.revokeObjectURL(editFirstFrameState.url);
  }
  if (editLastFrameState.isObjectUrl && editLastFrameState.url) {
    URL.revokeObjectURL(editLastFrameState.url);
  }
  for (const r of editRefItems) {
    if (r.kind === "new" && r.url) URL.revokeObjectURL(r.url);
  }
}

function renderEditFramePreview(which) {
  const isFirst = which === "first";
  const st = isFirst ? editFirstFrameState : editLastFrameState;
  const wrap = $(isFirst ? "editQFirstFramePreviewWrap" : "editQLastFramePreviewWrap");
  const img = $(isFirst ? "editQFirstFramePreview" : "editQLastFramePreview");
  const lbl = $(isFirst ? "editQFirstFramePreviewLabel" : "editQLastFramePreviewLabel");
  if (!wrap || !img || !lbl) return;
  if (st.url) {
    img.src = st.url;
    lbl.textContent = st.name || (isFirst ? "first_frame" : "last_frame");
    wrap.style.display = "flex";
  } else {
    img.removeAttribute("src");
    lbl.textContent = "";
    wrap.style.display = "none";
  }
}

function renderEditRefList() {
  const container = $("editQRefList");
  if (!container) return;
  container.innerHTML = "";
  editRefItems.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "ref-item";
    const img = document.createElement("img");
    img.src = item.url;
    const info = document.createElement("div");
    info.className = "ref-info";
    const tag = document.createElement("div");
    tag.className = "ref-tag";
    tag.textContent = `<Picture ${idx + 1}>`;
    const name = document.createElement("div");
    name.className = "ref-name";
    name.textContent = item.name;
    info.append(tag, name);

    const btns = document.createElement("div");
    btns.className = "ref-btns";
    const up = document.createElement("button");
    up.type = "button";
    up.className = "mini-btn";
    up.textContent = "↑";
    up.disabled = editModalReadOnly || idx === 0;
    up.onclick = () => {
      if (editModalReadOnly || idx === 0) return;
      [editRefItems[idx - 1], editRefItems[idx]] = [editRefItems[idx], editRefItems[idx - 1]];
      renderEditRefList();
    };
    const down = document.createElement("button");
    down.type = "button";
    down.className = "mini-btn";
    down.textContent = "↓";
    down.disabled = editModalReadOnly || idx === editRefItems.length - 1;
    down.onclick = () => {
      if (editModalReadOnly || idx === editRefItems.length - 1) return;
      [editRefItems[idx + 1], editRefItems[idx]] = [editRefItems[idx], editRefItems[idx + 1]];
      renderEditRefList();
    };
    const del = document.createElement("button");
    del.type = "button";
    del.className = "mini-btn del";
    del.textContent = "×";
    del.disabled = editModalReadOnly;
    del.onclick = () => {
      if (editModalReadOnly) return;
      if (item.kind === "new" && item.url) URL.revokeObjectURL(item.url);
      editRefItems.splice(idx, 1);
      renderEditRefList();
    };
    btns.append(up, down, del);
    row.append(img, info, btns);
    container.appendChild(row);
  });
  if (typeof updateFaceRefineWarning === "function") updateFaceRefineWarning();
}

function populateEditModalLoras(selected) {
  const sec = $("editQLoraSection");
  const wrap = $("editQLoraList");
  if (!sec || !wrap) return;
  wrap.innerHTML = "";
  const srcRows = $("loraList") ? [...$("loraList").children] : [];
  if (!srcRows.length && (!Array.isArray(selected) || !selected.length)) {
    sec.style.display = "none";
    return;
  }
  const byName = new Map();
  if (Array.isArray(selected)) {
    for (const s of selected) {
      if (s && s.name) byName.set(String(s.name), Number(s.scale ?? 1.0));
    }
  }
  const names = srcRows.length
    ? srcRows.map((r) => r.dataset.loraName).filter(Boolean)
    : [...byName.keys()];
  if (!names.length) {
    sec.style.display = "none";
    return;
  }
  sec.style.display = "block";
  if ($("editQLoraLabel")) $("editQLoraLabel").textContent = `LoRA Adapters (${names.length})`;
  if ($("editQLoraFilter")) {
    $("editQLoraFilter").value = "";
    $("editQLoraFilter").oninput = () => {
      const q = $("editQLoraFilter").value.trim().toLowerCase();
      for (const row of wrap.children) {
        const nm = (row.dataset.loraName || "").toLowerCase();
        row.style.display = !q || nm.includes(q) ? "flex" : "none";
      }
    };
  }
  for (const name of names) {
    const row = document.createElement("div");
    row.dataset.loraName = name;
    row.style.cssText = "display:flex;align-items:center;gap:8px;background:var(--panel-2);border:1px solid var(--border);border-radius:8px;padding:6px 10px;";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.style.width = "auto";
    cb.dataset.loraName = name;
    cb.checked = byName.has(name);
    const lbl = document.createElement("span");
    lbl.textContent = name;
    lbl.style.cssText = "flex:1;font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;";
    const sc = document.createElement("input");
    sc.type = "number";
    sc.step = "0.05";
    sc.min = "-10";
    sc.max = "10";
    sc.value = String(byName.has(name) ? byName.get(name) : 1.0);
    sc.style.width = "72px";
    row.append(cb, lbl, sc);
    wrap.appendChild(row);
  }
}

function readEditModalLoras() {
  const sec = $("editQLoraSection");
  const wrap = $("editQLoraList");
  if (!sec || !wrap || sec.style.display === "none") return undefined;
  const out = [];
  for (const row of wrap.children) {
    const cb = row.querySelector("input[type=checkbox]");
    const sc = row.querySelector("input[type=number]");
    if (cb && cb.checked) {
      out.push({ name: cb.dataset.loraName, scale: parseFloat(sc.value) || 1.0 });
    }
  }
  return out;
}

function setEditModalReadOnly(readOnly) {
  editModalReadOnly = Boolean(readOnly);
  const modal = $("queueEditModal");
  if (!modal) return;
  const controls = modal.querySelectorAll("input, select, textarea, button");
  for (const el of controls) {
    if (el.id === "closeQueueEditBtn" || el.id === "cancelQueueEditBtn") {
      el.disabled = false;
      continue;
    }
    el.disabled = editModalReadOnly;
  }
  if ($("saveQueueEditBtn")) {
    $("saveQueueEditBtn").style.display = editModalReadOnly ? "none" : "inline-flex";
  }
  if ($("cancelQueueEditBtn")) {
    $("cancelQueueEditBtn").textContent = editModalReadOnly ? "Close" : "Cancel";
  }
  renderEditRefList();
}

if ($("editQFirstFrame")) {
  $("editQFirstFrame").addEventListener("change", () => {
    const f = $("editQFirstFrame").files[0] || null;
    if (!f) return;
    if (editFirstFrameState.isObjectUrl && editFirstFrameState.url) URL.revokeObjectURL(editFirstFrameState.url);
    editFirstFrameState = { file: f, url: URL.createObjectURL(f), name: f.name, removed: false, isObjectUrl: true };
    if ($("editQChainPrevLastFrame")) $("editQChainPrevLastFrame").checked = false;
    renderEditFramePreview("first");
  });
}
if ($("editQClearFirstFrameBtn")) {
  $("editQClearFirstFrameBtn").onclick = () => {
    if (editModalReadOnly) return;
    if (editFirstFrameState.isObjectUrl && editFirstFrameState.url) URL.revokeObjectURL(editFirstFrameState.url);
    editFirstFrameState = { file: null, url: "", name: "", removed: true, isObjectUrl: false };
    if ($("editQFirstFrame")) $("editQFirstFrame").value = "";
    renderEditFramePreview("first");
  };
}
if ($("editQChainPrevLastFrame")) {
  $("editQChainPrevLastFrame").addEventListener("change", () => {
    if ($("editQChainPrevLastFrame").checked && editFirstFrameState.url) {
      if (editFirstFrameState.isObjectUrl && editFirstFrameState.url) URL.revokeObjectURL(editFirstFrameState.url);
      editFirstFrameState = { file: null, url: "", name: "", removed: true, isObjectUrl: false };
      if ($("editQFirstFrame")) $("editQFirstFrame").value = "";
      renderEditFramePreview("first");
    }
  });
}
if ($("editQLastFrame")) {
  $("editQLastFrame").addEventListener("change", () => {
    const f = $("editQLastFrame").files[0] || null;
    if (!f) return;
    if (editLastFrameState.isObjectUrl && editLastFrameState.url) URL.revokeObjectURL(editLastFrameState.url);
    editLastFrameState = { file: f, url: URL.createObjectURL(f), name: f.name, removed: false, isObjectUrl: true };
    renderEditFramePreview("last");
  });
}
if ($("editQClearLastFrameBtn")) {
  $("editQClearLastFrameBtn").onclick = () => {
    if (editModalReadOnly) return;
    if (editLastFrameState.isObjectUrl && editLastFrameState.url) URL.revokeObjectURL(editLastFrameState.url);
    editLastFrameState = { file: null, url: "", name: "", removed: true, isObjectUrl: false };
    if ($("editQLastFrame")) $("editQLastFrame").value = "";
    renderEditFramePreview("last");
  };
}
if ($("editQAddRefBtn") && $("editQRefPicker")) {
  $("editQAddRefBtn").onclick = () => {
    if (!editModalReadOnly) $("editQRefPicker").click();
  };
  $("editQRefPicker").addEventListener("change", (e) => {
    const files = Array.from(e.target.files || []);
    for (const file of files) {
      if (editRefItems.length >= 9) break;
      editRefItems.push({ kind: "new", file, name: file.name, url: URL.createObjectURL(file) });
    }
    $("editQRefPicker").value = "";
    renderEditRefList();
  });
}
if ($("editQClearRefBtn")) {
  $("editQClearRefBtn").onclick = () => {
    if (editModalReadOnly) return;
    for (const r of editRefItems) {
      if (r.kind === "new" && r.url) URL.revokeObjectURL(r.url);
    }
    editRefItems = [];
    renderEditRefList();
  };
}

function populateGenModalFields(p) {
  $("editQPrompt").value = p.prompt || "";
  $("editQNegativePrompt").value = p.negative_prompt || "";
  if ([...$("editQSize").options].some((o) => o.value === p.size)) {
    $("editQSize").value = p.size;
  }
  $("editQSteps").value = String(p.steps || "50");
  $("editQSeconds").value = String(p.seconds || "5");
  $("editQSeed").value = p.seed !== null && p.seed !== undefined && p.seed !== "" ? String(p.seed) : "";
  $("editQCfgScale").value = String(p.cfg_scale || 1.0);
  $("editQActiveBlocks").value = String(p.active_blocks || 50);
  $("editQModel").value = p.model || "minimax-h3";
  $("editQStepReuse").checked = Boolean(p.step_reuse);
  $("editQMatchAspect").checked = Boolean(p.match_aspect);
  if ($("editQChainPrevLastFrame")) $("editQChainPrevLastFrame").checked = Boolean(p.chain_last_frame);
  if ($("editQPostUpscaleTarget")) $("editQPostUpscaleTarget").value = p.post_upscale_target || "none";
  if ($("editQPostUpscaleMode")) $("editQPostUpscaleMode").value = p.post_upscale_mode || "quality";
  $("editQVaeFp32").checked = Boolean(p.vae_fp32);
  $("editQRefTokenUpscale").checked = p.ref_token_upscale !== undefined ? Boolean(p.ref_token_upscale) : true;
  $("editQTeaCache").checked = !Boolean(p.disable_teacache);
  $("editQDenseAttention").checked = Boolean(p.dense_attention);
  if ($("editQS3Corrector")) {
    $("editQS3Corrector").checked = (p.s3_corrector !== undefined && p.s3_corrector !== null)
      ? Boolean(p.s3_corrector)
      : Boolean(s3CorrectorDefault);
  }
  $("editQHfDetailBoost").value = String(p.hf_detail_boost !== undefined && p.hf_detail_boost !== null ? p.hf_detail_boost : 0.18);
  $("editQFaceRefine").checked = Boolean(p.face_refine);
  $("editQFaceRefineSize").value = String(p.face_refine_size !== undefined && p.face_refine_size !== null ? p.face_refine_size : 384);
  $("editQFaceRefineDenoise").value = String(p.face_refine_denoise !== undefined && p.face_refine_denoise !== null ? p.face_refine_denoise : 0.45);
  $("editQFaceRefineSteps").value = String(p.face_refine_steps !== undefined && p.face_refine_steps !== null ? p.face_refine_steps : 6);
  populateEditModalLoras(p.loras);
}

function openQueueEditDialog(item) {
  revokeEditModalObjectUrls();
  editingQueueId = item.id;
  regeneratingResultId = null;
  const readOnly = item.status !== "queued" && item.status !== "failed";
  $("queueEditModalTitle").textContent = readOnly ? "Active Job (Read-Only)" : "Edit Queued Job";
  $("saveQueueEditBtn").textContent = "Save Changes";
  $("regenExtraOptions").style.display = "none";
  $("editQName").value = item.name || item.id || "";
  const isUpscale = item.tab === "upscale";
  const isFaceRefineOnly = item.tab === "face_refine";
  $("editQUpscaleFields").style.display = isUpscale ? "block" : "none";
  if ($("editQFaceRefineFields")) $("editQFaceRefineFields").style.display = isFaceRefineOnly ? "block" : "none";
  $("editQGenFields").style.display = (isUpscale || isFaceRefineOnly) ? "none" : "block";
  if (isUpscale) {
    $("editQUpscaleScale").value = String(item.upscale_scale || 2);
    $("editQUpscaleMode").value = item.upscale_mode || "fast";
  } else if (isFaceRefineOnly) {
    const frSizeStr = String(item.face_refine_size || 384);
    if ([...$("editQFrOnlySize").options].some((o) => o.value === frSizeStr)) {
      $("editQFrOnlySize").value = frSizeStr;
    }
    $("editQFrOnlyDenoise").value = String(item.face_refine_denoise !== undefined ? item.face_refine_denoise : 0.45);
    $("editQFrOnlySteps").value = String(item.face_refine_steps || 6);
    $("editQFrOnlySeed").value = String(item.seed !== undefined && item.seed !== "" ? item.seed : 42);
    $("editQFrOnlyVaeFp32").checked = Boolean(item.vae_fp32);
  } else {
    populateGenModalFields(item);
    if ($("editQKeyframeSection")) $("editQKeyframeSection").style.display = "block";
    if ($("editQRefSection")) $("editQRefSection").style.display = "block";
    if ($("editQFirstFrame")) $("editQFirstFrame").value = "";
    if ($("editQLastFrame")) $("editQLastFrame").value = "";
    const attached = Array.isArray(item.attached_files) ? item.attached_files : [];
    const ff = attached.find((f) => f.field === "first_frame");
    const lf = attached.find((f) => f.field === "last_frame");
    editFirstFrameState = ff
      ? { file: null, url: ff.url, name: ff.name, removed: false, isObjectUrl: false }
      : { file: null, url: "", name: "", removed: false, isObjectUrl: false };
    editLastFrameState = lf
      ? { file: null, url: lf.url, name: lf.name, removed: false, isObjectUrl: false }
      : { file: null, url: "", name: "", removed: false, isObjectUrl: false };
    editRefItems = attached
      .filter((f) => String(f.field || "").startsWith("reference_") && f.field !== "reference_video_0")
      .map((f) => ({ kind: "existing", field: f.field, name: f.name, url: f.url }));
    renderEditFramePreview("first");
    renderEditFramePreview("last");
    renderEditRefList();
  }
  setEditModalReadOnly(readOnly);
  $("queueEditModal").style.display = "flex";
}

function openRegenerateDialog(resId) {
  const res = resultsById[resId];
  if (!res) return;
  revokeEditModalObjectUrls();
  editingQueueId = null;
  regeneratingResultId = resId;
  $("queueEditModalTitle").textContent = "Regenerate Video (Edit Parameters)";
  $("saveQueueEditBtn").textContent = "Add Regeneration to Queue";
  $("editQName").value = "";
  $("editQUpscaleFields").style.display = "none";
  if ($("editQFaceRefineFields")) $("editQFaceRefineFields").style.display = "none";
  $("editQGenFields").style.display = "block";
  if ($("editQKeyframeSection")) $("editQKeyframeSection").style.display = "none";
  if ($("editQRefSection")) $("editQRefSection").style.display = "none";
  editFirstFrameState = { file: null, url: "", name: "", removed: false, isObjectUrl: false };
  editLastFrameState = { file: null, url: "", name: "", removed: false, isObjectUrl: false };
  editRefItems = [];
  const job = res.job || {};
  const fallback = {
    prompt: res.prompt || "",
    negative_prompt: job.negative_prompt || "",
    size: job.size || "1024x576",
    steps: job.steps || "50",
    seconds: job.seconds || "5",
    seed: job.seed !== undefined ? job.seed : "",
    cfg_scale: job.cfg_scale || 1.0,
    active_blocks: 50,
    model: job.model || "minimax-h3",
    step_reuse: Boolean(res.preset && res.preset.includes("reuse")),
    match_aspect: false,
  };
  populateGenModalFields(res.params ? { ...fallback, ...res.params } : fallback);
  const attached = Array.isArray(res.attached_files) ? res.attached_files : [];
  $("regenExtraOptions").style.display = "block";
  $("editQKeepFilesWrap").style.display = attached.length > 0 ? "flex" : "none";
  $("editQKeepFiles").checked = attached.length > 0;
  $("editQAttachedFilesNote").textContent = attached.length > 0
    ? `Saved inputs: ${attached.map((f) => `${f.field} (${f.name})`).join(", ")}`
    : "Keeps the completed video in Generated Videos history and queues a fresh run.";
  const isMp4 = job.output_format === "mp4";
  $("editQUseResLastFrameWrap").style.display = isMp4 ? "flex" : "none";
  $("editQUseResLastFrame").checked = false;
  setEditModalReadOnly(false);
  $("queueEditModal").style.display = "flex";
}

function closeQueueEditDialog() {
  revokeEditModalObjectUrls();
  editingQueueId = null;
  regeneratingResultId = null;
  editFirstFrameState = { file: null, url: "", name: "", removed: false, isObjectUrl: false };
  editLastFrameState = { file: null, url: "", name: "", removed: false, isObjectUrl: false };
  editRefItems = [];
  setEditModalReadOnly(false);
  $("queueEditModal").style.display = "none";
}

$("closeQueueEditBtn").onclick = closeQueueEditDialog;
$("cancelQueueEditBtn").onclick = closeQueueEditDialog;
$("queueEditModal").onclick = (e) => {
  if (e.target === $("queueEditModal")) closeQueueEditDialog();
};

function readGenModalPayload() {
  const payload = {
    name: $("editQName").value.trim(),
    prompt: $("editQPrompt").value.trim(),
    negative_prompt: $("editQNegativePrompt").value.trim(),
    size: $("editQSize").value,
    steps: parseInt($("editQSteps").value, 10) || 50,
    seconds: $("editQSeconds").value.trim() || "5",
    seed: $("editQSeed").value.trim(),
    cfg_scale: Math.min(20, Math.max(1, parseFloat($("editQCfgScale").value) || 1.0)),
    active_blocks: Math.min(50, Math.max(3, parseInt($("editQActiveBlocks").value, 10) || 50)),
    model: $("editQModel").value.trim() || "minimax-h3",
    step_reuse: $("editQStepReuse").checked,
    match_aspect: $("editQMatchAspect").checked,
    chain_last_frame: $("editQChainPrevLastFrame") ? $("editQChainPrevLastFrame").checked : false,
    post_upscale_target: $("editQPostUpscaleTarget") ? $("editQPostUpscaleTarget").value : "none",
    post_upscale_mode: $("editQPostUpscaleMode") ? $("editQPostUpscaleMode").value : "quality",
    vae_fp32: $("editQVaeFp32").checked,
    ref_token_upscale: $("editQRefTokenUpscale").checked,
    disable_teacache: !$("editQTeaCache").checked,
    dense_attention: $("editQDenseAttention").checked,
    s3_corrector: $("editQS3Corrector") ? $("editQS3Corrector").checked : Boolean(s3CorrectorDefault),
    hf_detail_boost: (() => {
      const v = parseFloat($("editQHfDetailBoost").value);
      return Number.isFinite(v) ? Math.min(2.0, Math.max(0.0, v)) : 0.18;
    })(),
    face_refine: $("editQFaceRefine").checked,
    face_refine_size: parseInt($("editQFaceRefineSize").value, 10) || 384,
    face_refine_denoise: (() => {
      const v = parseFloat($("editQFaceRefineDenoise").value);
      return Number.isFinite(v) ? Math.min(0.95, Math.max(0.05, v)) : 0.45;
    })(),
    face_refine_steps: Math.min(32, Math.max(2, parseInt($("editQFaceRefineSteps").value, 10) || 6)),
  };
  const loras = readEditModalLoras();
  if (loras !== undefined) payload.loras = loras;
  return payload;
}

$("saveQueueEditBtn").onclick = async () => {
  if (editModalReadOnly) return;
  if (regeneratingResultId) {
    const payload = readGenModalPayload();
    if (!payload.prompt) {
      $("editQPrompt").focus();
      return;
    }
    payload.keep_files = Boolean($("editQKeepFiles") && $("editQKeepFiles").checked);
    payload.use_last_frame = Boolean($("editQUseResLastFrame") && $("editQUseResLastFrame").checked);
    try {
      const resp = await fetch(`/api/results/${encodeURIComponent(regeneratingResultId)}/regenerate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
      closeQueueEditDialog();
      await syncQueue();
      $("statusBar").className = "status-bar";
      $("statusBar").textContent = "Queued regeneration (previous video kept in history).";
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Regenerate error: ${err.message}`;
    }
    return;
  }
  if (!editingQueueId) return;
  const item = jobQueue.find((q) => q.id === editingQueueId);
  if (!item) { closeQueueEditDialog(); return; }
  const payload = item.tab === "upscale"
    ? {
        name: $("editQName").value.trim(),
        upscale_scale: parseInt($("editQUpscaleScale").value, 10) || 2,
        upscale_mode: $("editQUpscaleMode").value || "fast",
      }
    : (item.tab === "face_refine"
        ? {
            name: $("editQName").value.trim(),
            face_refine_size: parseInt($("editQFrOnlySize").value, 10) || 384,
            face_refine_denoise: (() => {
              const v = parseFloat($("editQFrOnlyDenoise").value);
              return Number.isFinite(v) ? Math.min(0.95, Math.max(0.05, v)) : 0.45;
            })(),
            face_refine_steps: Math.min(32, Math.max(2, parseInt($("editQFrOnlySteps").value, 10) || 6)),
            seed: parseInt($("editQFrOnlySeed").value, 10) || 42,
            vae_fp32: Boolean($("editQFrOnlyVaeFp32").checked),
          }
        : readGenModalPayload());
  if (item.tab !== "upscale" && item.tab !== "face_refine" && !payload.prompt) {
    $("editQPrompt").focus();
    return;
  }
  try {
    let resp;
    if (item.tab !== "upscale" && item.tab !== "face_refine") {
      if (editFirstFrameState.removed && !editFirstFrameState.file) payload.remove_first_frame = true;
      if (editLastFrameState.removed && !editLastFrameState.file) payload.remove_last_frame = true;
      const newRefs = [];
      const refOrder = [];
      for (const r of editRefItems) {
        if (r.kind === "existing") {
          refOrder.push(`existing:${r.field}`);
        } else if (r.kind === "new" && r.file) {
          refOrder.push(`new:${newRefs.length}`);
          newRefs.push(r.file);
        }
      }
      if (refOrder.length === 0) {
        payload.clear_references = true;
      } else {
        payload.reference_order = refOrder;
      }
      if (editFirstFrameState.file || editLastFrameState.file || newRefs.length > 0) {
        const form = new FormData();
        form.append("payload", JSON.stringify(payload));
        if (editFirstFrameState.file) form.append("first_frame", editFirstFrameState.file);
        if (editLastFrameState.file) form.append("last_frame", editLastFrameState.file);
        newRefs.forEach((f, idx) => form.append(`reference_${idx}`, f));
        resp = await fetch(`/api/queue/${encodeURIComponent(editingQueueId)}/update`, {
          method: "POST",
          body: form,
        });
      } else {
        resp = await fetch(`/api/queue/${encodeURIComponent(editingQueueId)}/update`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
      }
    } else {
      resp = await fetch(`/api/queue/${encodeURIComponent(editingQueueId)}/update`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${resp.status}`);
    }
    closeQueueEditDialog();
    await syncQueue();
  } catch (err) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Edit error: ${err.message}`;
  }
};

syncQueue().then(scheduleQueueSync);

(function initModelDefaults() {
  const m = ($("modelName") ? $("modelName").value : "").trim().toLowerCase();
  if (m.startsWith("ltx")) {
    if ($("steps")) $("steps").value = "8";
    if ($("seconds")) {
      $("seconds").max = "30";
      const lbl = document.querySelector('label[for="seconds"]');
      if (lbl) lbl.textContent = "Duration (seconds: 1–30)";
    }
    if ($("cfgScale")) $("cfgScale").value = "1";
  }
})();

$("runBtn").onclick = async () => {
  if (activeTab === "upscale") {
    const upFile = $("upscaleVideo").files[0] || null;
    if (!upFile) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = "Error: Please select a Source Video to upscale.";
      return;
    }
    const scale = parseInt($("upscaleFactor").value, 10) || 2;
    const mode = $("upscaleMode").value || "fast";
    const form = new FormData();
    form.append("tab", "upscale");
    form.append("prompt", `[Upscale ${scale}x] ${upFile.name}`);
    form.append("upscale_scale", String(scale));
    form.append("upscale_mode", mode);
    form.append("size", upFile.name);
    form.append("seconds", "-");
    form.append("upscale_video", upFile);
    try {
      const resp = await fetch("/api/queue", { method: "POST", body: form });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
      await syncQueue();
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Error: ${err.message}`;
    }
    return;
  }
  if (activeTab === "face_refine") {
    const frVideo = $("frTabVideo").files[0] || null;
    if (!frVideo) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = "Error: Please select a Source Video for Face Refine.";
      return;
    }
    if (frTabRefItems.length === 0) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = "Error: Please add at least one Reference Image for Face Refine.";
      return;
    }
    const frSize = parseInt($("frTabSize").value, 10) || 384;
    const frDenoiseRaw = parseFloat($("frTabDenoise").value);
    const frDenoise = Number.isFinite(frDenoiseRaw) ? Math.min(0.95, Math.max(0.05, frDenoiseRaw)) : 0.45;
    const frSteps = Math.min(32, Math.max(2, parseInt($("frTabSteps").value, 10) || 6));
    const frSeed = parseInt($("frTabSeed").value, 10);
    const outName = $("frTabName").value.trim();
    const form = new FormData();
    form.append("tab", "face_refine");
    if (outName) form.append("name", outName);
    form.append("prompt", `[Face Refine ${frSize}] ${frVideo.name}`);
    form.append("model", $("modelName").value.trim() || "minimax-h3");
    form.append("size", frVideo.name);
    form.append("seconds", "-");
    form.append("face_refine_mode", "mp4");
    form.append("face_refine_video", frVideo);
    form.append("gufo", JSON.stringify({
      face_refine: true,
      face_refine_size: frSize,
      face_refine_denoise: frDenoise,
      face_refine_steps: frSteps,
      seed: Number.isFinite(frSeed) && frSeed >= 0 ? frSeed : 42,
    }));
    frTabRefItems.forEach((item, idx) => form.append(`reference_${idx}`, item.file));
    try {
      const resp = await fetch("/api/queue", { method: "POST", body: form });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${resp.status}`);
      }
      await syncQueue();
    } catch (err) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = `Error: ${err.message}`;
    }
    return;
  }

  const userPrompt = $("prompt").value.trim();
  if (!userPrompt) return;
  const systemPrompt = getSelectedSystemPromptText();
  const prompt = systemPrompt ? `${systemPrompt}\n${userPrompt}` : userPrompt;

  const size = $("resolution").value;
  const steps = parseInt($("steps").value, 10);
  const isDev = size === "256x256";
  const model = $("modelName").value.trim() || "minimax-h3";
  const isLtx = model.toLowerCase().startsWith("ltx");
  const preset = isDev
    ? (isLtx ? "development-256" : "dev")
    : (size === "1344x768" ? "exact-1344x768" : "exact");
  const seconds = $("seconds").value.trim() || "5";
  const seedStr = $("seed").value.trim();
  const firstFile = activeTab === "gen" ? ($("firstFrame").files[0] || null) : null;
  const lastFile = activeTab === "gen" ? ($("lastFrame").files[0] || null) : null;
  const editVideoFile = activeTab === "edit" ? ($("editVideo").files[0] || null) : null;
  const swapVideoFile = activeTab === "swap" ? ($("swapVideo").files[0] || null) : null;
  if (activeTab === "edit" && !editVideoFile) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = "Error: Please attach a Source Video to edit.";
    return;
  }
  let swapRefFiles = [];
  if (activeTab === "swap") {
    if (!swapVideoFile) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = "Error: Please attach a Source Video for character swap.";
      return;
    }
    if ($("optAutoFaceCrop") && $("optAutoFaceCrop").checked) {
      await Promise.all(
        swapChars
          .filter((ch) => ch.selected && (ch.rawFile || ch.file) && !ch.cropAttempted)
          .map((ch) => maybeCropCharacterFace(ch))
      );
    }
    swapRefFiles = swapChars
      .filter((ch) => ch.selected && effectiveSwapFile(ch))
      .map((ch) => effectiveSwapFile(ch));
    if (swapRefFiles.length === 0) {
      $("statusBar").className = "status-bar error";
      $("statusBar").textContent = "Error: Select at least one character and upload a replacement character image.";
      return;
    }
  }
  const sourceVideoFile = editVideoFile || swapVideoFile;
  const refFiles = activeTab === "swap"
    ? [...swapRefFiles, ...refItems.map((item) => item.file)].slice(0, 9)
    : refItems.map((item) => item.file);
  const matchAspect = $("matchFirstAspect").checked;
  const stepReuse = $("stepReuse").checked;
  const activeBlocks = Math.min(50, Math.max(3, parseInt($("activeBlocks").value, 10) || 50));
  const cfgScale = Math.min(20, Math.max(1, parseFloat($("cfgScale").value) || 1.0));
  const negativePrompt = $("negativePrompt").value.trim();

  const vaeFp32 = $("vaeFp32") ? $("vaeFp32").checked : false;
  const refTokenUpscale = $("refTokenUpscale") ? $("refTokenUpscale").checked : true;
  const teaCache = $("teaCache") ? $("teaCache").checked : true;
  const denseAttention = $("denseAttention") ? $("denseAttention").checked : false;
  const s3CorrectorEl = $("s3Corrector");
  const s3Corrector = s3CorrectorEl ? s3CorrectorEl.checked : false;
  const s3CorrectorTouched = Boolean(s3CorrectorEl && s3CorrectorEl.dataset.touched === "1");
  const hfParsed = parseFloat($("hfDetailBoost") ? $("hfDetailBoost").value : "0.18");
  const hfDetailBoost = Number.isFinite(hfParsed) ? Math.min(2.0, Math.max(0.0, hfParsed)) : 0.18;
  const faceRefine = $("faceRefine") ? $("faceRefine").checked : false;
  const faceRefineSize = parseInt($("faceRefineSize") ? $("faceRefineSize").value : "384", 10) || 384;
  const frDenoiseParsed = parseFloat($("faceRefineDenoise") ? $("faceRefineDenoise").value : "0.45");
  const faceRefineDenoise = Number.isFinite(frDenoiseParsed) ? Math.min(0.95, Math.max(0.05, frDenoiseParsed)) : 0.45;
  const faceRefineSteps = Math.min(32, Math.max(2, parseInt($("faceRefineSteps") ? $("faceRefineSteps").value : "6", 10) || 6));

  if (faceRefine && refFiles.length === 0) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = "Error: Face RoI Refine requires at least one Reference Image (add one under Reference Images, or uncheck Face RoI Refine).";
    return;
  }

  const gufoOpts = {
    preset,
    steps,
    lock_resolution: !matchAspect,
    step_reuse: stepReuse,
    vae_fp32: vaeFp32,
    ref_token_upscale: refTokenUpscale,
    hf_detail_boost: hfDetailBoost
  };
  if (!teaCache) gufoOpts.disable_teacache = true;
  if (denseAttention) gufoOpts.dense_attention = true;
  if (s3Corrector || s3CorrectorDefault || s3CorrectorTouched) {
    gufoOpts.s3_corrector = s3Corrector;
  }
  if (faceRefine) {
    gufoOpts.face_refine = true;
    gufoOpts.face_refine_denoise = faceRefineDenoise;
    gufoOpts.face_refine_steps = faceRefineSteps;
    gufoOpts.face_refine_size = faceRefineSize;
  }
  if (cfgScale > 1.0) gufoOpts.cfg_scale = cfgScale;
  if (activeBlocks < 50 && !(stepReuse && activeBlocks === 45)) {
    gufoOpts.active_blocks = activeBlocks;
  }
  if (activeTab === "swap" && $("swapAudioMode").value === "silent") {
    gufoOpts.decode_audio = false;
  }
  if (isDev) gufoOpts.output_format = "ppm";
  if (seedStr) gufoOpts.seed = parseInt(seedStr, 10);

  const chainLastFrame = Boolean(activeTab === "gen" && !firstFile && $("chainPrevLastFrame") && $("chainPrevLastFrame").checked);
  const postUpscaleTarget = $("genUpscaleTarget") ? $("genUpscaleTarget").value : "none";
  const postUpscaleMode = $("genUpscaleMode") ? $("genUpscaleMode").value : "quality";
  const loras = selectedLoras();
  try {
    let resp;
    if (firstFile || lastFile || sourceVideoFile || refFiles.length > 0) {
      const form = new FormData();
      form.append("tab", activeTab);
      form.append("model", model);
      form.append("prompt", prompt);
      if (negativePrompt) form.append("negative_prompt", negativePrompt);
      form.append("size", size);
      form.append("seconds", seconds);
      form.append("steps", String(steps));
      form.append("step_reuse", stepReuse ? "1" : "0");
      form.append("gufo", JSON.stringify(gufoOpts));
      if (chainLastFrame) form.append("chain_last_frame", "1");
      if (postUpscaleTarget && postUpscaleTarget !== "none") {
        form.append("post_upscale_target", postUpscaleTarget);
        form.append("post_upscale_mode", postUpscaleMode);
      }
      if (loras !== null) form.append("loras", JSON.stringify(loras));
      if (firstFile) form.append("first_frame", firstFile);
      if (lastFile) form.append("last_frame", lastFile);
      if (sourceVideoFile) form.append("reference_video_0", sourceVideoFile);
      refFiles.forEach((f, idx) => form.append(`reference_${idx}`, f));
      resp = await fetch("/api/queue", { method: "POST", body: form });
    } else {
      const payload = {
        tab: activeTab,
        model,
        prompt,
        size,
        seconds: parseFloat(seconds),
        steps,
        step_reuse: stepReuse,
        gufo: gufoOpts,
      };
      if (chainLastFrame) payload.chain_last_frame = true;
      if (postUpscaleTarget && postUpscaleTarget !== "none") {
        payload.post_upscale_target = postUpscaleTarget;
        payload.post_upscale_mode = postUpscaleMode;
      }
      if (negativePrompt) payload.negative_prompt = negativePrompt;
      if (loras !== null) payload.loras = loras;
      resp = await fetch("/api/queue", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
    }
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.error || `HTTP ${resp.status}`);
    }
    await syncQueue();
  } catch (err) {
    $("statusBar").className = "status-bar error";
    $("statusBar").textContent = `Error: ${err.message}`;
  }
};

function updateFaceRefineWarning() {
  const warn = $("faceRefineWarning");
  if (!warn) return;
  const enabled = Boolean($("faceRefine") && $("faceRefine").checked);
  const hasSwapRefs = activeTab === "swap" && swapChars.some((ch) => ch.selected && effectiveSwapFile(ch));
  const hasRefs = refItems.length > 0 || hasSwapRefs;
  warn.style.display = (enabled && !hasRefs) ? "block" : "none";
}

function applyQuickQualityProfile(name) {
  const profiles = {
    balanced: {
      steps: "35",
      cfg: "3.0",
      refUpscale: true,
      teaCache: true,
      denseAttention: false,
      hf: "0.18",
      faceSize: "384",
      faceDenoise: "0.45",
      faceSteps: "6",
      faceRefine: refItems.length > 0 ? true : null,
      summary: "35 steps · CFG 3.0 · High-Res Refs · Hybrid Attention · TeaCache On · HF 0.18",
    },
    comfy: {
      steps: "35",
      cfg: "3.5",
      refUpscale: true,
      teaCache: false,
      denseAttention: true,
      hf: "0.18",
      faceSize: "384",
      faceDenoise: "0.45",
      faceSteps: "6",
      faceRefine: refItems.length > 0 ? true : null,
      summary: "35 steps · CFG 3.5 · Dense Attention · TeaCache Off · Max Face Fidelity",
    },
    fast: {
      steps: "20",
      cfg: "1.0",
      refUpscale: true,
      teaCache: true,
      denseAttention: false,
      hf: "0.18",
      faceSize: "384",
      faceDenoise: "0.45",
      faceSteps: "6",
      faceRefine: false,
      summary: "20 steps · CFG 1.0 · TeaCache On · Fast Draft Preview",
    },
  };
  const cfg = profiles[name];
  if (!cfg) return;
  if ($("steps")) $("steps").value = cfg.steps;
  if ($("cfgScale")) $("cfgScale").value = cfg.cfg;
  if ($("refTokenUpscale")) $("refTokenUpscale").checked = cfg.refUpscale;
  if ($("teaCache")) $("teaCache").checked = cfg.teaCache;
  if ($("denseAttention")) $("denseAttention").checked = cfg.denseAttention;
  if ($("hfDetailBoost")) $("hfDetailBoost").value = cfg.hf;
  if ($("faceRefineSize")) $("faceRefineSize").value = cfg.faceSize;
  if ($("faceRefineDenoise")) $("faceRefineDenoise").value = cfg.faceDenoise;
  if ($("faceRefineSteps")) $("faceRefineSteps").value = cfg.faceSteps;
  if (cfg.faceRefine !== null && $("faceRefine")) $("faceRefine").checked = cfg.faceRefine;
  if ($("qProfileSummary")) $("qProfileSummary").textContent = cfg.summary;
  document.querySelectorAll("[data-qprofile]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.qprofile === name);
  });
  updateFaceRefineWarning();
}

document.querySelectorAll("[data-qprofile]").forEach((btn) => {
  btn.addEventListener("click", () => applyQuickQualityProfile(btn.dataset.qprofile));
});
if ($("faceRefine")) $("faceRefine").addEventListener("change", updateFaceRefineWarning);
if ($("s3Corrector")) {
  $("s3Corrector").addEventListener("change", () => {
    $("s3Corrector").dataset.touched = "1";
  });
}
["steps", "cfgScale", "refTokenUpscale", "teaCache", "denseAttention", "hfDetailBoost", "faceRefine"].forEach((id) => {
  const el = $(id);
  if (el) {
    el.addEventListener("change", () => {
      document.querySelectorAll("[data-qprofile]").forEach((btn) => btn.classList.remove("active"));
      if ($("qProfileSummary")) $("qProfileSummary").textContent = "Custom settings";
    });
  }
});
updateFaceRefineWarning();
</script>
</body>
</html>
"""


_YUNET_MODEL_URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
_SFACE_MODEL_URL = "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"
_YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
_SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"
_VISION_MODEL_LOCK = threading.Lock()
_FACE_ENGINE_LOCK = threading.Lock()
_FACE_ENGINE_CACHE: dict[tuple[str, str], tuple[object, object]] = {}

_STOP_APPEARANCE_WORDS = frozenset({
    "a", "an", "the", "and", "or", "with", "in", "on", "at", "of", "to", "from",
    "by", "is", "are", "was", "were", "who", "that", "this", "his", "her", "their",
    "person", "people", "character", "characters", "figure", "individual", "someone",
    "left", "right", "center", "middle", "foreground", "background", "side", "view",
    "frame", "front", "back", "profile", "standing", "sitting", "seated", "walking",
    "looking", "facing", "wearing", "dressed", "visible", "clearly", "appears",
})


def _extract_json_array(text: str):
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("characters"), list):
            return parsed["characters"]
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start:end + 1])
    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    if obj_start != -1 and obj_end != -1 and obj_end > obj_start:
        parsed = json.loads(cleaned[obj_start:obj_end + 1])
        if isinstance(parsed, dict) and isinstance(parsed.get("characters"), list):
            return parsed["characters"]
    raise ValueError("Vision response did not contain a JSON array of characters")


def _vision_cache_dir(cache_dir: str | None = None) -> str:
    return (
        cache_dir
        or os.environ.get("GUFO_VISION_CACHE_DIR")
        or os.path.join(os.path.expanduser("~"), ".cache", "gufo", "vision")
    )


def _download_cached_file(url: str, dest_path: str, timeout_sec: float = 30.0) -> bool:
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 100_000:
        return True
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    part_path = f"{dest_path}.part.{os.getpid()}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gufo-video-webui/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            with open(part_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f)
        if os.path.getsize(part_path) <= 100_000:
            try:
                os.remove(part_path)
            except OSError:
                pass
            return False
        os.replace(part_path, dest_path)
        return True
    except Exception:
        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        return os.path.isfile(dest_path) and os.path.getsize(dest_path) > 100_000


def _ensure_opencv_face_models(cache_dir: str | None = None) -> tuple[str | None, str | None]:
    target_dir = _vision_cache_dir(cache_dir)
    yunet_path = os.path.join(target_dir, _YUNET_FILENAME)
    sface_path = os.path.join(target_dir, _SFACE_FILENAME)
    with _VISION_MODEL_LOCK:
        ok_y = _download_cached_file(_YUNET_MODEL_URL, yunet_path)
        ok_s = _download_cached_file(_SFACE_MODEL_URL, sface_path)
    if ok_y and ok_s:
        return yunet_path, sface_path
    return None, None


def _get_yunet_sface(cache_dir: str | None = None) -> tuple[object | None, object | None]:
    try:
        import cv2  # type: ignore
    except ImportError:
        return None, None
    if not (hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")):
        return None, None
    yunet_path, sface_path = _ensure_opencv_face_models(cache_dir)
    if not yunet_path or not sface_path:
        return None, None
    key = (yunet_path, sface_path)
    with _FACE_ENGINE_LOCK:
        cached = _FACE_ENGINE_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            yunet = cv2.FaceDetectorYN.create(
                yunet_path,
                "",
                (320, 320),
                score_threshold=0.65,
                nms_threshold=0.30,
                top_k=50,
            )
            sface = cv2.FaceRecognizerSF.create(sface_path, "")
        except Exception:
            return None, None
        _FACE_ENGINE_CACHE[key] = (yunet, sface)
        return yunet, sface


def _crop_reference_face_if_wide(image_bytes: bytes, filename: str = "") -> dict:
    """Crop an upper-body/face close-up if the detected face occupies <25% of the frame."""
    _ = filename
    if not image_bytes:
        return {"cropped": False, "face_area_ratio": 0.0}
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        return {"cropped": False, "face_area_ratio": 0.0}

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        return {"cropped": False, "face_area_ratio": 0.0}
    h, w = bgr.shape[:2]
    if w <= 0 or h <= 0:
        return {"cropped": False, "face_area_ratio": 0.0}

    faces: list[tuple[float, float, float, float, float]] = []
    yunet, _ = _get_yunet_sface()
    if yunet is not None:
        try:
            yunet.setInputSize((int(w), int(h)))
            _, detected = yunet.detect(bgr)
            if detected is not None:
                for row in detected:
                    fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    conf = float(row[14]) if len(row) > 14 else 1.0
                    if fw > 0.0 and fh > 0.0:
                        faces.append((fx, fy, fw, fh, conf * fw * fh))
        except Exception:
            pass

    if not faces and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        try:
            haar_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            if os.path.isfile(haar_path):
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                clf = cv2.CascadeClassifier(haar_path)
                rects = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
                for fx, fy, fw, fh in rects:
                    faces.append((float(fx), float(fy), float(fw), float(fh), float(fw * fh)))
        except Exception:
            pass

    if not faces:
        return {"cropped": False, "face_area_ratio": 0.0, "width": int(w), "height": int(h)}

    fx, fy, fw, fh, _ = max(faces, key=lambda item: item[4])
    face_area_ratio = (fw * fh) / float(w * h)
    if face_area_ratio >= 0.25:
        return {
            "cropped": False,
            "face_area_ratio": round(face_area_ratio, 4),
            "width": int(w),
            "height": int(h),
        }

    crop_w = min(float(w), max(fw * 2.6, 128.0))
    crop_h = min(float(h), max(fh * 3.0, 128.0))
    cx = fx + fw * 0.5
    cy = fy + fh * 0.65
    x1 = int(round(max(0.0, min(float(w) - crop_w, cx - crop_w * 0.5))))
    y1 = int(round(max(0.0, min(float(h) - crop_h, cy - crop_h * 0.45))))
    x2 = int(round(min(float(w), x1 + crop_w)))
    y2 = int(round(min(float(h), y1 + crop_h)))
    if x2 <= x1 or y2 <= y1 or ((x2 - x1) * (y2 - y1)) >= 0.85 * float(w * h):
        return {
            "cropped": False,
            "face_area_ratio": round(face_area_ratio, 4),
            "width": int(w),
            "height": int(h),
        }

    crop_bgr = bgr[y1:y2, x1:x2]
    ok, buf = cv2.imencode(".png", crop_bgr)
    if not ok:
        return {"cropped": False, "face_area_ratio": round(face_area_ratio, 4)}
    return {
        "cropped": True,
        "face_area_ratio": round(face_area_ratio, 4),
        "box": [x1, y1, x2, y2],
        "width": int(x2 - x1),
        "height": int(y2 - y1),
        "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
    }


def _decode_data_url_bgr(data_url: str):
    if not isinstance(data_url, str) or "," not in data_url:
        return None
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        raw_bytes = base64.b64decode(data_url.split(",", 1)[1])
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _box_containment(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(area_a, area_b)


def _normalize_bbox_py(
    raw_bbox, img_w: int = 0, img_h: int = 0
) -> tuple[float, float, float, float] | None:
    if raw_bbox is None:
        return None
    nums: list[float] | None = None
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        try:
            nums = [float(v) for v in raw_bbox]
        except (TypeError, ValueError):
            return None
    elif isinstance(raw_bbox, dict):
        x1 = raw_bbox.get("x1", raw_bbox.get("xmin", raw_bbox.get("left")))
        y1 = raw_bbox.get("y1", raw_bbox.get("ymin", raw_bbox.get("top")))
        x2 = raw_bbox.get("x2", raw_bbox.get("xmax", raw_bbox.get("right")))
        y2 = raw_bbox.get("y2", raw_bbox.get("ymax", raw_bbox.get("bottom")))
        if x1 is not None and y1 is not None and x2 is not None and y2 is not None:
            try:
                nums = [float(x1), float(y1), float(x2), float(y2)]
            except (TypeError, ValueError):
                return None
    if not nums or any(not (v == v and abs(v) != float("inf")) for v in nums):
        return None
    max_val = max(nums)
    if max_val <= 1.05:
        sx, sy = 1.0, 1.0
    elif max_val <= 1005.0:
        sx, sy = 1000.0, 1000.0
    elif img_w > 0 and img_h > 0:
        sx, sy = float(img_w), float(img_h)
    else:
        sx, sy = 1000.0, 1000.0
    x1 = max(0.0, min(1.0, nums[0] / sx))
    y1 = max(0.0, min(1.0, nums[1] / sy))
    x2 = max(0.0, min(1.0, nums[2] / sx))
    y2 = max(0.0, min(1.0, nums[3] / sy))
    if (x2 - x1) < 0.02 or (y2 - y1) < 0.02:
        return None
    return (x1, y1, x2, y2)


def _crop_hsv_hist(img, box: tuple[float, float, float, float]):
    import cv2  # type: ignore

    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, int(box[0] * w)))
    y1 = max(0, min(h - 1, int(box[1] * h)))
    x2 = max(x1 + 1, min(w, int(box[2] * w)))
    y2 = max(y1 + 1, min(h, int(box[3] * h)))
    crop = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def _describe_torso_color(
    img, body_box: tuple[float, float, float, float], face_box: tuple[float, float, float, float] | None = None
) -> str:
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        return ""

    h, w = img.shape[:2]
    if face_box is not None:
        fw = face_box[2] - face_box[0]
        fh = face_box[3] - face_box[1]
        tx1 = max(body_box[0], face_box[0] - 0.35 * fw)
        tx2 = min(body_box[2], face_box[2] + 0.35 * fw)
        ty1 = min(body_box[3], face_box[3] + 0.06 * fh)
        ty2 = body_box[3]
    else:
        bw = body_box[2] - body_box[0]
        bh = body_box[3] - body_box[1]
        tx1 = body_box[0] + 0.2 * bw
        tx2 = body_box[2] - 0.2 * bw
        ty1 = body_box[1] + 0.38 * bh
        ty2 = body_box[1] + 0.78 * bh

    px1 = max(0, min(w - 1, int(tx1 * w)))
    py1 = max(0, min(h - 1, int(ty1 * h)))
    px2 = max(px1 + 1, min(w, int(tx2 * w)))
    py2 = max(py1 + 1, min(h, int(ty2 * h)))
    if (px2 - px1) < 8 or (py2 - py1) < 8:
        return ""

    crop = img[py1:py2, px1:px2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    if len(hsv) < 16:
        return ""
    med_s = float(np.median(hsv[:, 1]))
    med_v = float(np.median(hsv[:, 2]))
    if med_s < 40:
        if med_v < 58:
            return "black"
        if med_v > 198:
            return "white"
        return "gray"

    sat_mask = hsv[:, 1] >= 40
    sat_pixels = hsv[sat_mask] if np.any(sat_mask) else hsv
    hue = float(np.median(sat_pixels[:, 0]))
    sat = float(np.median(sat_pixels[:, 1]))
    val = float(np.median(sat_pixels[:, 2]))

    if hue < 10 or hue >= 168:
        base = "pink" if (sat < 115 and val > 155) else "red"
    elif hue < 22:
        if val < 115:
            base = "brown"
        elif sat < 95 and val > 150:
            base = "beige"
        else:
            base = "orange"
    elif hue < 36:
        base = "yellow"
    elif hue < 82:
        base = "green"
    elif hue < 98:
        base = "teal"
    elif hue < 130:
        base = "blue"
    else:
        base = "purple"

    if val < 85 and base not in ("brown", "beige"):
        return f"dark {base}"
    if val > 195 and sat < 130 and base not in ("beige",):
        return f"light {base}"
    return base


def _cosine_sim(a, b) -> float:
    import numpy as np  # type: ignore

    va = np.asarray(a, dtype=np.float32).ravel()
    vb = np.asarray(b, dtype=np.float32).ravel()
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _face_frontality_and_sharpness(img, face_row) -> tuple[float, float]:
    import cv2  # type: ignore

    h, w = img.shape[:2]
    fx, fy, fw, fh = [float(v) for v in face_row[:4]]
    re_x = float(face_row[4])
    le_x = float(face_row[6])
    nt_x = float(face_row[8])
    eye_mid_x = 0.5 * (re_x + le_x)
    eye_dist = max(1.0, abs(le_x - re_x))
    offset = abs(nt_x - eye_mid_x) / eye_dist
    frontality = max(0.0, 1.0 - min(1.0, offset * 1.4))

    px1 = max(0, int(fx))
    py1 = max(0, int(fy))
    px2 = min(w, int(fx + fw))
    py2 = min(h, int(fy + fh))
    sharpness = 0.5
    if (px2 - px1) >= 8 and (py2 - py1) >= 8:
        gray_crop = cv2.cvtColor(img[py1:py2, px1:px2], cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
        sharpness = min(1.0, lap_var / 300.0)
    return frontality, sharpness


def _extract_crop_face_embedding(img, norm_box: tuple[float, float, float, float], yunet, sface):
    if img is None or norm_box is None or yunet is None or sface is None:
        return None, 0.0
    import numpy as np  # type: ignore

    h, w = img.shape[:2]
    bw = norm_box[2] - norm_box[0]
    bh = norm_box[3] - norm_box[1]
    x1 = max(0, int((norm_box[0] - 0.10 * bw) * w))
    y1 = max(0, int((norm_box[1] - 0.10 * bh) * h))
    x2 = min(w, int((norm_box[2] + 0.10 * bw) * w))
    y2 = min(h, int((norm_box[3] + 0.10 * bh) * h))
    cw, ch = x2 - x1, y2 - y1
    if cw < 24 or ch < 24:
        return None, 0.0
    crop = img[y1:y2, x1:x2]
    with _FACE_ENGINE_LOCK:
        yunet.setInputSize((cw, ch))
        _, faces = yunet.detect(crop)
        if faces is None or len(faces) == 0:
            return None, 0.0
        best_face = None
        best_metric = -1.0
        for row in faces:
            fw, fh, score = float(row[2]), float(row[3]), float(row[14])
            if fw < 14.0 or fh < 14.0:
                continue
            metric = score * (0.5 + (fw * fh) / max(1.0, float(cw * ch)))
            if metric > best_metric:
                best_metric = metric
                best_face = row
        if best_face is None:
            return None, 0.0
        aligned = sface.alignCrop(crop, best_face.astype(np.float32))
        feat = sface.feature(aligned)
    feat_u = np.asarray(feat, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(feat_u))
    if norm <= 1e-8:
        return None, 0.0
    feat_u = feat_u / norm
    frontality, sharpness = _face_frontality_and_sharpness(crop, best_face)
    quality = float(best_face[14]) * (0.6 + 0.4 * frontality) * (0.7 + 0.3 * sharpness)
    return feat_u, quality


def _greedy_bipartite_match(pairs: list[tuple[float, int, int]]) -> dict[int, int]:
    """Assign each det_idx to at most one cluster_idx in descending score order."""
    pairs.sort(key=lambda item: item[0], reverse=True)
    used_clusters: set[int] = set()
    used_dets: set[int] = set()
    assignments: dict[int, int] = {}
    for _, cl_idx, det_idx in pairs:
        if cl_idx in used_clusters or det_idx in used_dets:
            continue
        used_clusters.add(cl_idx)
        used_dets.add(det_idx)
        assignments[det_idx] = cl_idx
    return assignments


def _detect_characters_local_yunet(decoded_frames: list[tuple[int, object]], yunet, sface) -> list[dict]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    per_frame_dets: dict[int, list[dict]] = {}
    for f_idx, img in decoded_frames:
        h, w = img.shape[:2]
        min_face = max(18.0, 0.035 * min(w, h))
        with _FACE_ENGINE_LOCK:
            yunet.setInputSize((w, h))
            _, faces = yunet.detect(img)
            if faces is None or len(faces) == 0:
                continue
            raw_rows = [row.copy() for row in faces]

        candidates = []
        for row in raw_rows:
            fx, fy, fw, fh = [float(v) for v in row[:4]]
            score = float(row[14])
            if fw < min_face or fh < min_face:
                continue
            face_box = (
                max(0.0, fx / w),
                max(0.0, fy / h),
                min(1.0, (fx + fw) / w),
                min(1.0, (fy + fh) / h),
            )
            if (face_box[2] - face_box[0]) <= 0.0 or (face_box[3] - face_box[1]) <= 0.0:
                continue
            candidates.append((score, face_box, row))

        candidates.sort(key=lambda item: item[0], reverse=True)
        kept_dets: list[dict] = []
        for score, face_box, row in candidates:
            if any(
                _box_iou(face_box, d["face_box"]) > 0.35
                or _box_containment(face_box, d["face_box"]) > 0.55
                for d in kept_dets
            ):
                continue
            with _FACE_ENGINE_LOCK:
                aligned = sface.alignCrop(img, row.astype(np.float32))
                feat = sface.feature(aligned)
            feat_u = np.asarray(feat, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(feat_u))
            if norm <= 1e-8:
                continue
            feat_u = feat_u / norm

            fx, fy, fw, fh = [float(v) for v in row[:4]]
            body_box = (
                max(0.0, (fx - 0.8 * fw) / w),
                max(0.0, (fy - 0.45 * fh) / h),
                min(1.0, (fx + 1.8 * fw) / w),
                min(1.0, (fy + 3.2 * fh) / h),
            )
            frontality, sharpness = _face_frontality_and_sharpness(img, row)
            area = (face_box[2] - face_box[0]) * (face_box[3] - face_box[1])
            quality = score * (0.5 + min(0.25, area) * 4.0) * (0.6 + 0.4 * frontality) * (0.7 + 0.3 * sharpness)
            hist = _crop_hsv_hist(img, body_box)
            torso_color = _describe_torso_color(img, body_box, face_box)
            cx = (body_box[0] + body_box[2]) / 2.0
            kept_dets.append({
                "frame_index": f_idx,
                "face_box": face_box,
                "bbox": body_box,
                "cx": cx,
                "score": score,
                "quality": quality,
                "feat": feat_u,
                "hist": hist,
                "torso_color": torso_color,
            })

        if kept_dets:
            per_frame_dets[f_idx] = kept_dets

    if not per_frame_dets:
        return []

    clusters: list[dict] = []
    for f_idx in sorted(per_frame_dets.keys()):
        dets = per_frame_dets[f_idx]
        candidate_pairs: list[tuple[float, int, int]] = []
        for cl_idx, cl in enumerate(clusters):
            if f_idx in cl["frames"]:
                continue
            for det_idx, det in enumerate(dets):
                face_sim = max(
                    _cosine_sim(cl["centroid"], det["feat"]),
                    max(_cosine_sim(e, det["feat"]) for e in cl["embeddings"]),
                )
                hsv_corr = float(cv2.compareHist(cl["best"]["hist"], det["hist"], cv2.HISTCMP_CORREL))
                spatial_close = abs(cl["best"]["cx"] - det["cx"]) < 0.25
                if face_sim >= 0.363 or (face_sim >= 0.30 and spatial_close and hsv_corr >= 0.55):
                    bonus = 0.03 if spatial_close else 0.0
                    candidate_pairs.append((face_sim + bonus, cl_idx, det_idx))

        assignments = _greedy_bipartite_match(candidate_pairs)
        for det_idx, det in enumerate(dets):
            if det_idx in assignments:
                cl = clusters[assignments[det_idx]]
                cl["frames"].add(f_idx)
                cl["embeddings"].append(det["feat"])
                mean_vec = np.mean(cl["embeddings"], axis=0)
                cl["centroid"] = mean_vec / max(1e-8, float(np.linalg.norm(mean_vec)))
                if det["quality"] > cl["best"]["quality"]:
                    cl["best"] = det
            else:
                clusters.append({
                    "frames": {f_idx},
                    "embeddings": [det["feat"]],
                    "centroid": det["feat"].copy(),
                    "best": det,
                })

    # Post-clustering consolidation: merge non-co-occurring clusters of the same person
    while len(clusters) > 1:
        best_merge = None
        best_sim = 0.0
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if not clusters[i]["frames"].isdisjoint(clusters[j]["frames"]):
                    continue
                sim = max(
                    _cosine_sim(clusters[i]["centroid"], clusters[j]["centroid"]),
                    max(
                        _cosine_sim(ea, eb)
                        for ea in clusters[i]["embeddings"]
                        for eb in clusters[j]["embeddings"]
                    ),
                )
                if sim >= 0.38 and sim > best_sim:
                    best_sim = sim
                    best_merge = (i, j)
        if best_merge is None:
            break
        i, j = best_merge
        ci = clusters[i]
        cj = clusters.pop(j)
        ci["frames"].update(cj["frames"])
        ci["embeddings"].extend(cj["embeddings"])
        mean_vec = np.mean(ci["embeddings"], axis=0)
        ci["centroid"] = mean_vec / max(1e-8, float(np.linalg.norm(mean_vec)))
        if cj["best"]["quality"] > ci["best"]["quality"]:
            ci["best"] = cj["best"]

    if len(decoded_frames) >= 4:
        multi = [cl for cl in clusters if len(cl["frames"]) >= 2]
        if multi:
            clusters = [cl for cl in clusters if len(cl["frames"]) >= 2 or cl["best"]["score"] >= 0.82]

    clusters.sort(key=lambda cl: cl["best"]["cx"])
    results = []
    for idx, cl in enumerate(clusters, start=1):
        best = cl["best"]
        cx = best["cx"]
        pos = "on the left" if cx < 0.35 else ("on the right" if cx > 0.65 else "in the center")
        color = best.get("torso_color", "")
        desc = f"the person wearing a {color} top {pos}" if color else f"the person {pos}"
        results.append({
            "label": f"Character {idx}",
            "description": desc,
            "frame_index": best["frame_index"],
            "bbox": [round(v * 1000) for v in best["bbox"]],
        })
    return results


def _detect_characters_local_hog_haar(
    decoded_frames: list[tuple[int, object]], include_haar: bool = True
) -> list[dict]:
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    face_cascade = None
    profile_cascade = None
    if include_haar:
        alt2_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_alt2.xml")
        default_xml = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        face_xml = alt2_xml if os.path.exists(alt2_xml) else default_xml
        face_cascade = cv2.CascadeClassifier(face_xml) if os.path.exists(face_xml) else None
        profile_xml = os.path.join(cv2.data.haarcascades, "haarcascade_profileface.xml")
        profile_cascade = cv2.CascadeClassifier(profile_xml) if os.path.exists(profile_xml) else None

    per_frame_dets: dict[int, list[dict]] = {}
    for f_idx, img in decoded_frames:
        h, w = img.shape[:2]
        min_face = max(24, int(min(h, w) * 0.05))
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        frame_candidates: list[tuple[tuple[float, float, float, float], float]] = []

        if face_cascade is not None and not face_cascade.empty():
            faces = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=4, minSize=(min_face, min_face)
            )
            for (fx, fy, fw, fh) in faces:
                box = (
                    max(0.0, (fx - 0.65 * fw) / w),
                    max(0.0, (fy - 0.35 * fh) / h),
                    min(1.0, (fx + 1.65 * fw) / w),
                    min(1.0, (fy + 2.8 * fh) / h),
                )
                frame_candidates.append((box, 2.0))

        if profile_cascade is not None and not profile_cascade.empty():
            for flipped in (False, True):
                g_in = cv2.flip(gray, 1) if flipped else gray
                profs = profile_cascade.detectMultiScale(
                    g_in, scaleFactor=1.1, minNeighbors=4, minSize=(min_face, min_face)
                )
                for (fx, fy, fw, fh) in profs:
                    if flipped:
                        fx = w - (fx + fw)
                    box = (
                        max(0.0, (fx - 0.65 * fw) / w),
                        max(0.0, (fy - 0.35 * fh) / h),
                        min(1.0, (fx + 1.65 * fw) / w),
                        min(1.0, (fy + 2.8 * fh) / h),
                    )
                    frame_candidates.append((box, 1.5))

        rects, weights = hog.detectMultiScale(
            img, winStride=(8, 8), padding=(8, 8), scale=1.05, hitThreshold=0.45
        )
        if len(rects) > 0:
            nms_boxes = [[int(px), int(py), int(pw), int(ph)] for (px, py, pw, ph) in rects]
            nms_scores = [float(wt) for wt in weights]
            keep = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, score_threshold=0.45, nms_threshold=0.45)
            for k in np.array(keep).flatten():
                px, py, pw, ph = rects[int(k)]
                box = (px / w, py / h, (px + pw) / w, (py + ph) / h)
                frame_candidates.append((box, float(weights[int(k)])))

        frame_candidates.sort(key=lambda item: item[1], reverse=True)
        kept_dets: list[dict] = []
        for box, score in frame_candidates:
            if any(
                _box_iou(box, d["bbox"]) > 0.35 or _box_containment(box, d["bbox"]) > 0.55
                for d in kept_dets
            ):
                continue
            hist = _crop_hsv_hist(img, box)
            cx = (box[0] + box[2]) / 2.0
            area = (box[2] - box[0]) * (box[3] - box[1])
            torso_color = _describe_torso_color(img, box, None)
            kept_dets.append({
                "frame_index": f_idx,
                "bbox": box,
                "cx": cx,
                "quality": score * (0.5 + area),
                "hist": hist,
                "torso_color": torso_color,
            })

        if kept_dets:
            per_frame_dets[f_idx] = kept_dets

    if not per_frame_dets:
        return []

    clusters: list[dict] = []
    for f_idx in sorted(per_frame_dets.keys()):
        dets = per_frame_dets[f_idx]
        candidate_pairs: list[tuple[float, int, int]] = []
        for cl_idx, cl in enumerate(clusters):
            if f_idx in cl["frames"]:
                continue
            for det_idx, det in enumerate(dets):
                sim = float(cv2.compareHist(cl["best"]["hist"], det["hist"], cv2.HISTCMP_CORREL))
                spatial_bonus = 0.12 if abs(cl["best"]["cx"] - det["cx"]) < 0.22 else 0.0
                if sim >= 0.48:
                    candidate_pairs.append((sim + spatial_bonus, cl_idx, det_idx))

        assignments = _greedy_bipartite_match(candidate_pairs)
        for det_idx, det in enumerate(dets):
            if det_idx in assignments:
                cl = clusters[assignments[det_idx]]
                cl["frames"].add(f_idx)
                if det["quality"] > cl["best"]["quality"]:
                    cl["best"] = det
            else:
                clusters.append({"frames": {f_idx}, "best": det})

    if len(decoded_frames) >= 3:
        multi = [cl for cl in clusters if len(cl["frames"]) >= 2]
        if multi:
            clusters = multi

    clusters.sort(key=lambda cl: cl["best"]["cx"])
    results = []
    for idx, cl in enumerate(clusters, start=1):
        best = cl["best"]
        cx = best["cx"]
        pos = "on the left" if cx < 0.35 else ("on the right" if cx > 0.65 else "in the center")
        color = best.get("torso_color", "")
        desc = f"the person wearing a {color} top {pos}" if color else f"the person {pos}"
        results.append({
            "label": f"Character {idx}",
            "description": desc,
            "frame_index": best["frame_index"],
            "bbox": [round(v * 1000) for v in best["bbox"]],
        })
    return results


def _detect_characters_local(frames: list[str], cache_dir: str | None = None) -> tuple[list[dict], str]:
    import cv2  # noqa: F401 - caller checks ImportError when cv2 is absent

    decoded_frames: list[tuple[int, object]] = []
    for f_idx, data_url in enumerate(frames[:8]):
        img = _decode_data_url_bgr(data_url)
        if img is not None:
            decoded_frames.append((f_idx, img))
    if not decoded_frames:
        return [], "Local OpenCV (no readable frames)"

    yunet, sface = _get_yunet_sface(cache_dir)
    if yunet is not None and sface is not None:
        chars = _detect_characters_local_yunet(decoded_frames, yunet, sface)
        if chars:
            return chars, "Local YuNet + SFace"
        hog_chars = _detect_characters_local_hog_haar(decoded_frames, include_haar=False)
        if hog_chars:
            return hog_chars, "Local OpenCV (HOG)"
        return [], "Local YuNet + SFace"

    chars = _detect_characters_local_hog_haar(decoded_frames, include_haar=True)
    return chars, "Local OpenCV (HOG/Haar)"


def _detect_characters_local_cv2(frames: list[str]) -> list[dict]:
    chars, _ = _detect_characters_local(frames)
    return chars


def _appearance_tokens(label: str, description: str) -> set[str]:
    text = f"{label} {description}".lower()
    words = re.findall(r"[a-z]+", text)
    return {w for w in words if len(w) >= 3 and w not in _STOP_APPEARANCE_WORDS}


def _norm_label(label: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", (label or "").lower()).strip()
    if re.fullmatch(r"(character|person|subject|man|woman|boy|girl)\s*\d*", cleaned):
        return ""
    return cleaned


def _token_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union)


def _dedup_vlm_characters(
    raw_chars: list[dict], frames: list[str], cache_dir: str | None = None
) -> list[dict]:
    if not isinstance(raw_chars, list) or not raw_chars:
        return []
    n_frames = len(frames)
    decoded_imgs: dict[int, object] = {}
    yunet, sface = (None, None)
    has_cv2 = False
    try:
        import cv2  # type: ignore  # noqa: F401
        has_cv2 = True
        for f_idx, data_url in enumerate(frames):
            img = _decode_data_url_bgr(data_url)
            if img is not None:
                decoded_imgs[f_idx] = img
        yunet, sface = _get_yunet_sface(cache_dir)
    except ImportError:
        pass

    normalized: list[dict] = []
    for idx, raw in enumerate(raw_chars):
        if not isinstance(raw, dict):
            continue
        raw_fi = raw.get("frame_index", 0)
        try:
            f_idx = int(raw_fi)
        except (TypeError, ValueError):
            f_idx = 0
        f_idx = max(0, min(n_frames - 1, f_idx)) if n_frames > 0 else max(0, f_idx)

        img = decoded_imgs.get(f_idx)
        img_h, img_w = img.shape[:2] if img is not None else (0, 0)
        box = _normalize_bbox_py(raw.get("bbox", raw.get("bbox_2d")), img_w, img_h)

        label = str(raw.get("label") or raw.get("name") or f"Character {idx + 1}").strip()
        description = str(raw.get("description") or raw.get("appearance") or "").strip()
        if not label and not description:
            continue

        area = ((box[2] - box[0]) * (box[3] - box[1])) if box is not None else 0.0
        desc_score = min(1.0, len(description) / 80.0)
        normalized.append({
            "label": label or f"Character {idx + 1}",
            "description": description,
            "frame_index": f_idx,
            "bbox": box,
            "tokens": _appearance_tokens(label, description),
            "norm_label": _norm_label(label),
            "base_quality": (2.0 if box is not None else 0.5) + area + 0.5 * desc_score,
            "face_feat": None,
            "face_quality": 0.0,
            "hist": None,
        })

    if not normalized:
        return []

    # 1. Same-frame geometric dedup (overlapping / contained boxes on the same frame)
    by_frame: dict[int, list[dict]] = {}
    for item in normalized:
        by_frame.setdefault(item["frame_index"], []).append(item)

    same_frame_kept: list[dict] = []
    for f_idx in sorted(by_frame.keys()):
        items = sorted(by_frame[f_idx], key=lambda x: x["base_quality"], reverse=True)
        kept: list[dict] = []
        for item in items:
            merged = False
            if item["bbox"] is not None:
                for prev in kept:
                    if prev["bbox"] is None:
                        continue
                    if (
                        _box_iou(item["bbox"], prev["bbox"]) > 0.45
                        or _box_containment(item["bbox"], prev["bbox"]) > 0.70
                    ):
                        if len(item["description"]) > len(prev["description"]):
                            prev["description"] = item["description"]
                        prev["tokens"] |= item["tokens"]
                        merged = True
                        break
            if not merged:
                kept.append(item)
        same_frame_kept.extend(kept)

    # Extract SFace embeddings and HSV histograms for surviving items when possible
    if has_cv2:
        for item in same_frame_kept:
            img = decoded_imgs.get(item["frame_index"])
            if img is None or item["bbox"] is None:
                continue
            item["hist"] = _crop_hsv_hist(img, item["bbox"])
            if yunet is not None and sface is not None:
                feat, fqual = _extract_crop_face_embedding(img, item["bbox"], yunet, sface)
                item["face_feat"] = feat
                item["face_quality"] = fqual

    # 2. Cross-frame identity dedup (never merge two entries from the same frame_index)
    groups: list[dict] = []
    for item in same_frame_kept:
        best_group = None
        best_score = -1.0
        for grp in groups:
            if item["frame_index"] in grp["frames"]:
                continue
            is_dup = False
            match_score = 0.0
            for member in grp["members"]:
                face_sim: float | None = None
                if item["face_feat"] is not None and member["face_feat"] is not None:
                    face_sim = _cosine_sim(item["face_feat"], member["face_feat"])
                tok_j = _token_jaccard(item["tokens"], member["tokens"])
                same_lbl = bool(
                    item["norm_label"]
                    and member["norm_label"]
                    and item["norm_label"] == member["norm_label"]
                )
                hsv_corr: float | None = None
                if item["hist"] is not None and member["hist"] is not None:
                    import cv2  # type: ignore
                    hsv_corr = float(cv2.compareHist(item["hist"], member["hist"], cv2.HISTCMP_CORREL))

                if face_sim is not None and face_sim >= 0.363:
                    is_dup = True
                    match_score = max(match_score, 2.0 + face_sim)
                elif (same_lbl or tok_j >= 0.55) and (face_sim is None or face_sim >= 0.25):
                    is_dup = True
                    match_score = max(match_score, 1.0 + tok_j + (0.5 if same_lbl else 0.0))
                elif (
                    tok_j >= 0.30
                    and hsv_corr is not None
                    and hsv_corr >= 0.65
                    and (face_sim is None or face_sim >= 0.25)
                ):
                    is_dup = True
                    match_score = max(match_score, 0.8 + tok_j + 0.3 * hsv_corr)

            if is_dup and match_score > best_score:
                best_score = match_score
                best_group = grp

        if best_group is None:
            groups.append({"frames": {item["frame_index"]}, "members": [item]})
        else:
            best_group["frames"].add(item["frame_index"])
            best_group["members"].append(item)

    output: list[dict] = []
    for grp in groups:
        members = grp["members"]
        best = max(
            members,
            key=lambda m: (
                1 if m["face_feat"] is not None else 0,
                m["face_quality"],
                m["base_quality"],
            ),
        )
        best_desc = max(members, key=lambda m: len(m["description"]))["description"]
        best_label = best["label"]
        if not _norm_label(best_label):
            for m in members:
                if _norm_label(m["label"]):
                    best_label = m["label"]
                    break
        entry: dict = {
            "label": best_label,
            "description": best_desc or best["description"],
            "frame_index": best["frame_index"],
        }
        if best["bbox"] is not None:
            entry["bbox"] = [round(v * 1000) for v in best["bbox"]]
        output.append(entry)
    return output


class ManagedVlmServer:
    def __init__(
        self,
        gufo_exe: str,
        model_path: str,
        mmproj_path: str = "",
        port: int = 0,
    ) -> None:
        self.gufo_exe = gufo_exe
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.requested_port = port
        self.port = 0
        self.proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=40)

    def is_configured(self) -> bool:
        return bool(self.gufo_exe and self.model_path)

    def model_display_name(self) -> str:
        bn = os.path.basename(self.model_path)
        if "qwen3.8-flash-next" in self.model_path.lower():
            return "Qwen3.8-Flash-Next VLM"
        return bn or "Gufo VLM"

    def build_command(self, port: int) -> list[str]:
        cmd = [
            self.gufo_exe,
            "serve",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--sessions", "1",
            "--max-request-bytes", "33554432",
            "--no-webui",
            "llm",
            "--model", self.model_path,
            "--served-model-name", "vlm",
            "--context", "8192",
            "--think", "off",
            "--cache-ram-bytes", "off",
        ]
        if self.mmproj_path:
            cmd.extend(["--mmproj", self.mmproj_path])
        return cmd

    def _drain_stderr(self, pipe) -> None:
        try:
            for line in iter(pipe.readline, ""):
                stripped = line.rstrip()
                if stripped:
                    self._stderr_tail.append(stripped)
                    print(f"[vlm] {stripped}", file=sys.stderr, flush=True)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def ensure_running(self, timeout_sec: float = 240.0) -> str:
        with self._lock:
            if self.proc is not None and self.proc.poll() is None:
                return f"http://127.0.0.1:{self.port}/v1/chat/completions"
            self.port = self.requested_port if self.requested_port > 0 else _find_free_port(8082)
            self._stderr_tail.clear()
            cmd = self.build_command(self.port)
            print(f"Starting on-demand Gufo VLM server: {' '.join(cmd)}", flush=True)
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if self.proc.stderr is not None:
                threading.Thread(
                    target=self._drain_stderr, args=(self.proc.stderr,), daemon=True
                ).start()

            ready_url = f"http://127.0.0.1:{self.port}/ready"
            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    tail = " | ".join(list(self._stderr_tail)[-4:])
                    detail = f": {tail}" if tail else ""
                    raise RuntimeError(f"VLM server exited with code {self.proc.returncode}{detail}")
                try:
                    with urllib.request.urlopen(ready_url, timeout=2) as r:
                        if r.status == 200:
                            return f"http://127.0.0.1:{self.port}/v1/chat/completions"
                except Exception:
                    pass
                time.sleep(0.5)
            self.stop_locked()
            raise RuntimeError("Timed out waiting for VLM server to become ready")

    def stop_locked(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            print("Stopping on-demand Gufo VLM server to free memory...", flush=True)
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def stop(self) -> None:
        with self._lock:
            self.stop_locked()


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
_UPSCALE_MODEL_LOCK = threading.Lock()
_UPSCALE_SESSION_CACHE: dict[str, tuple[object, str]] = {}
_UPSCALE_TASKS_LOCK = threading.Lock()
_UPSCALE_TASKS: dict[str, dict] = {}

_SHARED_QUEUE_LOCK = threading.Lock()
_QUEUE_COND = threading.Condition(_SHARED_QUEUE_LOCK)
_SHARED_QUEUE: list[dict] = []
_SHARED_RESULTS: list[dict] = []
_QUEUE_LAST_MESSAGE = ""
_QUEUE_LAST_ERROR = False
_QUEUE_SEQ = 1
_RESULTS_SEQ = 1
_QUEUE_WORKER_STARTED = False
_QUEUE_ACTIVE = False
_PAUSE_AFTER_CURRENT = False
_TERMINAL_LOG_LOCK = threading.Lock()
_TERMINAL_LOGS: deque[str] = deque(maxlen=500)


def _state_file_path() -> str:
    return os.environ.get("GUFO_VIDEO_WEBUI_STATE_PATH") or os.path.join(
        os.path.expanduser("~"), ".cache", "gufo", "video_webui_state.json"
    )


def _state_db_path() -> str:
    explicit = os.environ.get("GUFO_VIDEO_WEBUI_DB_PATH")
    if explicit:
        return explicit
    state_json = os.environ.get("GUFO_VIDEO_WEBUI_STATE_PATH")
    if state_json:
        base, _ = os.path.splitext(state_json)
        return f"{base}.db"
    return os.path.join(os.path.expanduser("~"), ".cache", "gufo", "video_webui_state.db")


def _open_state_db() -> sqlite3.Connection:
    db_path = _state_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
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


def _results_cache_dir() -> str:
    return os.path.join(os.path.dirname(_state_file_path()), "video_webui_results")


def _queue_files_dir() -> str:
    return os.path.join(os.path.dirname(_state_file_path()), "video_webui_queue_files")


def _results_files_dir() -> str:
    return os.path.join(os.path.dirname(_state_file_path()), "video_webui_result_files")


def _results_latents_dir() -> str:
    return os.path.join(os.path.dirname(_state_file_path()), "video_webui_result_latents")


def _has_cached_latents(res: dict | None) -> bool:
    if not res:
        return False
    res_id = str(res.get("id", "") or "")
    if not res_id:
        return False
    lat_dir = str(res.get("latents_dir", "") or os.path.join(_results_latents_dir(), res_id))
    return (
        os.path.isfile(os.path.join(lat_dir, "manifest.json"))
        and os.path.isfile(os.path.join(lat_dir, "video_final.f32"))
    )


def _sanitize_video_name(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[\\/]+", "_", str(raw or "").strip())
    cleaned = re.sub(r"\.mp4$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^A-Za-z0-9 _.-]+", "_", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned).strip(" ._")
    if not cleaned:
        fb = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(fallback or "video")).strip(" ._")
        return fb or "video"
    return cleaned[:120]


def _unique_mp4_path(directory: str, base_name: str, current_path: str = "") -> str:
    safe_base = _sanitize_video_name(base_name, "video")
    cand = os.path.join(directory, f"{safe_base}.mp4")
    if current_path and os.path.abspath(cand) == os.path.abspath(current_path):
        return cand
    if not os.path.exists(cand):
        return cand
    idx = 2
    while True:
        alt = os.path.join(directory, f"{safe_base}_{idx}.mp4")
        if current_path and os.path.abspath(alt) == os.path.abspath(current_path):
            return alt
        if not os.path.exists(alt):
            return alt
        idx += 1


def _cleanup_result_artifacts(res: dict) -> None:
    cp = str(res.get("cached_path", "") or "")
    if cp and os.path.isfile(cp):
        try:
            os.remove(cp)
        except OSError:
            pass
    res_id = str(res.get("id", "") or "")
    if res_id:
        rf_dir = os.path.join(_results_files_dir(), res_id)
        if os.path.isdir(rf_dir):
            shutil.rmtree(rf_dir, ignore_errors=True)
        lat_dir = str(res.get("latents_dir", "") or os.path.join(_results_latents_dir(), res_id))
        if os.path.isdir(lat_dir):
            shutil.rmtree(lat_dir, ignore_errors=True)


def _resolve_result_mp4_path(res: dict | None, save_dir: str = "") -> str:
    if not res:
        return ""
    cached_path = str(res.get("cached_path", "") or "")
    if cached_path and os.path.isfile(cached_path):
        return cached_path
    job_id = str(((res.get("job") or {}).get("id", "")) or "")
    if job_id:
        safe_jid = re.sub(r"[^A-Za-z0-9_.-]", "_", job_id)
        for base_dir in (_results_cache_dir(), save_dir):
            if base_dir:
                cand = os.path.join(base_dir, f"{safe_jid}.mp4")
                if os.path.isfile(cand):
                    return cand
    return ""


def _find_ffmpeg_binary() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    if os.name == "nt":
        winget_link = os.path.join(
            os.environ.get("LOCALAPPDATA", ""),
            "Microsoft",
            "WinGet",
            "Links",
            "ffmpeg.exe",
        )
        if winget_link and os.path.isfile(winget_link):
            return winget_link
    return ""


def _extract_last_frame_png(video_path: str) -> bytes:
    if not video_path or not os.path.isfile(video_path):
        raise FileNotFoundError("Source video file not found.")

    cv2_err = ""
    try:
        import cv2  # type: ignore

        def _read_tail_with_cv2(seek_start: int | None) -> object | None:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                cap.release()
                return None
            try:
                if seek_start is not None and seek_start > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(seek_start))
                last_bgr = None
                while True:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    last_bgr = frame
                return last_bgr
            finally:
                cap.release()

        cap_probe = cv2.VideoCapture(video_path)
        frame_count = int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap_probe.isOpened() else 0
        cap_probe.release()

        last_bgr = None
        if frame_count > 12:
            last_bgr = _read_tail_with_cv2(frame_count - 12)
        if last_bgr is None:
            last_bgr = _read_tail_with_cv2(None)
        if last_bgr is not None:
            ok, buf = cv2.imencode(".png", last_bgr)
            if ok:
                return bytes(buf)
        cv2_err = "OpenCV could not decode any video frames."
    except Exception as exc:
        cv2_err = str(exc)

    ffmpeg_bin = _find_ffmpeg_binary()
    if ffmpeg_bin:
        for extra in (["-sseof", "-3"], []):
            cmd = [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                *extra,
                "-i",
                video_path,
                "-update",
                "1",
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "pipe:1",
            ]
            proc = subprocess.run(cmd, capture_output=True, timeout=30)
            if proc.returncode == 0 and proc.stdout.startswith(b"\x89PNG"):
                return proc.stdout
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to extract last frame via ffmpeg ({stderr or cv2_err}).")

    raise RuntimeError(f"Failed to extract last frame: {cv2_err or 'neither cv2 nor ffmpeg could decode video.'}")


def _ensure_item_temp_dir(item: dict) -> str:
    temp_dir = item.get("temp_dir") or ""
    if not temp_dir:
        os.makedirs(_queue_files_dir(), exist_ok=True)
        temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
        os.makedirs(temp_dir, exist_ok=True)
        item["temp_dir"] = temp_dir
    else:
        os.makedirs(temp_dir, exist_ok=True)
    return temp_dir


def _ensure_item_multipart(item: dict) -> None:
    if item.get("payload_type") == "multipart":
        return
    jp = dict(item.get("json_payload") or {})
    fields: dict[str, str] = {
        "model": str(jp.get("model", "minimax-h3") or "minimax-h3"),
        "prompt": str(jp.get("prompt", item.get("prompt", "")) or item.get("prompt", "")),
        "size": str(jp.get("size", item.get("size", "1024x576")) or item.get("size", "1024x576")),
        "seconds": str(jp.get("seconds", item.get("seconds", "5")) or item.get("seconds", "5")),
        "gufo": json.dumps(jp.get("gufo") or {}),
    }
    if jp.get("negative_prompt"):
        fields["negative_prompt"] = str(jp["negative_prompt"])
    if "loras" in jp:
        fields["loras"] = json.dumps(jp["loras"])
    item["payload_type"] = "multipart"
    item["form_fields"] = fields
    item["json_payload"] = {}
    if not isinstance(item.get("files"), list):
        item["files"] = []


def _attach_first_frame_bytes_to_item(item: dict, png_bytes: bytes, filename: str = "chained_first_frame.png") -> None:
    temp_dir = _ensure_item_temp_dir(item)

    safe_fn = os.path.basename(filename) or "chained_first_frame.png"
    dest_path = os.path.join(temp_dir, f"ff_{safe_fn}")
    with open(dest_path, "wb") as f:
        f.write(png_bytes)

    _ensure_item_multipart(item)

    kept_files = [tuple(f) for f in (item.get("files") or []) if f[0] != "first_frame"]
    kept_files.append(("first_frame", safe_fn, dest_path))
    item["files"] = kept_files


def _public_result_entry(res: dict) -> dict:
    out = {k: v for k, v in res.items() if k != "files"}
    attached = []
    for entry in res.get("files") or []:
        if isinstance(entry, (list, tuple)) and len(entry) >= 3:
            field, name, path = str(entry[0]), str(entry[1]), str(entry[2])
            if path and os.path.isfile(path):
                attached.append({"field": field, "name": name})
    out["attached_files"] = attached
    out["has_latents"] = bool(_has_cached_latents(res))
    return out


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
                        (idx, str(res.get("id") or f"res_{idx}"), json.dumps(res))
                        for idx, res in enumerate(_SHARED_RESULTS)
                        if isinstance(res, dict)
                    ],
                )
        finally:
            conn.close()
    except Exception:
        pass


def _load_persistent_state() -> None:
    global _QUEUE_SEQ, _RESULTS_SEQ, _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR
    global _QUEUE_ACTIVE, _PAUSE_AFTER_CURRENT
    with _SHARED_QUEUE_LOCK:
        _QUEUE_ACTIVE = False
        _PAUSE_AFTER_CURRENT = False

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

    migrated_from_json = False
    if not loaded_q and not loaded_res:
        json_path = _state_file_path()
        if os.path.isfile(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    meta.setdefault("queue_seq", str(data.get("queue_seq", 1) or 1))
                    meta.setdefault("results_seq", str(data.get("results_seq", 1) or 1))
                    meta.setdefault("last_message", str(data.get("last_message", "") or ""))
                    meta.setdefault("last_error", "1" if data.get("last_error") else "0")
                    if isinstance(data.get("queue"), list):
                        loaded_q = [q for q in data["queue"] if isinstance(q, dict) and "id" in q]
                    if isinstance(data.get("results"), list):
                        loaded_res = [r for r in data["results"] if isinstance(r, dict) and "id" in r]
                    migrated_from_json = bool(loaded_q or loaded_res)
            except Exception:
                pass

    with _SHARED_QUEUE_LOCK:
        _QUEUE_SEQ = max(_QUEUE_SEQ, int(meta.get("queue_seq", "1") or 1))
        _RESULTS_SEQ = max(_RESULTS_SEQ, int(meta.get("results_seq", "1") or 1))
        _QUEUE_LAST_MESSAGE = str(meta.get("last_message", "") or "")
        _QUEUE_LAST_ERROR = meta.get("last_error", "0") == "1"
        restored_q = []
        for item in loaded_q:
            if item.get("status") in ("running", "paused"):
                item["status"] = "queued"
                item["progress"] = 0
                item["backend_job_id"] = ""
                item["status_text"] = "Queued (restored)"
            item["cancelled"] = False
            restored_q.append(item)
        _SHARED_QUEUE[:] = restored_q
        _SHARED_RESULTS[:] = loaded_res
        if migrated_from_json:
            _save_persistent_state_locked()


def _log_line(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with _TERMINAL_LOG_LOCK:
        _TERMINAL_LOGS.append(line)
    try:
        print(line, flush=True)
    except Exception:
        pass


def _cleanup_queue_item_files(item: dict) -> None:
    temp_dir = item.get("temp_dir")
    if temp_dir and os.path.isdir(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    item["temp_dir"] = ""


def _extract_gufo_opts(item: dict) -> dict:
    if item.get("payload_type") == "multipart":
        raw = (item.get("form_fields") or {}).get("gufo", "{}")
        try:
            return json.loads(raw) if isinstance(raw, str) else {}
        except Exception:
            return {}
    return dict((item.get("json_payload") or {}).get("gufo") or {})


def _public_queue_item(item: dict) -> dict:
    gufo_opts = _extract_gufo_opts(item)
    if item.get("payload_type") == "multipart":
        fields = item.get("form_fields") or {}
        model = fields.get("model", "minimax-h3")
        neg = fields.get("negative_prompt", "")
    else:
        jp = item.get("json_payload") or {}
        model = jp.get("model", "minimax-h3")
        neg = jp.get("negative_prompt", "")
    attached_files = []
    q_id_enc = urllib.parse.quote(str(item["id"]), safe="")
    for idx, entry in enumerate(item.get("files") or []):
        if isinstance(entry, (list, tuple)) and len(entry) >= 3:
            field, name, path = str(entry[0]), str(entry[1]), str(entry[2])
            if path and os.path.isfile(path):
                attached_files.append({
                    "index": idx,
                    "field": field,
                    "name": name,
                    "url": f"/api/queue/{q_id_enc}/files/{idx}",
                })
    return {
        "id": item["id"],
        "name": str(item.get("name") or item["id"]),
        "tab": item["tab"],
        "prompt": item["prompt"],
        "negative_prompt": neg,
        "model": model,
        "size": item["size"],
        "seconds": item["seconds"],
        "steps": item["steps"],
        "step_reuse": item["step_reuse"],
        "seed": gufo_opts.get("seed", ""),
        "cfg_scale": gufo_opts.get("cfg_scale", 1.0),
        "active_blocks": gufo_opts.get("active_blocks", 50),
        "match_aspect": not gufo_opts.get("lock_resolution", True),
        "vae_fp32": bool(gufo_opts.get("vae_fp32", False)),
        "ref_token_upscale": bool(gufo_opts.get("ref_token_upscale", True)),
        "disable_teacache": bool(gufo_opts.get("disable_teacache", False)),
        "dense_attention": bool(gufo_opts.get("dense_attention", False)),
        "s3_corrector": gufo_opts["s3_corrector"] if "s3_corrector" in gufo_opts else None,
        "hf_detail_boost": float(gufo_opts["hf_detail_boost"]) if gufo_opts.get("hf_detail_boost") is not None else 0.18,
        "face_refine": bool(gufo_opts.get("face_refine", False)),
        "face_refine_denoise": float(gufo_opts["face_refine_denoise"]) if gufo_opts.get("face_refine_denoise") is not None else 0.45,
        "face_refine_steps": int(gufo_opts.get("face_refine_steps", 6) or 6),
        "face_refine_size": int(gufo_opts.get("face_refine_size", 384) or 384),
        "decode_audio": bool(gufo_opts.get("decode_audio", True)),
        "output_format": str(gufo_opts.get("output_format", "") or ""),
        "gufo_preset": str(gufo_opts.get("preset", "") or ""),
        "chain_last_frame": bool(item.get("chain_last_frame", False)),
        "chain_after_queue_id": str(item.get("chain_after_queue_id", "") or ""),
        "post_upscale_target": str(item.get("post_upscale_target", "none") or "none"),
        "post_upscale_mode": str(item.get("post_upscale_mode", "quality") or "quality"),
        "loras": _extract_item_loras(item),
        "attached_files": attached_files,
        "upscale_target": str(item.get("upscale_target", "") or ""),
        "upscale_scale": item.get("upscale_scale", 2),
        "upscale_mode": item.get("upscale_mode", "fast"),
        "upscale_steps": int(item.get("upscale_steps", 0) or 0),
        "face_refine_source_res_id": str(item.get("face_refine_source_res_id", "") or ""),
        "face_refine_source_job_id": str(item.get("face_refine_source_job_id", "") or ""),
        "face_refine_mode": str(item.get("face_refine_mode", "auto") or "auto"),
        "face_refine_source_name": str(item.get("face_refine_source_name", "") or ""),
        "status": item["status"],
        "progress": item.get("progress", 0),
        "status_text": item.get("status_text", ""),
        "started_at": item.get("started_at", 0),
        "backend_job_id": item.get("backend_job_id", ""),
        "error": item.get("error", ""),
    }


def _extract_item_loras(item: dict) -> object | None:
    if item.get("payload_type") == "multipart":
        raw = (item.get("form_fields") or {}).get("loras")
        if isinstance(raw, str) and raw.strip():
            try:
                return json.loads(raw)
            except Exception:
                return None
        return None
    jp = item.get("json_payload") or {}
    return jp.get("loras") if "loras" in jp else None


def _build_result_params(item: dict) -> dict:
    pub = _public_queue_item(item)
    gufo_opts = _extract_gufo_opts(item)
    params = {
        "tab": pub["tab"],
        "prompt": pub["prompt"],
        "negative_prompt": pub["negative_prompt"],
        "model": pub["model"],
        "size": pub["size"],
        "seconds": pub["seconds"],
        "steps": pub["steps"],
        "step_reuse": pub["step_reuse"],
        "seed": pub["seed"],
        "cfg_scale": pub["cfg_scale"],
        "active_blocks": pub["active_blocks"],
        "match_aspect": pub["match_aspect"],
        "vae_fp32": pub["vae_fp32"],
        "ref_token_upscale": pub["ref_token_upscale"],
        "disable_teacache": pub["disable_teacache"],
        "dense_attention": pub["dense_attention"],
        "s3_corrector": pub["s3_corrector"],
        "hf_detail_boost": pub["hf_detail_boost"],
        "face_refine": pub["face_refine"],
        "face_refine_denoise": pub["face_refine_denoise"],
        "face_refine_steps": pub["face_refine_steps"],
        "face_refine_size": pub["face_refine_size"],
        "decode_audio": pub["decode_audio"],
        "chain_last_frame": pub["chain_last_frame"],
        "chain_after_queue_id": pub["chain_after_queue_id"],
        "post_upscale_target": pub["post_upscale_target"],
        "post_upscale_mode": pub["post_upscale_mode"],
    }
    if pub.get("output_format"):
        params["output_format"] = pub["output_format"]
    if pub.get("gufo_preset"):
        params["gufo_preset"] = pub["gufo_preset"]
    known_gufo_keys = {
        "preset",
        "steps",
        "lock_resolution",
        "step_reuse",
        "vae_fp32",
        "ref_token_upscale",
        "disable_teacache",
        "dense_attention",
        "s3_corrector",
        "hf_detail_boost",
        "face_refine",
        "face_refine_denoise",
        "face_refine_steps",
        "face_refine_size",
        "cfg_scale",
        "active_blocks",
        "output_format",
        "seed",
        "decode_audio",
        "save_latents",
    }
    extra_gufo = {k: v for k, v in gufo_opts.items() if k not in known_gufo_keys}
    if extra_gufo:
        params["extra_gufo"] = extra_gufo
    loras = _extract_item_loras(item)
    if loras is not None:
        params["loras"] = loras
    return params


def _normalize_gen_params(updates: dict, base_gufo: dict, defaults: dict) -> tuple[bool, str, dict]:
    prompt = str(updates.get("prompt", defaults.get("prompt", "")) or "").strip()
    if not prompt:
        return False, "Prompt cannot be empty.", {}
    neg = str(updates.get("negative_prompt", defaults.get("negative_prompt", "")) or "").strip()
    size = str(updates.get("size", defaults.get("size", "1024x576")) or "1024x576")
    try:
        steps = int(updates.get("steps", defaults.get("steps", 35)) or 35)
    except (TypeError, ValueError):
        return False, "Steps must be a valid integer.", {}
    steps = max(1, min(200, steps))
    seconds = str(updates.get("seconds", defaults.get("seconds", "5")) or "5").strip()
    model = str(updates.get("model", defaults.get("model", "minimax-h3")) or "minimax-h3").strip()
    step_reuse = bool(updates.get("step_reuse", defaults.get("step_reuse", False)))
    match_aspect = bool(updates.get("match_aspect", defaults.get("match_aspect", False)))
    cfg_scale = min(20.0, max(1.0, float(updates.get("cfg_scale", defaults.get("cfg_scale", 1.0)) or 1.0)))
    active_blocks = min(50, max(3, int(updates.get("active_blocks", defaults.get("active_blocks", 50)) or 50)))
    seed_val = updates.get("seed", defaults.get("seed", ""))
    seed_raw = "" if seed_val is None else str(seed_val).strip()

    vae_fp32 = bool(updates.get("vae_fp32", base_gufo.get("vae_fp32", False)))
    ref_token_upscale = bool(updates.get("ref_token_upscale", base_gufo.get("ref_token_upscale", True)))
    disable_teacache = bool(updates.get("disable_teacache", base_gufo.get("disable_teacache", False)))
    dense_attention = bool(updates.get("dense_attention", base_gufo.get("dense_attention", False)))
    if "s3_corrector" in updates:
        s3_corrector_val = updates.get("s3_corrector")
    elif "s3_corrector" in base_gufo:
        s3_corrector_val = base_gufo.get("s3_corrector")
    else:
        s3_corrector_val = None
    raw_hf = updates.get("hf_detail_boost", base_gufo.get("hf_detail_boost"))
    hf_detail_boost = min(2.0, max(0.0, float(raw_hf))) if raw_hf not in (None, "") else 0.18
    face_refine = bool(updates.get("face_refine", base_gufo.get("face_refine", False)))
    raw_fr_denoise = updates.get("face_refine_denoise", base_gufo.get("face_refine_denoise"))
    face_refine_denoise = min(0.95, max(0.05, float(raw_fr_denoise))) if raw_fr_denoise not in (None, "") else 0.45
    face_refine_steps = min(32, max(2, int(updates.get("face_refine_steps", base_gufo.get("face_refine_steps", 6)) or 6)))
    raw_face_refine_size = int(updates.get("face_refine_size", base_gufo.get("face_refine_size", 384)) or 384)
    face_refine_size = min(1024, max(256, ((raw_face_refine_size + 16) // 32) * 32))

    is_dev = size == "256x256"
    is_ltx = model.lower().startswith("ltx")
    preset = ("development-256" if is_ltx else "dev") if is_dev else ("exact-1344x768" if size == "1344x768" else "exact")
    gufo_opts = dict(base_gufo)
    gufo_opts["preset"] = preset
    gufo_opts["steps"] = steps
    gufo_opts["lock_resolution"] = not match_aspect
    gufo_opts["step_reuse"] = step_reuse
    gufo_opts["vae_fp32"] = vae_fp32
    gufo_opts["ref_token_upscale"] = ref_token_upscale
    if disable_teacache:
        gufo_opts["disable_teacache"] = True
    else:
        gufo_opts.pop("disable_teacache", None)
    if dense_attention:
        gufo_opts["dense_attention"] = True
    else:
        gufo_opts.pop("dense_attention", None)
    if s3_corrector_val is None:
        gufo_opts.pop("s3_corrector", None)
    else:
        gufo_opts["s3_corrector"] = bool(s3_corrector_val)
    gufo_opts["hf_detail_boost"] = hf_detail_boost
    if face_refine:
        gufo_opts["face_refine"] = True
        gufo_opts["face_refine_denoise"] = face_refine_denoise
        gufo_opts["face_refine_steps"] = face_refine_steps
        gufo_opts["face_refine_size"] = face_refine_size
    else:
        gufo_opts.pop("face_refine", None)
        gufo_opts.pop("face_refine_denoise", None)
        gufo_opts.pop("face_refine_steps", None)
        gufo_opts.pop("face_refine_size", None)
    if cfg_scale > 1.0:
        gufo_opts["cfg_scale"] = cfg_scale
    else:
        gufo_opts.pop("cfg_scale", None)
    if active_blocks < 50 and not (step_reuse and active_blocks == 45):
        gufo_opts["active_blocks"] = active_blocks
    else:
        gufo_opts.pop("active_blocks", None)
    if is_dev:
        gufo_opts["output_format"] = "ppm"
    else:
        gufo_opts.pop("output_format", None)
    if seed_raw:
        try:
            gufo_opts["seed"] = int(seed_raw)
        except ValueError:
            return False, "Seed must be a valid integer.", {}
    else:
        gufo_opts.pop("seed", None)
    if "decode_audio" in updates:
        if updates.get("decode_audio") is False:
            gufo_opts["decode_audio"] = False
        else:
            gufo_opts.pop("decode_audio", None)

    return True, "", {
        "prompt": prompt,
        "negative_prompt": neg,
        "size": size,
        "steps": steps,
        "seconds": seconds,
        "model": model,
        "step_reuse": step_reuse,
        "gufo": gufo_opts,
    }


def _apply_gen_params_to_item(item: dict, normalized: dict) -> None:
    prompt = normalized["prompt"]
    neg = normalized["negative_prompt"]
    size = normalized["size"]
    steps = normalized["steps"]
    seconds = normalized["seconds"]
    model = normalized["model"]
    gufo_opts = normalized["gufo"]

    item["prompt"] = prompt
    item["size"] = size
    item["steps"] = str(steps)
    item["seconds"] = seconds
    item["step_reuse"] = normalized["step_reuse"]

    if item.get("payload_type") == "multipart":
        fields = item.setdefault("form_fields", {})
        fields["model"] = model
        fields["prompt"] = prompt
        fields["size"] = size
        fields["seconds"] = seconds
        fields["gufo"] = json.dumps(gufo_opts)
        if neg:
            fields["negative_prompt"] = neg
        else:
            fields.pop("negative_prompt", None)
    else:
        jp = item.setdefault("json_payload", {})
        jp["model"] = model
        jp["prompt"] = prompt
        jp["size"] = size
        try:
            jp["seconds"] = float(seconds)
        except ValueError:
            jp["seconds"] = 5.0
        jp["gufo"] = gufo_opts
        if neg:
            jp["negative_prompt"] = neg
        else:
            jp.pop("negative_prompt", None)


def _update_queue_item(
    item_id: str,
    updates: dict,
    uploaded_files: list[tuple[str, str, str]] | None = None,
    upload_temp_dir: str = "",
) -> tuple[bool, str]:
    with _SHARED_QUEUE_LOCK:
        item = next((q for q in _SHARED_QUEUE if q["id"] == item_id), None)
        if not item:
            if upload_temp_dir and os.path.isdir(upload_temp_dir):
                shutil.rmtree(upload_temp_dir, ignore_errors=True)
            return False, "Queue item not found."
        if item["status"] not in ("queued", "failed"):
            if upload_temp_dir and os.path.isdir(upload_temp_dir):
                shutil.rmtree(upload_temp_dir, ignore_errors=True)
            return False, "Cannot edit an active job."

        if item["tab"] == "upscale":
            if upload_temp_dir and os.path.isdir(upload_temp_dir):
                shutil.rmtree(upload_temp_dir, ignore_errors=True)
            if "name" in updates:
                item["name"] = _sanitize_video_name(str(updates.get("name", "") or ""), str(item.get("name") or item["id"]))
            scale = int(updates.get("upscale_scale", item.get("upscale_scale", 2)) or 2)
            if scale not in (2, 3):
                scale = 2
            mode = str(updates.get("upscale_mode", item.get("upscale_mode", "fast")) or "fast")
            if mode not in ("fast", "quality", "seedvr2-3b", "seedvr2-7b"):
                mode = "fast"
            item["upscale_scale"] = scale
            item["upscale_mode"] = mode
            if "upscale_target" in updates:
                ut = str(updates.get("upscale_target", "") or "").strip().lower()
                if ut == "4k":
                    ut = "2160p"
                item["upscale_target"] = ut if ut in ("720p", "1080p", "1440p", "2160p") else ""
            if "upscale_steps" in updates:
                us = int(updates.get("upscale_steps", 0) or 0)
                item["upscale_steps"] = max(0, min(50, us)) if mode in ("seedvr2-3b", "seedvr2-7b") else 0
            item["steps"] = (
                "SeedVR2 3B" if mode == "seedvr2-3b" else (
                    "SeedVR2 7B" if mode == "seedvr2-7b" else (
                        "RealESRGAN" if mode == "quality" else "ESPCN"
                    )
                )
            )
            item["prompt"] = re.sub(r"^\[Upscale \d+x\]", f"[Upscale {scale}x]", item["prompt"])
            _save_persistent_state_locked()
            return True, ""

        if item["tab"] == "face_refine":
            if upload_temp_dir and os.path.isdir(upload_temp_dir):
                shutil.rmtree(upload_temp_dir, ignore_errors=True)
            if "name" in updates:
                item["name"] = _sanitize_video_name(str(updates.get("name", "") or ""), str(item.get("name") or item["id"]))
            gufo_opts = _extract_gufo_opts(item)
            if "face_refine_size" in updates:
                raw_sz = int(updates.get("face_refine_size", 384) or 384)
                gufo_opts["face_refine_size"] = min(1024, max(256, ((raw_sz + 16) // 32) * 32))
            if "face_refine_denoise" in updates:
                try:
                    gufo_opts["face_refine_denoise"] = min(0.95, max(0.05, float(updates["face_refine_denoise"])))
                except (TypeError, ValueError):
                    pass
            if "face_refine_steps" in updates:
                try:
                    gufo_opts["face_refine_steps"] = min(32, max(2, int(updates["face_refine_steps"])))
                except (TypeError, ValueError):
                    pass
            if "seed" in updates:
                try:
                    sv = int(updates["seed"])
                    if sv >= 0:
                        gufo_opts["seed"] = sv
                except (TypeError, ValueError):
                    pass
            if "vae_fp32" in updates:
                gufo_opts["vae_fp32"] = bool(updates["vae_fp32"])
            gufo_opts["face_refine"] = True
            if item.get("payload_type") == "multipart":
                item.setdefault("form_fields", {})["gufo"] = json.dumps(gufo_opts)
            else:
                item.setdefault("json_payload", {})["gufo"] = gufo_opts
            fr_sz = gufo_opts.get("face_refine_size", 384)
            item["prompt"] = re.sub(r"^\[Face Refine \d+\]", f"[Face Refine {fr_sz}]", item["prompt"])
            _save_persistent_state_locked()
            return True, ""

        pub = _public_queue_item(item)
        ok, err, normalized = _normalize_gen_params(updates, _extract_gufo_opts(item), pub)
        if not ok:
            if upload_temp_dir and os.path.isdir(upload_temp_dir):
                shutil.rmtree(upload_temp_dir, ignore_errors=True)
            return False, err
        _apply_gen_params_to_item(item, normalized)
        if "name" in updates:
            item["name"] = _sanitize_video_name(str(updates.get("name", "") or ""), str(item.get("name") or item["id"]))
        if "post_upscale_target" in updates:
            put = str(updates.get("post_upscale_target", "none") or "none").strip().lower()
            item["post_upscale_target"] = put if put in ("none", "720p", "1080p", "1440p") else "none"
        if "post_upscale_mode" in updates:
            pum = str(updates.get("post_upscale_mode", "quality") or "quality").strip().lower()
            item["post_upscale_mode"] = pum if pum in ("fast", "quality", "seedvr2-3b", "seedvr2-7b") else "quality"
        if "loras" in updates:
            loras_val = updates.get("loras")
            if item.get("payload_type") == "multipart":
                fields = item.setdefault("form_fields", {})
                if loras_val is None:
                    fields.pop("loras", None)
                else:
                    fields["loras"] = json.dumps(loras_val)
            else:
                jp = item.setdefault("json_payload", {})
                if loras_val is None:
                    jp.pop("loras", None)
                else:
                    jp["loras"] = loras_val

        # File updates: first_frame, last_frame, reference_*
        uploads = list(uploaded_files or [])
        has_file_ops = bool(
            uploads
            or updates.get("remove_first_frame")
            or updates.get("remove_last_frame")
            or updates.get("clear_references")
            or "reference_order" in updates
        )
        if has_file_ops:
            existing_files = [tuple(f) for f in (item.get("files") or []) if isinstance(f, (list, tuple)) and len(f) >= 3]
            first_entry = next((f for f in existing_files if f[0] == "first_frame"), None)
            last_entry = next((f for f in existing_files if f[0] == "last_frame"), None)
            other_entries = [f for f in existing_files if f[0] not in ("first_frame", "last_frame") and not str(f[0]).startswith("reference_")]
            existing_refs = [f for f in existing_files if str(f[0]).startswith("reference_") and str(f[0]) != "reference_video_0"]
            # Also preserve reference_video_0 if present in other_entries
            other_entries = [f for f in existing_files if f[0] not in ("first_frame", "last_frame") and (str(f[0]) == "reference_video_0" or not str(f[0]).startswith("reference_"))]

            new_first = next((u for u in uploads if u[0] == "first_frame"), None)
            new_last = next((u for u in uploads if u[0] == "last_frame"), None)
            new_refs = [u for u in uploads if str(u[0]).startswith("reference_") and str(u[0]) != "reference_video_0"]

            dest_dir = _ensure_item_temp_dir(item)

            def _adopt(entry: tuple[str, str, str], prefix: str) -> tuple[str, str, str]:
                fld, orig_name, src_path = str(entry[0]), str(entry[1]), str(entry[2])
                safe_fn = os.path.basename(orig_name) or f"{fld}.bin"
                dest_path = os.path.join(dest_dir, f"{prefix}_{uuid.uuid4().hex[:6]}_{safe_fn}")
                if os.path.abspath(src_path) != os.path.abspath(dest_path):
                    shutil.move(src_path, dest_path)
                return (fld, safe_fn, dest_path)

            if new_first is not None:
                first_entry = _adopt(new_first, "ff")
            elif updates.get("remove_first_frame"):
                first_entry = None

            if new_last is not None:
                last_entry = _adopt(new_last, "lf")
            elif updates.get("remove_last_frame"):
                last_entry = None

            final_refs: list[tuple[str, str, str]] = []
            if updates.get("clear_references"):
                final_refs = []
            elif "reference_order" in updates and isinstance(updates.get("reference_order"), list):
                existing_by_idx = {str(idx): f for idx, f in enumerate(existing_files)}
                existing_by_field = {str(f[0]): f for f in existing_refs}
                for tok in updates["reference_order"]:
                    if len(final_refs) >= 9:
                        break
                    s = str(tok or "")
                    if s.startswith("existing:"):
                        key = s[len("existing:"):]
                        cand = existing_by_idx.get(key) or existing_by_field.get(key)
                        if cand and str(cand[0]).startswith("reference_") and str(cand[0]) != "reference_video_0":
                            final_refs.append(cand)
                    elif s.startswith("new:"):
                        try:
                            nidx = int(s[len("new:"):])
                            if 0 <= nidx < len(new_refs):
                                final_refs.append(_adopt(new_refs[nidx], "ref"))
                        except ValueError:
                            pass
                    elif s in existing_by_field:
                        final_refs.append(existing_by_field[s])
            else:
                final_refs = list(existing_refs)
                for nr in new_refs:
                    if len(final_refs) >= 9:
                        break
                    final_refs.append(_adopt(nr, "ref"))

            rebuilt: list[tuple[str, str, str]] = []
            if first_entry is not None:
                rebuilt.append(("first_frame", first_entry[1], first_entry[2]))
            if last_entry is not None:
                rebuilt.append(("last_frame", last_entry[1], last_entry[2]))
            rebuilt.extend(other_entries)
            for r_idx, ref_entry in enumerate(final_refs[:9]):
                rebuilt.append((f"reference_{r_idx}", ref_entry[1], ref_entry[2]))

            kept_paths = {os.path.abspath(str(f[2])) for f in rebuilt if f[2]}
            for old_f in existing_files:
                old_p = str(old_f[2])
                if old_p and os.path.abspath(old_p) not in kept_paths and os.path.isfile(old_p):
                    try:
                        os.remove(old_p)
                    except OSError:
                        pass

            if rebuilt:
                _ensure_item_multipart(item)
            item["files"] = rebuilt

        if upload_temp_dir and os.path.isdir(upload_temp_dir):
            shutil.rmtree(upload_temp_dir, ignore_errors=True)

        if "chain_last_frame" in updates:
            has_ff = any(str(f[0]) == "first_frame" for f in (item.get("files") or []))
            chain_val = bool(updates.get("chain_last_frame")) and not has_ff
            item["chain_last_frame"] = chain_val
            if not chain_val:
                item["chain_after_queue_id"] = ""
            elif not item.get("chain_after_queue_id"):
                idx = next((i for i, q in enumerate(_SHARED_QUEUE) if q["id"] == item_id), -1)
                for prev_q in reversed(_SHARED_QUEUE[:idx] if idx > 0 else []):
                    if prev_q.get("size") != "256x256":
                        item["chain_after_queue_id"] = str(prev_q.get("id", "") or "")
                        break
        elif any(str(f[0]) == "first_frame" for f in (item.get("files") or [])):
            item["chain_last_frame"] = False
            item["chain_after_queue_id"] = ""

        _save_persistent_state_locked()
        return True, ""


def _public_queue_snapshot() -> dict:
    with _SHARED_QUEUE_LOCK:
        return {
            "queue": [_public_queue_item(item) for item in _SHARED_QUEUE],
            "results": [_public_result_entry(r) for r in _SHARED_RESULTS],
            "last_message": _QUEUE_LAST_MESSAGE,
            "last_error": _QUEUE_LAST_ERROR,
            "queue_active": _QUEUE_ACTIVE,
            "pause_after_current": _PAUSE_AFTER_CURRENT,
        }


def _start_queue() -> dict:
    global _QUEUE_ACTIVE, _PAUSE_AFTER_CURRENT, _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR
    with _SHARED_QUEUE_LOCK:
        _QUEUE_ACTIVE = True
        _PAUSE_AFTER_CURRENT = False
        _QUEUE_LAST_MESSAGE = "Queue started."
        _QUEUE_LAST_ERROR = False
        _QUEUE_COND.notify_all()
    return _public_queue_snapshot()


def _toggle_pause_after_current(enabled: bool | None = None) -> dict:
    global _PAUSE_AFTER_CURRENT
    with _SHARED_QUEUE_LOCK:
        _PAUSE_AFTER_CURRENT = (not _PAUSE_AFTER_CURRENT) if enabled is None else bool(enabled)
        _QUEUE_COND.notify_all()
    return _public_queue_snapshot()


def _stop_queue() -> dict:
    global _QUEUE_ACTIVE, _PAUSE_AFTER_CURRENT
    with _SHARED_QUEUE_LOCK:
        _QUEUE_ACTIVE = False
        _PAUSE_AFTER_CURRENT = False
        _QUEUE_COND.notify_all()
    return _public_queue_snapshot()


def _move_queue_item(item_id: str, direction: str) -> bool:
    with _SHARED_QUEUE_LOCK:
        queued_indices = [i for i, q in enumerate(_SHARED_QUEUE) if q["status"] == "queued"]
        idx = next((i for i, q in enumerate(_SHARED_QUEUE) if q["id"] == item_id), -1)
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


def _multipart_encode(fields: dict[str, str], files: list[tuple[str, str, str]]) -> tuple[str, bytes]:
    boundary = f"----GufoBoundary{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(str(v).encode("utf-8"))
        chunks.append(b"\r\n")
    for field_name, filename, path in files:
        safe_name = os.path.basename(filename or "file.bin").replace('"', "_")
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{safe_name}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
        )
        with open(path, "rb") as f:
            chunks.append(f.read())
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode("ascii"))
    return f"multipart/form-data; boundary={boundary}", b"".join(chunks)


def _format_duration_py(ms: float) -> str:
    total_sec = max(0, int(ms // 1000))
    h = total_sec // 3600
    m = (total_sec % 3600) // 60
    s = total_sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def _run_upscale_queue_item(item: dict, backend_url: str) -> None:
    global _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR, _RESULTS_SEQ
    scale = int(item.get("upscale_scale", 2) or 2)
    mode = str(item.get("upscale_mode", "fast") or "fast")
    upscale_target = str(item.get("upscale_target", "") or "").strip().lower()
    if upscale_target == "4k":
        upscale_target = "2160p"
    target_height = {"720p": 720, "1080p": 1080, "1440p": 1440, "2160p": 2160}.get(upscale_target, 0)
    upscale_steps = int(item.get("upscale_steps", 0) or 0)
    if mode not in ("seedvr2-3b", "seedvr2-7b"):
        upscale_steps = 0
    task_dir = tempfile.mkdtemp(prefix="gufo_upscale_")
    src_path = os.path.join(task_dir, "source.mp4")

    try:
        up_file = item.get("upscale_file")
        prev_task_id = item.get("upscale_source_task_id", "")
        prev_job_id = item.get("upscale_source_job_id", "")
        if up_file and os.path.isfile(up_file):
            shutil.copy2(up_file, src_path)
        elif prev_task_id:
            with _UPSCALE_TASKS_LOCK:
                prev = _UPSCALE_TASKS.get(prev_task_id)
                prev_path = prev.get("output_path", "") if prev else ""
            if not prev_path or not os.path.isfile(prev_path):
                cand = os.path.join(_results_cache_dir(), f"{re.sub(r'[^A-Za-z0-9_.-]', '_', prev_task_id)}.mp4")
                if os.path.isfile(cand):
                    prev_path = cand
            if not prev_path or not os.path.isfile(prev_path):
                raise RuntimeError("Source upscaled video not found.")
            shutil.copy2(prev_path, src_path)
        elif prev_job_id:
            cached_cand = os.path.join(_results_cache_dir(), f"{re.sub(r'[^A-Za-z0-9_.-]', '_', prev_job_id)}.mp4")
            if os.path.isfile(cached_cand):
                shutil.copy2(cached_cand, src_path)
            else:
                src_url = f"{backend_url.rstrip('/')}/v1/videos/{urllib.parse.quote(prev_job_id, safe='')}/content"
                with urllib.request.urlopen(src_url, timeout=60) as resp, open(src_path, "wb") as out_f:
                    shutil.copyfileobj(resp, out_f)
        else:
            raise RuntimeError("Missing source video for upscale.")

        task_id = f"up_{uuid.uuid4().hex[:12]}"
        with _UPSCALE_TASKS_LOCK:
            _UPSCALE_TASKS[task_id] = {
                "id": task_id,
                "status": "queued",
                "progress": 0,
                "frame": 0,
                "total_frames": 0,
                "scale": scale,
                "mode": mode,
                "backend": mode,
                "in_width": 0,
                "in_height": 0,
                "out_width": 0,
                "out_height": 0,
                "duration_sec": 0.0,
                "output_path": "",
                "output_url": "",
                "error": "",
                "cancelled": False,
            }
        target_label = "4K" if upscale_target == "2160p" else (upscale_target or f"{scale}x")
        with _SHARED_QUEUE_LOCK:
            item["backend_job_id"] = task_id
            item["status_text"] = f"Starting {target_label} AI upscale..."
        _log_line(f"Queue {item['id']}: started {target_label} upscale ({mode}" + (f", {upscale_steps} steps)" if upscale_steps > 0 else ")"))

        worker = threading.Thread(
            target=_run_video_upscale_task,
            args=(task_id, src_path, scale, mode, target_height, upscale_steps),
            daemon=True,
        )
        worker.start()

        while True:
            with _SHARED_QUEUE_LOCK:
                if item.get("cancelled"):
                    with _UPSCALE_TASKS_LOCK:
                        t = _UPSCALE_TASKS.get(task_id)
                        if t:
                            t["cancelled"] = True
                    _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
                    _cleanup_queue_item_files(item)
                    _QUEUE_LAST_MESSAGE = "Upscale cancelled."
                    _QUEUE_LAST_ERROR = False
                    return
            with _UPSCALE_TASKS_LOCK:
                sj = dict(_UPSCALE_TASKS.get(task_id) or {})
            pct = int(sj.get("progress", 0) or 0)
            total_f = int(sj.get("total_frames", 0) or 0)
            cur_f = int(sj.get("frame", 0) or 0)
            frame_info = f" ({cur_f}/{total_f} frames)" if total_f else ""
            with _SHARED_QUEUE_LOCK:
                item["progress"] = pct
                item["status_text"] = f"Upscale {scale}x: {sj.get('status', 'in_progress')} ({pct}%){frame_info}"

            status = sj.get("status")
            if status == "completed":
                elapsed = _format_duration_py(time.time() * 1000.0 - item["started_at"])
                res_id = f"res_{_RESULTS_SEQ}"
                video_name = _sanitize_video_name(str(item.get("name", "") or ""), item["id"])
                os.makedirs(_results_cache_dir(), exist_ok=True)
                cached_out = _unique_mp4_path(_results_cache_dir(), video_name)
                if sj.get("output_path") and os.path.isfile(sj["output_path"]):
                    try:
                        shutil.copy2(sj["output_path"], cached_out)
                    except Exception:
                        pass
                res_entry = {
                    "id": res_id,
                    "name": video_name,
                    "source_queue_id": item["id"],
                    "job": {
                        "id": sj["id"],
                        "name": video_name,
                        "upscale_task_id": sj["id"],
                        "content_url": f"/api/results/{res_id}/content",
                        "output_format": "mp4",
                        "size": f"{sj['out_width']}x{sj['out_height']}",
                        "seconds": f"{sj['duration_sec']:.1f}" if sj.get("duration_sec") else item["seconds"],
                        "elapsed": elapsed,
                    },
                    "prompt": item["prompt"],
                    "preset": f"upscale {target_label} ({sj.get('backend') or mode}" + (f", {upscale_steps} steps)" if upscale_steps > 0 else ")"),
                    "cached_path": cached_out if os.path.isfile(cached_out) else sj.get("output_path", ""),
                    "params": {
                        "tab": "upscale",
                        "upscale_mode": mode,
                        "upscale_target": upscale_target,
                        "upscale_scale": scale,
                        "upscale_steps": upscale_steps,
                        "source_size": (
                            f"{sj['in_width']}x{sj['in_height']}"
                            if sj.get("in_width") and sj.get("in_height")
                            else ""
                        ),
                        "upscale_source_job_id": prev_job_id,
                        "upscale_source_task_id": prev_task_id,
                        "upscale_source_file": str(
                            item.get("upscale_source_name", "")
                            or (os.path.basename(up_file) if up_file else "")
                        ),
                    },
                }
                with _SHARED_QUEUE_LOCK:
                    _RESULTS_SEQ += 1
                    _SHARED_RESULTS.append(res_entry)
                    _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
                    _cleanup_queue_item_files(item)
                    _QUEUE_LAST_MESSAGE = f"Upscaled {scale}x ({sj['out_width']}x{sj['out_height']}) in {elapsed}."
                    _QUEUE_LAST_ERROR = False
                    _save_persistent_state_locked()
                _log_line(f"Queue {item['id']}: completed upscale {sj['out_width']}x{sj['out_height']} in {elapsed}")
                return
            if status in ("failed", "cancelled"):
                raise RuntimeError(sj.get("error") or f"Upscale {status}")
            time.sleep(0.4)
    except Exception as exc:
        with _SHARED_QUEUE_LOCK:
            if item.get("cancelled"):
                _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
                _QUEUE_LAST_MESSAGE = "Upscale cancelled."
                _QUEUE_LAST_ERROR = False
            else:
                item["status"] = "failed"
                item["error"] = str(exc)
                item["status_text"] = f"Upscale error: {exc}"
                _QUEUE_LAST_MESSAGE = f"Upscale error: {exc}"
                _QUEUE_LAST_ERROR = True
            _save_persistent_state_locked()


def _align_h3_frames(requested: int) -> int:
    if requested <= 5:
        return 5
    return ((requested - 5 + 16) // 17) * 17 + 5


def _wait_backend_ready(item: dict, backend_url: str) -> bool:
    global _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR
    ready_url = f"{backend_url.rstrip('/')}/ready"
    deadline = time.monotonic() + 60.0
    while time.monotonic() < deadline:
        with _SHARED_QUEUE_LOCK:
            if item.get("cancelled"):
                _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
                _cleanup_queue_item_files(item)
                _QUEUE_LAST_MESSAGE = "Job cancelled."
                _QUEUE_LAST_ERROR = False
                _save_persistent_state_locked()
                return False
        try:
            with urllib.request.urlopen(ready_url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        with _SHARED_QUEUE_LOCK:
            item["status_text"] = "Waiting for video backend to be ready..."
        time.sleep(1.0)
    return True


def _submit_backend_video_request(submit_url: str, ctype: str, body: bytes) -> str:
    req = urllib.request.Request(submit_url, data=body, headers={"Content-Type": ctype}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            job = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as http_exc:
        err_msg = f"HTTP {http_exc.code}"
        try:
            err_data = json.loads(http_exc.read().decode("utf-8"))
            err_msg = (err_data.get("error") or {}).get("message") or err_msg
        except Exception:
            pass
        raise RuntimeError(err_msg) from http_exc
    job_id = str(job.get("id") or "")
    if not job_id:
        raise RuntimeError("Backend did not return a job id.")
    return job_id


def _poll_backend_video_job(item: dict, backend_url: str, job_id: str) -> dict | None:
    global _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR
    poll_url = f"{backend_url.rstrip('/')}/v1/videos/{urllib.parse.quote(job_id, safe='')}"
    while True:
        with _SHARED_QUEUE_LOCK:
            if item.get("cancelled"):
                try:
                    del_req = urllib.request.Request(poll_url, method="DELETE")
                    urllib.request.urlopen(del_req, timeout=10).close()
                except Exception:
                    pass
                _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
                _cleanup_queue_item_files(item)
                _QUEUE_LAST_MESSAGE = "Job cancelled."
                _QUEUE_LAST_ERROR = False
                return None
            if item["status"] == "paused":
                _QUEUE_COND.wait(timeout=1.0)
                continue

        try:
            with urllib.request.urlopen(poll_url, timeout=30) as sr:
                sj = json.loads(sr.read().decode("utf-8"))
        except urllib.error.HTTPError as http_exc:
            err_msg = f"HTTP {http_exc.code}"
            try:
                err_data = json.loads(http_exc.read().decode("utf-8"))
                err_msg = (err_data.get("error") or {}).get("message") or err_msg
            except Exception:
                pass
            raise RuntimeError(err_msg) from http_exc

        pct = sj.get("progress")
        pct = int(pct) if isinstance(pct, (int, float)) else 0
        stage = sj.get("checkpoint_stage")
        step = sj.get("checkpoint_step")
        total = sj.get("checkpoint_total")
        stage_info = f" [{stage}{f' {step}/{total}' if total else ''}]" if stage else ""
        status = sj.get("status", "")

        if status == "paused":
            with _SHARED_QUEUE_LOCK:
                item["status"] = "paused"
                item["progress"] = pct
                item["status_text"] = f"Paused{stage_info} ({pct}%). Click Resume to continue."
            continue

        if status == "completed":
            return sj

        if status == "failed":
            msg = (sj.get("error") or {}).get("message") or "Video generation failed"
            raise RuntimeError(msg)

        elapsed_ms = max(0.0, time.time() * 1000.0 - float(item.get("started_at") or (time.time() * 1000.0)))
        elapsed_str = _format_duration_py(elapsed_ms)
        rem_pct = max(0, 100 - pct)
        eta_str = (
            _format_duration_py(elapsed_ms * (100 - pct) / pct)
            if (pct >= 2 and elapsed_ms >= 500.0)
            else "--"
        )
        with _SHARED_QUEUE_LOCK:
            item["status"] = "running"
            item["progress"] = pct
            item["status_text"] = (
                f"Job {job_id}: in_progress (0% done, 100% rem · elapsed {elapsed_str}) — encoding prompt & loading weights"
                if pct == 0 and status == "in_progress"
                else f"Job {job_id}: {status} ({pct}% done, {rem_pct}% rem · elapsed {elapsed_str} · eta {eta_str}){stage_info}"
            )
        time.sleep(1.2)


def _persist_item_result_files(item: dict, res_id: str) -> list[list[str]]:
    if not item.get("files"):
        return []
    rf_dir = os.path.join(_results_files_dir(), res_id)
    persisted_files: list[list[str]] = []
    for idx, file_entry in enumerate(item.get("files") or []):
        if not isinstance(file_entry, (list, tuple)) or len(file_entry) < 3:
            continue
        field, orig_name, src_path = str(file_entry[0]), str(file_entry[1]), str(file_entry[2])
        if not src_path or not os.path.isfile(src_path):
            continue
        try:
            os.makedirs(rf_dir, exist_ok=True)
            safe_name = os.path.basename(orig_name) or f"{field}.bin"
            dest_path = os.path.join(rf_dir, f"{idx}_{safe_name}")
            shutil.copy2(src_path, dest_path)
            persisted_files.append([field, orig_name, dest_path])
        except OSError:
            pass
    return persisted_files


def _cache_backend_result_latents(backend_url: str, job_id: str, res_id: str) -> tuple[bool, str]:
    lat_dir = os.path.join(_results_latents_dir(), res_id)
    tmp_dir = lat_dir + ".partial"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        for fname in ("manifest.json", "video_final.f32", "audio_final.f32"):
            url = f"{backend_url.rstrip('/')}/v1/videos/{urllib.parse.quote(job_id, safe='')}/latents/{fname}"
            with urllib.request.urlopen(url, timeout=60) as resp, open(os.path.join(tmp_dir, fname), "wb") as out_f:
                shutil.copyfileobj(resp, out_f)
        if os.path.isdir(lat_dir):
            shutil.rmtree(lat_dir, ignore_errors=True)
        os.replace(tmp_dir, lat_dir)
        return True, lat_dir
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _log_line(f"Warning: could not cache latents for {job_id}: {exc}")
        return False, ""


def _inject_save_latents(item: dict) -> tuple[str, bytes]:
    if item["payload_type"] == "multipart":
        fields = dict(item["form_fields"])
        try:
            gufo_obj = json.loads(fields.get("gufo") or "{}")
            if isinstance(gufo_obj, dict) and gufo_obj.get("output_format", "mp4") != "ppm":
                gufo_obj["save_latents"] = True
                fields["gufo"] = json.dumps(gufo_obj)
        except Exception:
            pass
        return _multipart_encode(fields, item["files"])
    jp = copy.deepcopy(item["json_payload"])
    gufo_obj = jp.get("gufo")
    if not isinstance(gufo_obj, dict):
        gufo_obj = {}
        jp["gufo"] = gufo_obj
    if gufo_obj.get("output_format", "mp4") != "ppm":
        gufo_obj["save_latents"] = True
    return "application/json", json.dumps(jp).encode("utf-8")


def _run_face_refine_queue_item(item: dict, backend_url: str, vlm_manager: ManagedVlmServer | None) -> None:
    global _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR, _RESULTS_SEQ
    if vlm_manager is not None:
        vlm_manager.stop()

    try:
        if not _wait_backend_ready(item, backend_url):
            return

        src_res_id = str(item.get("face_refine_source_res_id", "") or "")
        src_job_id = str(item.get("face_refine_source_job_id", "") or "")
        fr_mode = str(item.get("face_refine_mode", "auto") or "auto").lower()

        target_res = None
        if src_res_id:
            with _SHARED_QUEUE_LOCK:
                target_res = next((r for r in _SHARED_RESULTS if r.get("id") == src_res_id), None)

        gufo_opts = _extract_gufo_opts(item)
        fields = {
            "model": str((item.get("form_fields") or {}).get("model") or "minimax-h3"),
            "gufo": json.dumps({
                k: gufo_opts[k]
                for k in (
                    "face_refine_size",
                    "face_refine_denoise",
                    "face_refine_steps",
                    "seed",
                    "vae_fp32",
                    "dense_attention",
                    "hf_detail_boost",
                )
                if k in gufo_opts
            }),
        }
        if item.get("size") and "x" in str(item["size"]):
            fields["size"] = str(item["size"])
        if item.get("seconds") and str(item["seconds"]) != "-":
            fields["seconds"] = str(item["seconds"])

        upload_files: list[tuple[str, str, str]] = []
        used_latents = False

        if fr_mode != "mp4" and (src_job_id or src_res_id):
            server_has_latents = False
            if src_job_id:
                try:
                    chk_url = f"{backend_url.rstrip('/')}/v1/videos/{urllib.parse.quote(src_job_id, safe='')}"
                    with urllib.request.urlopen(chk_url, timeout=10) as cr:
                        cj = json.loads(cr.read().decode("utf-8"))
                        server_has_latents = bool(cj.get("has_latents")) and cj.get("status") == "completed"
                except Exception:
                    server_has_latents = False
            if server_has_latents:
                fields["source_job_id"] = src_job_id
                used_latents = True
            elif src_res_id:
                lat_dir = str((target_res or {}).get("latents_dir") or os.path.join(_results_latents_dir(), src_res_id))
                m_path = os.path.join(lat_dir, "manifest.json")
                v_path = os.path.join(lat_dir, "video_final.f32")
                a_path = os.path.join(lat_dir, "audio_final.f32")
                if os.path.isfile(m_path) and os.path.isfile(v_path):
                    upload_files.append(("latent_manifest", "manifest.json", m_path))
                    upload_files.append(("latent_video", "video_final.f32", v_path))
                    if os.path.isfile(a_path):
                        upload_files.append(("latent_audio", "audio_final.f32", a_path))
                    used_latents = True

        if not used_latents:
            src_video = str(item.get("face_refine_video_file", "") or "")
            if not src_video or not os.path.isfile(src_video):
                src_video = _resolve_result_mp4_path(target_res)
            if not src_video or not os.path.isfile(src_video):
                raise RuntimeError("Source video MP4 and latent state were not found for Face Refine.")
            upload_files.append(("input_video", os.path.basename(src_video), src_video))

        ref_idx = 0
        for entry in item.get("files") or []:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                continue
            fld, orig_name, src_path = str(entry[0]), str(entry[1]), str(entry[2])
            if fld.startswith("reference_") and fld != "reference_video_0" and src_path and os.path.isfile(src_path):
                upload_files.append((f"reference_{ref_idx}", orig_name, src_path))
                ref_idx += 1
                if ref_idx >= 9:
                    break
        if ref_idx == 0 and not fields.get("source_job_id"):
            raise RuntimeError("Face Refine requires at least one Reference Image.")

        submit_url = f"{backend_url.rstrip('/')}/v1/videos/face-refine"
        ctype, body = _multipart_encode(fields, upload_files)
        job_id = _submit_backend_video_request(submit_url, ctype, body)

        with _SHARED_QUEUE_LOCK:
            item["backend_job_id"] = job_id
            item["status_text"] = f"Job {job_id}: Face Refine submitted ({'latents' if used_latents else 'MP4'})"
        _log_line(f"Queue {item['id']}: submitted face_refine job {job_id} ({'latents' if used_latents else 'MP4'})")

        sj = _poll_backend_video_job(item, backend_url, job_id)
        if sj is None:
            return

        elapsed = _format_duration_py(time.time() * 1000.0 - item["started_at"])
        fr_sz = int(gufo_opts.get("face_refine_size", 384) or 384)
        fr_steps = int(gufo_opts.get("face_refine_steps", 6) or 6)
        fr_denoise = float(gufo_opts.get("face_refine_denoise", 0.45) or 0.45)
        pub = _public_queue_item(item)
        res_id = f"res_{_RESULTS_SEQ}"
        video_name = _sanitize_video_name(str(item.get("name", "") or ""), item["id"])
        job_out = dict(sj)
        job_out["name"] = video_name
        job_out["elapsed"] = elapsed
        job_out["model"] = pub.get("model", "minimax-h3")
        job_out["seed"] = gufo_opts.get("seed", 42)
        cached_path = ""
        try:
            os.makedirs(_results_cache_dir(), exist_ok=True)
            cand = _unique_mp4_path(_results_cache_dir(), video_name)
            c_url = f"{backend_url.rstrip('/')}/v1/videos/{urllib.parse.quote(job_id, safe='')}/content"
            with urllib.request.urlopen(c_url, timeout=60) as cr, open(cand, "wb") as cf:
                shutil.copyfileobj(cr, cf)
            cached_path = cand
            job_out["content_url"] = f"/api/results/{res_id}/content"
        except Exception:
            pass

        params_out = _build_result_params(item)
        params_out["face_refine_used_latents"] = used_latents
        params_out["face_refine_source_name"] = str(item.get("face_refine_source_name", "") or src_res_id or src_job_id)
        params_out["face_refine_source_job_id"] = src_job_id
        params_out["face_refine_size"] = fr_sz
        params_out["face_refine_denoise"] = fr_denoise
        params_out["face_refine_steps"] = fr_steps

        res_entry = {
            "id": res_id,
            "name": video_name,
            "source_queue_id": item["id"],
            "job": job_out,
            "prompt": item["prompt"],
            "preset": f"face-refine {fr_sz} ({'latents' if used_latents else 'mp4'}, {fr_steps}st, d={fr_denoise})",
            "cached_path": cached_path,
            "params": params_out,
            "files": _persist_item_result_files(item, res_id),
            "has_latents": False,
        }
        with _SHARED_QUEUE_LOCK:
            _RESULTS_SEQ += 1
            _SHARED_RESULTS.append(res_entry)
            _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
            _cleanup_queue_item_files(item)
            _QUEUE_LAST_MESSAGE = f"Face Refine completed ({sj.get('size', item['size'])}) in {elapsed}."
            _QUEUE_LAST_ERROR = False
            _save_persistent_state_locked()
        _log_line(f"Queue {item['id']}: completed face_refine job {job_id} in {elapsed}")
    except Exception as exc:
        with _SHARED_QUEUE_LOCK:
            if item.get("cancelled"):
                _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
                _QUEUE_LAST_MESSAGE = "Job cancelled."
                _QUEUE_LAST_ERROR = False
            else:
                item["status"] = "failed"
                item["error"] = str(exc)
                item["status_text"] = f"Error: {exc}"
                _QUEUE_LAST_MESSAGE = f"Error: {exc}"
                _QUEUE_LAST_ERROR = True
                _save_persistent_state_locked()
                _log_line(f"Queue {item['id']}: face_refine failed ({exc})")


def _run_generation_queue_item(item: dict, backend_url: str, vlm_manager: ManagedVlmServer | None) -> None:
    global _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR, _RESULTS_SEQ
    if vlm_manager is not None:
        vlm_manager.stop()

    try:
        if not _wait_backend_ready(item, backend_url):
            return

        if item.get("chain_last_frame"):
            with _SHARED_QUEUE_LOCK:
                after_qid = str(item.get("chain_after_queue_id", "") or "")
                target_res = None
                if after_qid:
                    target_res = next(
                        (r for r in reversed(_SHARED_RESULTS) if r.get("source_queue_id") == after_qid),
                        None,
                    )
                    if not target_res:
                        raise RuntimeError(
                            f"Previous queued job ({after_qid}) did not produce a completed video for last-frame chaining."
                        )
                else:
                    target_res = next(
                        (r for r in reversed(_SHARED_RESULTS) if _resolve_result_mp4_path(r)),
                        None,
                    )
                    if not target_res:
                        raise RuntimeError("No completed video available to extract last frame from.")
                mp4_path = _resolve_result_mp4_path(target_res)
                if not mp4_path:
                    raise RuntimeError(
                        f"Completed video ({target_res.get('id', '?')}) has no local MP4 file for last-frame extraction."
                    )
                item["status_text"] = f"Extracting last frame from {target_res.get('id', 'previous video')}..."

            png_bytes = _extract_last_frame_png(mp4_path)
            with _SHARED_QUEUE_LOCK:
                if item.get("cancelled"):
                    _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
                    _cleanup_queue_item_files(item)
                    _QUEUE_LAST_MESSAGE = "Job cancelled."
                    _QUEUE_LAST_ERROR = False
                    _save_persistent_state_locked()
                    return
                _attach_first_frame_bytes_to_item(
                    item,
                    png_bytes,
                    f"{target_res.get('id', 'prev')}_last_frame.png",
                )
                _log_line(f"Queue {item['id']}: attached last frame from {target_res.get('id', '?')} as first_frame")

        submit_url = f"{backend_url.rstrip('/')}/v1/videos"
        ctype, body = _inject_save_latents(item)
        job_id = _submit_backend_video_request(submit_url, ctype, body)

        with _SHARED_QUEUE_LOCK:
            item["backend_job_id"] = job_id
            item["status_text"] = f"Job {job_id}: submitted"
        _log_line(f"Queue {item['id']}: submitted {item['tab']} job {job_id} ({item['size']}, {item['seconds']}s)")

        sj = _poll_backend_video_job(item, backend_url, job_id)
        if sj is None:
            return

        elapsed = _format_duration_py(time.time() * 1000.0 - item["started_at"])
        preset_str = f"{item['size']} / {item['steps']} steps{' / reuse' if item['step_reuse'] else ''}"
        pub = _public_queue_item(item)
        res_id = f"res_{_RESULTS_SEQ}"
        video_name = _sanitize_video_name(str(item.get("name", "") or ""), item["id"])
        job_out = dict(sj)
        job_out["name"] = video_name
        job_out["elapsed"] = elapsed
        job_out["model"] = pub.get("model", "")
        job_out["negative_prompt"] = pub.get("negative_prompt", "")
        job_out["steps"] = pub.get("steps", "")
        job_out["seed"] = pub.get("seed", "")
        job_out["cfg_scale"] = pub.get("cfg_scale", 1.0)
        cached_path = ""
        if sj.get("output_format") == "mp4":
            try:
                os.makedirs(_results_cache_dir(), exist_ok=True)
                cand = _unique_mp4_path(_results_cache_dir(), video_name)
                c_url = f"{backend_url.rstrip('/')}/v1/videos/{urllib.parse.quote(job_id, safe='')}/content"
                with urllib.request.urlopen(c_url, timeout=60) as cr, open(cand, "wb") as cf:
                    shutil.copyfileobj(cr, cf)
                cached_path = cand
                job_out["content_url"] = f"/api/results/{res_id}/content"
            except Exception:
                pass

        has_latents = False
        latents_dir = ""
        if sj.get("has_latents") and sj.get("output_format") == "mp4":
            with _SHARED_QUEUE_LOCK:
                item["status_text"] = "Caching post-denoise latent state..."
            has_latents, latents_dir = _cache_backend_result_latents(backend_url, job_id, res_id)

        post_target = str(item.get("post_upscale_target", "none") or "none").lower()
        post_mode = str(item.get("post_upscale_mode", "quality") or "quality").lower()
        if post_target in ("720p", "1080p", "1440p") and cached_path and os.path.isfile(cached_path):
            target_h = {"720p": 720, "1080p": 1080, "1440p": 1440}[post_target]
            with _SHARED_QUEUE_LOCK:
                item["status_text"] = f"Upscaling output to {post_target} ({post_mode})..."
            up_task_id = f"postup_{uuid.uuid4().hex[:12]}"
            with _UPSCALE_TASKS_LOCK:
                _UPSCALE_TASKS[up_task_id] = {
                    "id": up_task_id,
                    "status": "queued",
                    "progress": 0,
                    "frame": 0,
                    "total_frames": 0,
                    "scale": 2 if target_h <= 1080 else 3,
                    "mode": post_mode,
                    "backend": post_mode,
                    "in_width": 0,
                    "in_height": 0,
                    "out_width": 0,
                    "out_height": 0,
                    "duration_sec": 0.0,
                    "output_path": "",
                    "output_url": "",
                    "error": "",
                    "cancelled": False,
                }
            _run_video_upscale_task(
                up_task_id,
                cached_path,
                2 if target_h <= 1080 else 3,
                post_mode,
                target_height=target_h,
            )
            with _UPSCALE_TASKS_LOCK:
                up_res = dict(_UPSCALE_TASKS.get(up_task_id) or {})
            if up_res.get("status") == "completed" and up_res.get("output_path") and os.path.isfile(up_res["output_path"]):
                shutil.copy2(up_res["output_path"], cached_path)
                if up_res.get("out_width") and up_res.get("out_height"):
                    job_out["size"] = f"{up_res['out_width']}x{up_res['out_height']}"
                preset_str = f"{preset_str} / {post_target} ({post_mode})"
            elif up_res.get("error"):
                _log_line(f"Queue {item['id']}: post-gen upscale warning: {up_res['error']}")

        res_entry = {
            "id": res_id,
            "name": video_name,
            "source_queue_id": item["id"],
            "job": job_out,
            "prompt": item["prompt"],
            "preset": preset_str,
            "cached_path": cached_path,
            "params": _build_result_params(item),
            "files": _persist_item_result_files(item, res_id),
            "has_latents": has_latents,
            "latents_dir": latents_dir,
        }
        with _SHARED_QUEUE_LOCK:
            _RESULTS_SEQ += 1
            _SHARED_RESULTS.append(res_entry)
            _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
            _cleanup_queue_item_files(item)
            _QUEUE_LAST_MESSAGE = f"Completed ({sj.get('size', item['size'])}, {sj.get('seconds', item['seconds'])}s) in {elapsed}."
            _QUEUE_LAST_ERROR = False
            _save_persistent_state_locked()
        _log_line(f"Queue {item['id']}: completed job {job_id} in {elapsed}")
    except Exception as exc:
        with _SHARED_QUEUE_LOCK:
            if item.get("cancelled"):
                _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item["id"]]
                _QUEUE_LAST_MESSAGE = "Job cancelled."
                _QUEUE_LAST_ERROR = False
            else:
                item["status"] = "failed"
                item["error"] = str(exc)
                item["status_text"] = f"Error: {exc}"
                _QUEUE_LAST_MESSAGE = f"Error: {exc}"
                _QUEUE_LAST_ERROR = True
                _save_persistent_state_locked()
                _log_line(f"Queue {item['id']}: failed ({exc})")


def _queue_worker_loop(backend_url: str, vlm_manager: ManagedVlmServer | None) -> None:
    global _QUEUE_ACTIVE, _PAUSE_AFTER_CURRENT, _QUEUE_LAST_MESSAGE, _QUEUE_LAST_ERROR
    while True:
        with _SHARED_QUEUE_LOCK:
            while True:
                has_paused = any(q["status"] == "paused" for q in _SHARED_QUEUE)
                next_item = (
                    next((q for q in _SHARED_QUEUE if q["status"] == "queued"), None)
                    if (_QUEUE_ACTIVE and not has_paused)
                    else None
                )
                if next_item is not None:
                    next_item["status"] = "running"
                    next_item["error"] = ""
                    next_item["progress"] = 0
                    next_item["started_at"] = time.time() * 1000.0
                    next_item["status_text"] = "Submitting video job..."
                    break
                _QUEUE_COND.wait(timeout=1.0)

        try:
            if next_item["tab"] == "upscale":
                _run_upscale_queue_item(next_item, backend_url)
            elif next_item["tab"] == "face_refine":
                _run_face_refine_queue_item(next_item, backend_url, vlm_manager)
            else:
                _run_generation_queue_item(next_item, backend_url, vlm_manager)
        finally:
            with _SHARED_QUEUE_LOCK:
                if _PAUSE_AFTER_CURRENT:
                    _QUEUE_ACTIVE = False
                    _PAUSE_AFTER_CURRENT = False
                    if not _QUEUE_LAST_ERROR:
                        _QUEUE_LAST_MESSAGE = (
                            (_QUEUE_LAST_MESSAGE + " · " if _QUEUE_LAST_MESSAGE else "")
                            + "Queue paused after current video completed."
                        )
                    _save_persistent_state_locked()


def _ensure_queue_worker(backend_url: str, vlm_manager: ManagedVlmServer | None) -> None:
    global _QUEUE_WORKER_STARTED
    _load_persistent_state()
    with _SHARED_QUEUE_LOCK:
        if _QUEUE_WORKER_STARTED:
            return
        _QUEUE_WORKER_STARTED = True
    t = threading.Thread(
        target=_queue_worker_loop,
        args=(backend_url, vlm_manager),
        daemon=True,
    )
    t.start()


def _upscale_cache_dir() -> str:
    return (
        os.environ.get("GUFO_UPSCALE_CACHE_DIR")
        or os.path.join(_vision_cache_dir(), "upscale")
    )


def _get_upscale_session(mode: str) -> tuple[object | None, str]:
    mode_key = "quality" if mode == "quality" else "fast"
    with _UPSCALE_MODEL_LOCK:
        cached = _UPSCALE_SESSION_CACHE.get(mode_key)
        if cached is not None:
            return cached

        filename, url = _UPSCALE_MODELS[mode_key]
        dest_path = os.path.join(_upscale_cache_dir(), filename)
        if not _download_cached_file(url, dest_path, timeout_sec=60.0):
            return None, "opencl"

        try:
            import onnxruntime as ort  # type: ignore
        except ImportError:
            return None, "opencl"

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
            if active_ep == "CPUExecutionProvider":
                _log_line("Upscaler running on CPU (install 'onnxruntime-directml' for fast GPU acceleration)")
            _UPSCALE_SESSION_CACHE[mode_key] = (sess, label)
            return sess, label
        except Exception:
            return None, "opencl"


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


def _run_onnx_tiled(sess, inp_name: str, chw_float, fixed_hw: tuple[int, int] | None, model_scale: int, tile_size: int = 384, overlap: int = 16):
    import numpy as np  # type: ignore

    c, h, w = chw_float.shape
    if fixed_hw is not None:
        th, tw = fixed_hw
        step_y = max(32, th - overlap)
        step_x = max(32, tw - overlap)
    elif h <= tile_size and w <= tile_size:
        out = sess.run(None, {inp_name: chw_float[None, ...].astype(np.float32)})[0][0]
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

    batch = np.stack(batch_list, axis=0).astype(np.float32, copy=False)
    preds = sess.run(None, {inp_name: batch})[0]
    for idx, (y, x, ph, pw) in enumerate(tiles_meta):
        pred = preds[idx][:, :ph * model_scale, :pw * model_scale]
        oy1, ox1 = y * model_scale, x * model_scale
        oy2, ox2 = oy1 + ph * model_scale, ox1 + pw * model_scale
        acc[:, oy1:oy2, ox1:ox2] += pred
        weight[:, oy1:oy2, ox1:ox2] += 1.0

    return acc / np.maximum(weight, 1e-6)


def _upscale_frame(bgr, scale: int, mode: str, sess=None):
    import cv2  # type: ignore
    import numpy as np  # type: ignore

    h, w = bgr.shape[:2]
    out_w, out_h = w * scale, h * scale
    if sess is None:
        return _upscale_frame_opencl_fallback(bgr, out_w, out_h)

    inp_meta = sess.get_inputs()[0]
    inp_name = inp_meta.name
    shape = inp_meta.shape
    fixed_hw = None
    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
        fixed_hw = (shape[2], shape[3])

    if mode == "quality":
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        out_chw = _run_onnx_tiled(sess, inp_name, chw, fixed_hw, model_scale=4, tile_size=384, overlap=16)
        out_rgb = np.clip(np.transpose(out_chw, (1, 2, 0)), 0.0, 1.0)
        out_bgr = cv2.cvtColor((out_rgb * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        if out_bgr.shape[1] != out_w or out_bgr.shape[0] != out_h:
            out_bgr = cv2.resize(out_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return out_bgr

    # Fast mode: ESPCN 3x on Y channel in YCrCb
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y_chan = ycrcb[:, :, 0:1].astype(np.float32) / 255.0
    chw_y = np.transpose(y_chan, (2, 0, 1))
    out_y = _run_onnx_tiled(sess, inp_name, chw_y, fixed_hw, model_scale=3, tile_size=512, overlap=16)
    y_up = np.clip(out_y[0] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    if y_up.shape[1] != out_w or y_up.shape[0] != out_h:
        y_up = cv2.resize(y_up, (out_w, out_h), interpolation=cv2.INTER_AREA if scale < 3 else cv2.INTER_CUBIC)
    cr_up = cv2.resize(ycrcb[:, :, 1], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    cb_up = cv2.resize(ycrcb[:, :, 2], (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    merged = cv2.merge([y_up, cr_up, cb_up])
    return cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)


_FFMPEG_AMF_AVAILABLE: bool | None = None


def _ffmpeg_has_amf(ffmpeg_exe: str) -> bool:
    global _FFMPEG_AMF_AVAILABLE
    if _FFMPEG_AMF_AVAILABLE is not None:
        return _FFMPEG_AMF_AVAILABLE
    try:
        r = subprocess.run([ffmpeg_exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5)
        _FFMPEG_AMF_AVAILABLE = "h264_amf" in (r.stdout or "")
    except Exception:
        _FFMPEG_AMF_AVAILABLE = False
    return _FFMPEG_AMF_AVAILABLE


def _run_video_upscale_task(
    task_id: str,
    src_path: str,
    scale: int,
    mode: str,
    target_height: int = 0,
    steps: int = 0,
) -> None:
    out_dir = os.path.dirname(src_path)
    out_path = os.path.join(out_dir, f"upscaled_{scale}x.mp4")

    if mode in ("seedvr2-3b", "seedvr2-7b"):
        gufo_exe = _find_gufo_exe()
        seedvr2_dir = os.environ.get("GUFO_SEEDVR2_DIR") or r"C:\AI\gufo-upscaler-seedvr"
        if not gufo_exe:
            with _UPSCALE_TASKS_LOCK:
                t = _UPSCALE_TASKS.get(task_id)
                if t:
                    t["status"] = "failed"
                    t["error"] = "gufo.exe not found for SeedVR2 upscaling."
            return
        if not os.path.isdir(seedvr2_dir):
            with _UPSCALE_TASKS_LOCK:
                t = _UPSCALE_TASKS.get(task_id)
                if t:
                    t["status"] = "failed"
                    t["error"] = f"SeedVR2 weights directory not found: {seedvr2_dir}"
            return
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t:
                t["status"] = "in_progress"
                t["backend"] = "SeedVR2 3B (Gufo)" if mode == "seedvr2-3b" else "SeedVR2 7B (Gufo)"
                t["progress"] = 10
        cmd = [
            gufo_exe, "video",
            "--profile",
            "--model", seedvr2_dir,
            "--preset", f"{scale}x",
            "--reference-video", src_path,
            "--output", out_path,
        ]
        if target_height > 0:
            cmd.extend(["--output-height", str(target_height)])
        if steps > 0:
            cmd.extend(["--steps", str(steps)])
        cmd.append(mode)
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            out_lines: list[str] = []
            if proc.stdout is not None:
                for line in proc.stdout:
                    line_s = line.strip()
                    if line_s:
                        out_lines.append(line_s)
                        _log_line(f"SeedVR2: {line_s}")
                        m_done = re.search(r"\bdone\s+(\d{1,3})(?:\.\d+)?%", line_s)
                        m_pct = m_done or re.search(r"(\d{1,3})(?:\.\d+)?%", line_s)
                        m_frac = re.search(r"(\d+)\s*/\s*(\d+)", line_s)
                        if m_pct:
                            pct_val = max(10, min(99, int(m_pct.group(1))))
                            with _UPSCALE_TASKS_LOCK:
                                t = _UPSCALE_TASKS.get(task_id)
                                if t:
                                    t["progress"] = pct_val
                        elif m_frac:
                            num = int(m_frac.group(1))
                            den = int(m_frac.group(2))
                            if den > 0:
                                pct_val = max(10, min(99, int((num * 100) / den)))
                                with _UPSCALE_TASKS_LOCK:
                                    t = _UPSCALE_TASKS.get(task_id)
                                    if t:
                                        t["progress"] = pct_val
                    with _UPSCALE_TASKS_LOCK:
                        t = _UPSCALE_TASKS.get(task_id)
                        if t and t.get("cancelled"):
                            proc.kill()
                            t["status"] = "cancelled"
                            return
            rc = proc.wait()
            if rc != 0 or not os.path.isfile(out_path):
                err_txt = " | ".join(out_lines[-4:]) if out_lines else f"exit {rc}"
                raise RuntimeError(f"SeedVR2 failed: {err_txt}")
            with _UPSCALE_TASKS_LOCK:
                t = _UPSCALE_TASKS.get(task_id)
                if t and not t.get("cancelled"):
                    t["status"] = "completed"
                    t["progress"] = 100
                    t["output_path"] = out_path
                    t["output_url"] = f"/api/upscale-video/{task_id}/content"
        except Exception as exc:
            with _UPSCALE_TASKS_LOCK:
                t = _UPSCALE_TASKS.get(task_id)
                if t and not t.get("cancelled"):
                    t["status"] = "failed"
                    t["error"] = str(exc)
        return

    try:
        import cv2  # type: ignore
    except ImportError as exc:
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t:
                t["status"] = "failed"
                t["error"] = f"OpenCV (cv2) is required for video upscaling: {exc}"
        return

    sess, backend_label = _get_upscale_session(mode)

    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t:
                t["status"] = "failed"
                t["error"] = "Failed to open source video."
        return

    ffmpeg_proc = None
    writer = None
    try:
        in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if fps <= 0.0 or fps > 120.0:
            fps = 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if target_height > 0 and in_h > 0:
            out_h = int(target_height) & ~1
            out_w = int(round(in_w * (out_h / float(in_h)))) & ~1
        else:
            out_w = (in_w * scale) & ~1
            out_h = (in_h * scale) & ~1
        if in_w <= 0 or in_h <= 0 or out_w <= 0 or out_h <= 0:
            raise RuntimeError("Invalid source video dimensions.")

        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t:
                t["status"] = "in_progress"
                t["backend"] = backend_label
                t["in_width"] = in_w
                t["in_height"] = in_h
                t["out_width"] = out_w
                t["out_height"] = out_h
                t["total_frames"] = total_frames
                t["duration_sec"] = (total_frames / fps) if total_frames > 0 else 0.0

        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe:
            vcodec_args = (
                ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cqp", "-qp_i", "18", "-qp_p", "18"]
                if _ffmpeg_has_amf(ffmpeg_exe)
                else ["-c:v", "libx264", "-preset", "fast", "-crf", "18"]
            )
            cmd = [
                ffmpeg_exe,
                "-y",
                "-v", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{out_w}x{out_h}",
                "-r", f"{fps:.6f}",
                "-i", "-",
                "-i", src_path,
                "-map", "0:v:0",
                "-map", "1:a?",
                *vcodec_args,
                "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                "-movflags", "+faststart",
                out_path,
            ]
            ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (out_w, out_h))

        read_q: queue.Queue = queue.Queue(maxsize=4)
        write_q: queue.Queue = queue.Queue(maxsize=4)
        pipe_err: list[Exception] = []

        def _reader_worker() -> None:
            try:
                while True:
                    with _UPSCALE_TASKS_LOCK:
                        t = _UPSCALE_TASKS.get(task_id)
                        if not t or t.get("cancelled"):
                            break
                    ok, frm = cap.read()
                    if not ok or frm is None:
                        break
                    read_q.put(frm)
            except Exception as exc:
                pipe_err.append(exc)
            finally:
                read_q.put(None)

        def _writer_worker() -> None:
            try:
                while True:
                    buf = write_q.get()
                    if buf is None:
                        break
                    if ffmpeg_proc is not None and ffmpeg_proc.stdin is not None:
                        ffmpeg_proc.stdin.write(buf)
                    elif writer is not None:
                        writer.write(buf)
            except Exception as exc:
                pipe_err.append(exc)

        rt = threading.Thread(target=_reader_worker, daemon=True)
        wt = threading.Thread(target=_writer_worker, daemon=True)
        rt.start()
        wt.start()

        frame_idx = 0
        try:
            while True:
                with _UPSCALE_TASKS_LOCK:
                    t = _UPSCALE_TASKS.get(task_id)
                    if not t or t.get("cancelled"):
                        if t:
                            t["status"] = "cancelled"
                        return
                frame = read_q.get()
                if frame is None:
                    break
                up = _upscale_frame(frame, scale, mode, sess=sess)
                if up.shape[1] != out_w or up.shape[0] != out_h:
                    up = cv2.resize(up, (out_w, out_h), interpolation=cv2.INTER_AREA)
                write_q.put(up.tobytes() if ffmpeg_proc is not None else up)
                frame_idx += 1
                with _UPSCALE_TASKS_LOCK:
                    t = _UPSCALE_TASKS.get(task_id)
                    if t:
                        t["frame"] = frame_idx
                        if total_frames > 0:
                            t["progress"] = min(99, int((frame_idx * 100) / total_frames))
                if pipe_err:
                    raise pipe_err[0]
        finally:
            write_q.put(None)
            rt.join(timeout=2)
            wt.join(timeout=5)

        if ffmpeg_proc is not None:
            if ffmpeg_proc.stdin is not None:
                ffmpeg_proc.stdin.close()
            _, stderr_data = ffmpeg_proc.communicate()
            if ffmpeg_proc.returncode != 0:
                err_msg = stderr_data.decode("utf-8", errors="replace").strip() if stderr_data else f"exit {ffmpeg_proc.returncode}"
                raise RuntimeError(f"FFmpeg encode failed: {err_msg}")
        elif writer is not None:
            writer.release()
            writer = None

        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t and not t.get("cancelled"):
                t["status"] = "completed"
                t["progress"] = 100
                t["output_path"] = out_path
                t["output_url"] = f"/api/upscale-video/{task_id}/content"
                if total_frames <= 0:
                    t["total_frames"] = frame_idx
                    t["duration_sec"] = frame_idx / fps
    except Exception as exc:
        with _UPSCALE_TASKS_LOCK:
            t = _UPSCALE_TASKS.get(task_id)
            if t and not t.get("cancelled"):
                t["status"] = "failed"
                t["error"] = str(exc)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if ffmpeg_proc is not None and ffmpeg_proc.poll() is None:
            try:
                ffmpeg_proc.kill()
            except Exception:
                pass


def make_handler(
    backend_url: str,
    default_model: str,
    save_dir: str = "",
    default_vision_url: str = "",
    default_vision_model: str = "",
    vlm_manager: ManagedVlmServer | None = None,
):
    parsed = urllib.parse.urlsplit(backend_url)
    backend_host = parsed.hostname or "127.0.0.1"
    backend_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    video_content_re = re.compile(r"^/v1/videos/([^/]+)/content(?:\?.*)?$")

    _ensure_queue_worker(backend_url, vlm_manager)

    class ProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle(self) -> None:
            try:
                super().handle()
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError):
                self.close_connection = True

        def log_message(self, format: str, *args) -> None:
            pass

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self) -> None:
            model_label = "LTX-2.5" if default_model.lower().startswith("ltx") else "MiniMax H3"
            html = (
                HTML_PAGE.replace("DEFAULT_MODEL_PLACEHOLDER", default_model)
                .replace("DEFAULT_MODEL_LABEL_PLACEHOLDER", model_label)
                .replace("DEFAULT_VISION_URL_PLACEHOLDER", default_vision_url)
                .replace("DEFAULT_VISION_MODEL_PLACEHOLDER", default_vision_model)
            )
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _call_openai_vlm(
            self,
            vision_url: str,
            vision_model: str,
            valid_frames: list[str],
            vlm_prompt: str,
            is_gufo_managed: bool,
        ) -> list[dict]:
            if not vision_url.endswith("/chat/completions"):
                base = vision_url.rstrip("/")
                vision_url = (
                    f"{base}/chat/completions"
                    if base.endswith("/v1")
                    else f"{base}/v1/chat/completions"
                )
            content: list[dict] = [{"type": "text", "text": vlm_prompt}]
            for idx, frame_url in enumerate(valid_frames):
                content.append({"type": "text", "text": f"Frame {idx}:"})
                content.append({"type": "image_url", "image_url": {"url": frame_url}})

            max_frame_idx = max(0, len(valid_frames) - 1)
            schema = {
                "type": "object",
                "additionalProperties": False,
                "required": ["characters"],
                "properties": {
                    "characters": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["label", "description", "frame_index", "bbox"],
                            "properties": {
                                "label": {"type": "string"},
                                "description": {"type": "string"},
                                "frame_index": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": max_frame_idx,
                                },
                                "bbox": {
                                    "type": "array",
                                    "minItems": 4,
                                    "maxItems": 4,
                                    "items": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "maximum": 1000,
                                    },
                                },
                            },
                        },
                    }
                },
            }

            base_payload = {
                "model": vision_model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0,
                "max_tokens": 1536,
            }
            full_payload = dict(base_payload)
            full_payload["chat_template_kwargs"] = {
                "enable_thinking": False,
                "add_vision_id": True,
            }
            full_payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "detected_characters",
                    "strict": True,
                    "schema": schema,
                },
            }

            def post_vlm(payload_obj: dict) -> dict:
                http_req = urllib.request.Request(
                    vision_url,
                    data=json.dumps(payload_obj).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(http_req, timeout=180) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            try:
                resp_data = post_vlm(full_payload)
            except urllib.error.HTTPError as http_exc:
                if http_exc.code == 400 and not is_gufo_managed:
                    resp_data = post_vlm(base_payload)
                else:
                    detail = f"HTTP {http_exc.code}"
                    try:
                        err_body = json.loads(http_exc.read().decode("utf-8"))
                        detail = (err_body.get("error") or {}).get("message") or detail
                    except Exception:
                        pass
                    raise RuntimeError(f"VLM HTTP error: {detail}") from http_exc

            choice = (resp_data.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            msg = (message.get("content") or "").strip()
            if not msg:
                finish_reason = choice.get("finish_reason") or "unknown"
                has_reasoning = bool((message.get("reasoning_content") or "").strip())
                raise ValueError(
                    f"VLM returned empty content (finish_reason={finish_reason}, reasoning_present={has_reasoning})"
                )
            raw_chars = _extract_json_array(msg)
            return _dedup_vlm_characters(raw_chars, valid_frames)

        def _call_h3_vl(self, valid_frames: list[str], vlm_prompt: str) -> list[dict]:
            analyze_url = f"http://{backend_host}:{backend_port}/v1/videos/analyze"
            analyze_payload = json.dumps({
                "images": valid_frames,
                "prompt": vlm_prompt,
                "max_tokens": 1024,
            }).encode("utf-8")
            analyze_req = urllib.request.Request(
                analyze_url,
                data=analyze_payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(analyze_req, timeout=300) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as h3_http_exc:
                err_detail = f"HTTP {h3_http_exc.code}"
                try:
                    err_json = json.loads(h3_http_exc.read().decode("utf-8"))
                    err_detail = (err_json.get("error") or {}).get("message") or err_detail
                except Exception:
                    pass
                raise RuntimeError(err_detail) from h3_http_exc
            raw_chars = _extract_json_array(resp_data.get("text", ""))
            return _dedup_vlm_characters(raw_chars, valid_frames)

        def _respond_local_fallback(self, valid_frames: list[str], reason: str = "") -> None:
            try:
                chars, local_label = _detect_characters_local(valid_frames)
                detector = f"{local_label} ({reason})" if reason else local_label
                self._send_json(200, {"characters": chars, "detector": detector})
            except ImportError:
                self._send_json(502, {"error": reason or "Local OpenCV detector unavailable"})

        def _handle_detect_characters(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            frames = req.get("frames") or []
            if not isinstance(frames, list) or not frames:
                self._send_json(400, {"error": "No video frames provided."})
                return

            valid_frames = [
                f for f in frames[:6] if isinstance(f, str) and f.startswith("data:image/")
            ]
            if not valid_frames:
                self._send_json(400, {"error": "No valid image data URLs provided."})
                return

            detector_mode = str(req.get("detector_mode") or "auto").strip().lower()
            if detector_mode == "local":
                self._respond_local_fallback(valid_frames)
                return

            n_frames = len(valid_frames)
            vlm_prompt = (
                f"Inspect these {n_frames} video frames labeled Frame 0 through Frame {n_frames - 1} and list EVERY distinct person or character visible in the video. "
                "CRITICAL ANTI-DUPLICATION RULE: Output EXACTLY ONE entry per unique individual across the ENTIRE video. "
                "NEVER output the same person twice from different frames, poses, or camera angles—if a person appears in multiple frames, choose the SINGLE frame_index where their face and body are clearest, front-most, and least occluded. "
                "Conversely, if two or more DIFFERENT people appear in the same frame, output a SEPARATE entry for EACH individual with their own tight bounding box. "
                "Return JSON with a top-level \"characters\" array of objects with keys: "
                "\"label\" (short distinctive name/role like 'Woman in red coat'), "
                "\"description\" (clear visual description including clothing colors, hair, and position in frame), "
                f"\"frame_index\" (integer 0 to {n_frames - 1}), and "
                "\"bbox\" ([x_min, y_min, x_max, y_max] integer coordinates in 0..1000 tightly enclosing ONLY that individual character)."
            )

            if detector_mode == "h3":
                try:
                    characters = self._call_h3_vl(valid_frames, vlm_prompt)
                    if characters:
                        self._send_json(200, {
                            "characters": characters,
                            "detector": "MiniMax H3 VL (Qwen3-VL-32B) + dedup",
                        })
                        return
                    self._respond_local_fallback(valid_frames, "H3 VL returned 0")
                    return
                except Exception as h3_exc:
                    self._respond_local_fallback(valid_frames, f"H3 VL fallback: {h3_exc}")
                    return

            explicit_vision_url = (req.get("vision_url") or default_vision_url or "").strip()
            vision_url = explicit_vision_url
            used_managed_vlm = False
            vlm_label = "External VLM"
            vlm_err = ""

            if not vision_url and vlm_manager is not None and vlm_manager.is_configured():
                try:
                    vision_url = vlm_manager.ensure_running()
                    used_managed_vlm = True
                    vlm_label = vlm_manager.model_display_name()
                except Exception as launch_exc:
                    vlm_err = f"VLM launch failed: {launch_exc}"

            if vision_url:
                vision_model = (
                    req.get("vision_model")
                    or default_vision_model
                    or ("vlm" if used_managed_vlm else "default")
                ).strip()
                if not used_managed_vlm and vision_model and vision_model != "default":
                    vlm_label = vision_model
                try:
                    characters = self._call_openai_vlm(
                        vision_url,
                        vision_model,
                        valid_frames,
                        vlm_prompt,
                        is_gufo_managed=used_managed_vlm,
                    )
                    if characters:
                        self._send_json(200, {
                            "characters": characters,
                            "detector": f"{vlm_label} + dedup",
                        })
                        return
                    self._respond_local_fallback(valid_frames, "VLM returned 0")
                    return
                except Exception as vlm_exc:
                    vlm_err = str(vlm_exc)

            if not explicit_vision_url and detector_mode == "auto":
                try:
                    characters = self._call_h3_vl(valid_frames, vlm_prompt)
                    if characters:
                        self._send_json(200, {
                            "characters": characters,
                            "detector": "MiniMax H3 VL (Qwen3-VL-32B) + dedup",
                        })
                        return
                except Exception as h3_exc:
                    if not vlm_err:
                        vlm_err = f"H3 VL unavailable: {h3_exc}"

            if detector_mode == "vlm" and vlm_err:
                self._send_json(502, {"error": vlm_err})
                return

            short_reason = vlm_err[:120] if vlm_err else "VLM unavailable"
            self._respond_local_fallback(valid_frames, f"VLM fallback: {short_reason}")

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

            conn = http.client.HTTPConnection(backend_host, backend_port, timeout=600)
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
                    if save_dir and self.command == "GET" and resp.status == 200:
                        m = video_content_re.match(self.path)
                        if m:
                            os.makedirs(save_dir, exist_ok=True)
                            safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", m.group(1))
                            out_path = os.path.join(save_dir, f"{safe_id}.mp4")
                            if not os.path.exists(out_path):
                                with open(out_path, "wb") as f:
                                    f.write(resp_body)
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

        def _send_file_with_range(
            self,
            file_path: str,
            download_name: str = "",
            content_type: str = "video/mp4",
        ) -> None:
            size = os.path.getsize(file_path)
            range_hdr = self.headers.get("Range", "")
            start = 0
            end = size - 1
            partial = False
            if range_hdr.startswith("bytes=") and size > 0:
                spec = range_hdr[len("bytes="):].split(",", 1)[0].strip()
                if "-" in spec:
                    s_part, e_part = spec.split("-", 1)
                    try:
                        if s_part == "" and e_part:
                            suffix = int(e_part)
                            start = max(0, size - suffix)
                        elif s_part:
                            start = int(s_part)
                            if e_part:
                                end = min(size - 1, int(e_part))
                        if start < 0 or start > end or start >= size:
                            self.send_response(416)
                            self.send_header("Content-Range", f"bytes */{size}")
                            self.end_headers()
                            return
                        partial = True
                    except ValueError:
                        partial = False
            length = max(0, end - start + 1) if size > 0 else 0
            self.send_response(206 if partial else 200)
            self.send_header("Content-Type", content_type or "video/mp4")
            if download_name:
                safe_dl = _sanitize_video_name(download_name, "video")
                self.send_header("Content-Disposition", f'inline; filename="{safe_dl}.mp4"')
            self.send_header("Accept-Ranges", "bytes")
            if partial:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command == "HEAD" or length == 0:
                return
            with open(file_path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/" or path == "/index.html":
                self._send_html()
            elif path == "/api/queue":
                self._send_json(200, _public_queue_snapshot())
            elif path.startswith("/api/queue/") and "/files/" in path:
                rest = path[len("/api/queue/"):]
                qid_part, idx_part = rest.split("/files/", 1)
                qid = urllib.parse.unquote(qid_part)
                try:
                    file_idx = int(idx_part)
                except ValueError:
                    self._send_json(400, {"error": "Invalid file index"})
                    return
                file_path = ""
                orig_name = ""
                with _SHARED_QUEUE_LOCK:
                    item = next((q for q in _SHARED_QUEUE if q.get("id") == qid), None)
                    files_list = (item or {}).get("files") or []
                    if 0 <= file_idx < len(files_list):
                        entry = files_list[file_idx]
                        if isinstance(entry, (list, tuple)) and len(entry) >= 3:
                            orig_name = str(entry[1])
                            cand = str(entry[2])
                            if cand and os.path.isfile(cand):
                                file_path = cand
                if not file_path:
                    self._send_json(404, {"error": "Queue file not found"})
                    return
                ctype, _ = mimetypes.guess_type(orig_name or file_path)
                if not ctype:
                    ctype = "application/octet-stream"
                with open(file_path, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif path.startswith("/api/results/") and "/files/" in path:
                rest = path[len("/api/results/"):]
                rid_part, key_part = rest.split("/files/", 1)
                res_id = urllib.parse.unquote(rid_part)
                file_key = urllib.parse.unquote(key_part)
                file_path = ""
                orig_name = ""
                with _SHARED_QUEUE_LOCK:
                    res = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                    files_list = (res or {}).get("files") or []
                    matched = None
                    for entry in files_list:
                        if isinstance(entry, (list, tuple)) and len(entry) >= 3 and str(entry[0]) == file_key:
                            matched = entry
                            break
                    if matched is None and file_key.isdigit():
                        idx = int(file_key)
                        if 0 <= idx < len(files_list):
                            matched = files_list[idx]
                    if matched is not None and isinstance(matched, (list, tuple)) and len(matched) >= 3:
                        orig_name = str(matched[1])
                        cand = str(matched[2])
                        if cand and os.path.isfile(cand):
                            file_path = cand
                if not file_path:
                    self._send_json(404, {"error": "Result file not found"})
                    return
                ctype, _ = mimetypes.guess_type(orig_name or file_path)
                if not ctype:
                    ctype = "application/octet-stream"
                if ctype.startswith("video/"):
                    self._send_file_with_range(file_path, content_type=ctype)
                    return
                with open(file_path, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
            elif path.startswith("/api/results/") and path.endswith("/content"):
                res_id = urllib.parse.unquote(path[len("/api/results/"):-len("/content")])
                with _SHARED_QUEUE_LOCK:
                    res = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                    resolved = _resolve_result_mp4_path(res, save_dir)
                    dl_name = str((res or {}).get("name") or ((res or {}).get("job") or {}).get("name") or "")
                if resolved:
                    self._send_file_with_range(resolved, dl_name)
                else:
                    self._send_json(404, {"error": "Cached result video not found"})
            elif path.startswith("/api/results/") and path.endswith("/last-frame"):
                res_id = urllib.parse.unquote(path[len("/api/results/"):-len("/last-frame")])
                with _SHARED_QUEUE_LOCK:
                    if res_id == "last":
                        res = next(
                            (r for r in reversed(_SHARED_RESULTS) if _resolve_result_mp4_path(r, save_dir)),
                            None,
                        )
                    else:
                        res = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                    resolved = _resolve_result_mp4_path(res, save_dir)
                    resolved_id = str((res or {}).get("id") or res_id)
                if not resolved:
                    self._send_json(404, {"error": "No completed MP4 video found to extract last frame."})
                    return
                try:
                    png_bytes = _extract_last_frame_png(resolved)
                except Exception as exc:
                    self._send_json(500, {"error": f"Failed to extract last frame: {exc}"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))
                self.send_header("X-Source-Result-Id", resolved_id)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(png_bytes)
            elif path == "/api/logs":
                with _TERMINAL_LOG_LOCK:
                    lines = list(_TERMINAL_LOGS)
                self._send_json(200, {"lines": lines})
            elif self.path.startswith("/api/upscale-video/"):
                self._handle_upscale_get()
            elif self.path == "/sw.js":
                js = b"self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('activate',e=>e.waitUntil(self.registration.unregister()));"
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(js)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(js)
            else:
                self._proxy()

        def _handle_crop_face(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            content_type = self.headers.get("Content-Type", "")
            image_bytes = b""
            filename = ""
            if "multipart/form-data" in content_type.lower():
                raw_msg = (
                    f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
                    + body
                )
                msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
                if msg.is_multipart():
                    for part in msg.iter_parts():
                        if part.get_param("name", header="content-disposition") == "image":
                            filename = part.get_filename("") or ""
                            payload = part.get_payload(decode=True)
                            if isinstance(payload, (bytes, bytearray)):
                                image_bytes = bytes(payload)
                            break
            else:
                try:
                    req = json.loads(body.decode("utf-8") or "{}")
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                b64 = req.get("image_b64", "")
                if isinstance(b64, str) and "," in b64:
                    b64 = b64.split(",", 1)[1]
                if isinstance(b64, str) and b64:
                    try:
                        image_bytes = base64.b64decode(b64)
                    except Exception as exc:
                        self._send_json(400, {"error": f"Invalid base64 image: {exc}"})
                        return
                filename = str(req.get("filename", "") or "")

            if not image_bytes:
                self._send_json(400, {"error": "Missing image payload"})
                return
            result = _crop_reference_face_if_wide(image_bytes, filename)
            self._send_json(200, result)

        def _handle_extract_last_frame(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            content_type = self.headers.get("Content-Type", "")
            video_bytes = b""
            filename = "upload.mp4"
            if "multipart/form-data" in content_type.lower():
                raw_msg = (
                    f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
                    + body
                )
                msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
                if msg.is_multipart():
                    for part in msg.iter_parts():
                        name = part.get_param("name", header="content-disposition") or ""
                        payload = part.get_payload(decode=True)
                        if name in ("video", "file") and isinstance(payload, (bytes, bytearray)):
                            video_bytes = bytes(payload)
                            filename = part.get_filename("") or filename
                            break
            else:
                video_bytes = body

            if not video_bytes:
                self._send_json(400, {"error": "Missing video upload."})
                return

            _, raw_ext = os.path.splitext(os.path.basename(filename))
            safe_ext = raw_ext if re.match(r"^\.[A-Za-z0-9]{1,8}$", raw_ext or "") else ".mp4"
            tmp_dir = tempfile.mkdtemp(prefix="gufo_lastframe_")
            try:
                tmp_vid = os.path.join(tmp_dir, f"upload{safe_ext}")
                with open(tmp_vid, "wb") as f:
                    f.write(video_bytes)
                png_bytes = _extract_last_frame_png(tmp_vid)
            except Exception as exc:
                self._send_json(400, {"error": f"Could not extract last frame: {exc}"})
                return
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(png_bytes)

        def _handle_result_regenerate(self, res_id: str) -> None:
            global _QUEUE_SEQ
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8") or "{}")
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return
            if not isinstance(req, dict):
                self._send_json(400, {"error": "Expected JSON object."})
                return

            with _SHARED_QUEUE_LOCK:
                res = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                if not res:
                    self._send_json(404, {"error": "Completed result not found."})
                    return
                res_copy = copy.deepcopy(res)
                mp4_path = _resolve_result_mp4_path(res, save_dir)

            job = res_copy.get("job") or {}
            saved_params = res_copy.get("params") or {}
            base_defaults = {
                "prompt": res_copy.get("prompt", ""),
                "negative_prompt": job.get("negative_prompt", ""),
                "size": job.get("size", "1024x576"),
                "steps": job.get("steps", "50"),
                "seconds": job.get("seconds", "5"),
                "seed": job.get("seed", ""),
                "cfg_scale": job.get("cfg_scale", 1.0),
                "active_blocks": 50,
                "model": job.get("model", "minimax-h3"),
                "step_reuse": "reuse" in str(res_copy.get("preset", "")),
                "match_aspect": False,
                **saved_params,
            }
            base_gufo = {
                k: base_defaults[k]
                for k in (
                    "vae_fp32",
                    "ref_token_upscale",
                    "disable_teacache",
                    "dense_attention",
                    "hf_detail_boost",
                    "face_refine",
                    "face_refine_denoise",
                    "face_refine_steps",
                    "face_refine_size",
                    "decode_audio",
                )
                if k in base_defaults
            }
            if isinstance(base_defaults.get("extra_gufo"), dict):
                for ek, ev in base_defaults["extra_gufo"].items():
                    base_gufo.setdefault(ek, ev)
            ok, err_msg, normalized = _normalize_gen_params(req, base_gufo, base_defaults)
            if not ok:
                self._send_json(400, {"error": err_msg})
                return

            keep_files = bool(req.get("keep_files", True))
            use_last_frame = bool(req.get("use_last_frame", False))
            last_frame_png = b""
            if use_last_frame:
                if not mp4_path:
                    self._send_json(404, {"error": "Source video MP4 not found for last-frame extraction."})
                    return
                try:
                    last_frame_png = _extract_last_frame_png(mp4_path)
                except Exception as exc:
                    self._send_json(500, {"error": f"Failed to extract last frame: {exc}"})
                    return

            temp_dir = ""
            cloned_files: list[tuple[str, str, str]] = []
            try:
                if keep_files:
                    for file_entry in res_copy.get("files") or []:
                        if not isinstance(file_entry, (list, tuple)) or len(file_entry) < 3:
                            continue
                        field, orig_name, src_path = str(file_entry[0]), str(file_entry[1]), str(file_entry[2])
                        if use_last_frame and field == "first_frame":
                            continue
                        if not src_path or not os.path.isfile(src_path):
                            continue
                        if not temp_dir:
                            os.makedirs(_queue_files_dir(), exist_ok=True)
                            temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
                            os.makedirs(temp_dir, exist_ok=True)
                        safe_fn = os.path.basename(orig_name) or f"{field}.bin"
                        dest = os.path.join(temp_dir, f"{len(cloned_files)}_{safe_fn}")
                        shutil.copy2(src_path, dest)
                        cloned_files.append((field, safe_fn, dest))

                if use_last_frame and last_frame_png:
                    if not temp_dir:
                        os.makedirs(_queue_files_dir(), exist_ok=True)
                        temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
                        os.makedirs(temp_dir, exist_ok=True)
                    lf_name = f"{res_id}-last-frame.png"
                    lf_dest = os.path.join(temp_dir, f"{len(cloned_files)}_{lf_name}")
                    with open(lf_dest, "wb") as f:
                        f.write(last_frame_png)
                    cloned_files.append(("first_frame", lf_name, lf_dest))
            except Exception as exc:
                if temp_dir and os.path.isdir(temp_dir):
                    shutil.rmtree(temp_dir, ignore_errors=True)
                self._send_json(500, {"error": f"Failed to prepare regeneration inputs: {exc}"})
                return

            payload_type = "multipart" if cloned_files else "json"
            item = {
                "id": "",
                "tab": "gen",
                "prompt": normalized["prompt"],
                "size": normalized["size"],
                "seconds": normalized["seconds"],
                "steps": str(normalized["steps"]),
                "step_reuse": normalized["step_reuse"],
                "chain_last_frame": False,
                "chain_after_queue_id": "",
                "upscale_scale": 2,
                "upscale_mode": "fast",
                "upscale_source_job_id": "",
                "upscale_source_task_id": "",
                "upscale_file": "",
                "payload_type": payload_type,
                "form_fields": {},
                "files": cloned_files,
                "json_payload": {},
                "temp_dir": temp_dir,
                "status": "queued",
                "progress": 0,
                "status_text": f"Queued (regenerated from {res_id})",
                "started_at": 0,
                "backend_job_id": "",
                "error": "",
                "cancelled": False,
            }
            if "loras" in saved_params:
                if payload_type == "multipart":
                    item["form_fields"]["loras"] = json.dumps(saved_params["loras"])
                else:
                    item["json_payload"]["loras"] = saved_params["loras"]
            _apply_gen_params_to_item(item, normalized)

            with _SHARED_QUEUE_LOCK:
                qid = f"q_{_QUEUE_SEQ}"
                item["name"] = _sanitize_video_name(str(req.get("name", "") or ""), f"{_QUEUE_SEQ:03d}")
                _QUEUE_SEQ += 1
                item["id"] = qid
                _SHARED_QUEUE.append(item)
                _save_persistent_state_locked()
                _QUEUE_COND.notify_all()
            _log_line(f"Queue {qid}: regenerated from {res_id} ({normalized['size']})")
            self._send_json(200, {"id": qid, **_public_queue_snapshot()})

        def _handle_upscale_post(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            content_type = self.headers.get("Content-Type", "")
            scale = 2
            mode = "fast"
            job_id = ""
            upscale_task_id = ""
            video_bytes = b""

            if "multipart/form-data" in content_type.lower():
                raw_msg = (
                    f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
                    + body
                )
                msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
                if msg.is_multipart():
                    for part in msg.iter_parts():
                        name = part.get_param("name", header="content-disposition")
                        payload = part.get_payload(decode=True)
                        if name == "video" and isinstance(payload, (bytes, bytearray)):
                            video_bytes = bytes(payload)
                        elif name == "scale" and isinstance(payload, (bytes, bytearray)):
                            try:
                                scale = int(payload.decode("utf-8").strip())
                            except Exception:
                                pass
                        elif name == "mode" and isinstance(payload, (bytes, bytearray)):
                            mode = payload.decode("utf-8").strip() or "fast"
            else:
                try:
                    req = json.loads(body.decode("utf-8") or "{}")
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                scale = int(req.get("scale", 2) or 2)
                mode = str(req.get("mode", "fast") or "fast").strip()
                job_id = str(req.get("job_id", "") or "").strip()
                upscale_task_id = str(req.get("upscale_task_id", "") or "").strip()

            if scale not in (2, 3):
                self._send_json(400, {"error": "Scale must be 2 or 3."})
                return
            if mode not in ("fast", "quality", "seedvr2-3b", "seedvr2-7b"):
                mode = "fast"

            task_dir = tempfile.mkdtemp(prefix="gufo_upscale_")
            src_path = os.path.join(task_dir, "source.mp4")
            try:
                if video_bytes:
                    with open(src_path, "wb") as f:
                        f.write(video_bytes)
                elif upscale_task_id:
                    with _UPSCALE_TASKS_LOCK:
                        prev = _UPSCALE_TASKS.get(upscale_task_id)
                        prev_path = prev.get("output_path", "") if prev else ""
                    if not prev_path or not os.path.isfile(prev_path):
                        self._send_json(404, {"error": "Source upscaled video not found."})
                        return
                    shutil.copy2(prev_path, src_path)
                elif job_id:
                    src_url = f"{backend_url.rstrip('/')}/v1/videos/{urllib.parse.quote(job_id, safe='')}/content"
                    with urllib.request.urlopen(src_url, timeout=60) as resp, open(src_path, "wb") as out_f:
                        shutil.copyfileobj(resp, out_f)
                else:
                    self._send_json(400, {"error": "Missing source video or job_id."})
                    return
            except Exception as exc:
                self._send_json(500, {"error": f"Failed to load source video: {exc}"})
                return

            task_id = f"up_{uuid.uuid4().hex[:12]}"
            with _UPSCALE_TASKS_LOCK:
                _UPSCALE_TASKS[task_id] = {
                    "id": task_id,
                    "status": "queued",
                    "progress": 0,
                    "frame": 0,
                    "total_frames": 0,
                    "scale": scale,
                    "mode": mode,
                    "backend": mode,
                    "in_width": 0,
                    "in_height": 0,
                    "out_width": 0,
                    "out_height": 0,
                    "duration_sec": 0.0,
                    "output_path": "",
                    "output_url": "",
                    "error": "",
                    "cancelled": False,
                }
            t = threading.Thread(
                target=_run_video_upscale_task,
                args=(task_id, src_path, scale, mode),
                daemon=True,
            )
            t.start()
            self._send_json(200, {"id": task_id, "status": "queued", "scale": scale, "mode": mode})

        def _handle_upscale_get(self) -> None:
            path = self.path.split("?", 1)[0]
            rest = path[len("/api/upscale-video/"):]
            is_content = rest.endswith("/content")
            task_id = rest[:-len("/content")] if is_content else rest
            with _UPSCALE_TASKS_LOCK:
                task = dict(_UPSCALE_TASKS.get(task_id) or {})
            if not task:
                self._send_json(404, {"error": "Upscale task not found"})
                return
            if is_content:
                out_path = task.get("output_path", "")
                if not out_path or not os.path.isfile(out_path):
                    self._send_json(404, {"error": "Upscaled video not ready"})
                    return
                size = os.path.getsize(out_path)
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with open(out_path, "rb") as f:
                    shutil.copyfileobj(f, self.wfile)
                return
            task.pop("output_path", None)
            self._send_json(200, task)

        def _handle_queue_post(self) -> None:
            global _QUEUE_SEQ
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""
            content_type = self.headers.get("Content-Type", "")
            fields: dict[str, str] = {}
            files: list[tuple[str, str, str]] = []
            upscale_file = ""
            upscale_source_name = ""
            face_refine_video_file = ""
            face_refine_source_name = ""
            temp_dir = ""

            if "multipart/form-data" in content_type.lower():
                raw_msg = (
                    f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
                    + body
                )
                msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
                if msg.is_multipart():
                    for part in msg.iter_parts():
                        name = part.get_param("name", header="content-disposition") or ""
                        filename = part.get_filename("")
                        payload = part.get_payload(decode=True)
                        if not isinstance(payload, (bytes, bytearray)):
                            continue
                        if filename is not None and filename != "":
                            if not temp_dir:
                                os.makedirs(_queue_files_dir(), exist_ok=True)
                                temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
                                os.makedirs(temp_dir, exist_ok=True)
                            safe_fn = os.path.basename(filename) or f"{name}.bin"
                            dest = os.path.join(temp_dir, f"{len(files)}_{safe_fn}")
                            with open(dest, "wb") as f:
                                f.write(bytes(payload))
                            if name == "upscale_video":
                                upscale_file = dest
                                upscale_source_name = safe_fn
                            elif name == "face_refine_video":
                                face_refine_video_file = dest
                                face_refine_source_name = safe_fn
                            else:
                                files.append((name, safe_fn, dest))
                        else:
                            fields[name] = bytes(payload).decode("utf-8", errors="replace")
                tab = fields.pop("tab", "gen")
                custom_name = fields.pop("name", "").strip()
                steps = fields.pop("steps", "50")
                step_reuse = fields.pop("step_reuse", "0") == "1"
                upscale_scale = int(fields.pop("upscale_scale", "2") or 2)
                upscale_mode = fields.pop("upscale_mode", "fast")
                upscale_target = fields.pop("upscale_target", "").strip().lower()
                if upscale_target == "4k":
                    upscale_target = "2160p"
                if upscale_target not in ("720p", "1080p", "1440p", "2160p"):
                    upscale_target = ""
                upscale_steps = int(fields.pop("upscale_steps", "0") or 0)
                face_refine_source_res_id = fields.pop("face_refine_source_res_id", "").strip()
                face_refine_source_job_id = fields.pop("face_refine_source_job_id", "").strip()
                face_refine_mode = fields.pop("face_refine_mode", "auto").strip().lower() or "auto"
                kept_ref_raw = fields.pop("kept_ref_fields", "[]")
                try:
                    kept_ref_fields = [str(x) for x in json.loads(kept_ref_raw or "[]")]
                except Exception:
                    kept_ref_fields = []
                chain_last_frame = fields.pop("chain_last_frame", "0") == "1"
                chain_after_queue_id = fields.pop("chain_after_queue_id", "").strip()
                post_upscale_target = fields.pop("post_upscale_target", "none").strip().lower() or "none"
                post_upscale_mode = fields.pop("post_upscale_mode", "quality").strip().lower() or "quality"
                prompt = fields.get("prompt", "").strip()
                size = fields.get("size", "")
                seconds = fields.get("seconds", "5")
                payload_type = "upscale" if tab == "upscale" else "multipart"
                json_payload = {}
            else:
                try:
                    req = json.loads(body.decode("utf-8") or "{}")
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                tab = str(req.pop("tab", "gen") or "gen")
                custom_name = str(req.pop("name", "") or "").strip()
                steps = str(req.pop("steps", "50"))
                step_reuse = bool(req.pop("step_reuse", False))
                upscale_scale = int(req.get("upscale_scale", 2) or 2)
                upscale_mode = str(req.get("upscale_mode", "fast") or "fast")
                upscale_target = str(req.get("upscale_target", "") or "").strip().lower()
                if upscale_target == "4k":
                    upscale_target = "2160p"
                if upscale_target not in ("720p", "1080p", "1440p", "2160p"):
                    upscale_target = ""
                upscale_steps = int(req.get("upscale_steps", 0) or 0)
                face_refine_source_res_id = str(req.pop("face_refine_source_res_id", "") or "").strip()
                face_refine_source_job_id = str(req.pop("face_refine_source_job_id", "") or "").strip()
                face_refine_mode = str(req.pop("face_refine_mode", "auto") or "auto").strip().lower() or "auto"
                kept_ref_fields = [str(x) for x in (req.pop("kept_ref_fields", []) or [])]
                chain_last_frame = bool(req.pop("chain_last_frame", False))
                chain_after_queue_id = str(req.pop("chain_after_queue_id", "") or "").strip()
                post_upscale_target = str(req.pop("post_upscale_target", "none") or "none").strip().lower()
                post_upscale_mode = str(req.pop("post_upscale_mode", "quality") or "quality").strip().lower()
                prompt = str(req.get("prompt", "") or "").strip()
                size = str(req.get("size", "") or "")
                seconds = str(req.get("seconds", "5") or "5")
                payload_type = "upscale" if tab == "upscale" else "json"
                json_payload = req

            if tab == "face_refine":
                if kept_ref_fields and face_refine_source_res_id:
                    with _SHARED_QUEUE_LOCK:
                        src_res = next((r for r in _SHARED_RESULTS if r.get("id") == face_refine_source_res_id), None)
                        src_files = list((src_res or {}).get("files") or [])
                        if not face_refine_source_name and src_res:
                            face_refine_source_name = str(src_res.get("name") or face_refine_source_res_id)
                    existing_map = {str(e[0]): e for e in src_files if isinstance(e, (list, tuple)) and len(e) >= 3}
                    copied_refs: list[tuple[str, str, str]] = []
                    for kf in kept_ref_fields:
                        entry = existing_map.get(kf)
                        if not entry:
                            continue
                        orig_name, src_path = str(entry[1]), str(entry[2])
                        if not src_path or not os.path.isfile(src_path):
                            continue
                        if not temp_dir:
                            os.makedirs(_queue_files_dir(), exist_ok=True)
                            temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
                            os.makedirs(temp_dir, exist_ok=True)
                        safe_fn = os.path.basename(orig_name) or f"ref_{len(copied_refs)}.img"
                        dest = os.path.join(temp_dir, f"kept_{len(copied_refs)}_{safe_fn}")
                        shutil.copy2(src_path, dest)
                        copied_refs.append((f"reference_{len(copied_refs)}", safe_fn, dest))
                    # Re-index newly uploaded references after kept ones.
                    new_refs = [f for f in files if str(f[0]).startswith("reference_") and str(f[0]) != "reference_video_0"]
                    other_files = [f for f in files if not (str(f[0]).startswith("reference_") and str(f[0]) != "reference_video_0")]
                    merged_refs = list(copied_refs)
                    for nf in new_refs:
                        if len(merged_refs) >= 9:
                            break
                        merged_refs.append((f"reference_{len(merged_refs)}", nf[1], nf[2]))
                    files = other_files + merged_refs
                elif face_refine_source_res_id and not face_refine_source_name:
                    with _SHARED_QUEUE_LOCK:
                        src_res = next((r for r in _SHARED_RESULTS if r.get("id") == face_refine_source_res_id), None)
                        if src_res:
                            face_refine_source_name = str(src_res.get("name") or face_refine_source_res_id)
                has_ref = any(str(f[0]).startswith("reference_") and str(f[0]) != "reference_video_0" for f in files)
                if not face_refine_video_file and not face_refine_source_res_id and not face_refine_source_job_id:
                    if temp_dir:
                        shutil.rmtree(temp_dir, ignore_errors=True)
                    self._send_json(400, {"error": "Face Refine requires a source video or completed result."})
                    return
                if not has_ref:
                    if temp_dir:
                        shutil.rmtree(temp_dir, ignore_errors=True)
                    self._send_json(400, {"error": "Face Refine requires at least one reference image."})
                    return

            if not prompt:
                if temp_dir:
                    shutil.rmtree(temp_dir, ignore_errors=True)
                self._send_json(400, {"error": "Prompt is required."})
                return

            with _SHARED_QUEUE_LOCK:
                if chain_last_frame and not chain_after_queue_id:
                    for prev_q in reversed(_SHARED_QUEUE):
                        if prev_q.get("size") != "256x256":
                            chain_after_queue_id = str(prev_q.get("id", "") or "")
                            break
                qid = f"q_{_QUEUE_SEQ}"
                serial_name = f"{_QUEUE_SEQ:03d}"
                _QUEUE_SEQ += 1
                item = {
                    "id": qid,
                    "name": _sanitize_video_name(custom_name, serial_name),
                    "tab": tab,
                    "prompt": prompt,
                    "size": size,
                    "seconds": seconds,
                    "steps": (
                        "SeedVR2 3B" if (tab == "upscale" and upscale_mode == "seedvr2-3b") else (
                            "SeedVR2 7B" if (tab == "upscale" and upscale_mode == "seedvr2-7b") else (
                                "RealESRGAN" if (tab == "upscale" and upscale_mode == "quality") else (
                                    "ESPCN" if tab == "upscale" else (
                                        str((json.loads(fields.get("gufo") or "{}") if payload_type == "multipart" else (json_payload.get("gufo") or {})).get("face_refine_steps", 6))
                                        if tab == "face_refine"
                                        else steps
                                    )
                                )
                            )
                        )
                    ),
                    "step_reuse": step_reuse,
                    "chain_last_frame": chain_last_frame,
                    "chain_after_queue_id": chain_after_queue_id,
                    "post_upscale_target": post_upscale_target if post_upscale_target in ("none", "720p", "1080p", "1440p") else "none",
                    "post_upscale_mode": post_upscale_mode if post_upscale_mode in ("fast", "quality", "seedvr2-3b", "seedvr2-7b") else "quality",
                    "upscale_target": upscale_target,
                    "upscale_scale": upscale_scale,
                    "upscale_mode": upscale_mode,
                    "upscale_steps": max(0, min(50, upscale_steps)) if upscale_mode in ("seedvr2-3b", "seedvr2-7b") else 0,
                    "upscale_source_job_id": str(json_payload.get("upscale_source_job_id", "") or ""),
                    "upscale_source_task_id": str(json_payload.get("upscale_source_task_id", "") or ""),
                    "upscale_file": upscale_file,
                    "upscale_source_name": upscale_source_name,
                    "face_refine_source_res_id": face_refine_source_res_id,
                    "face_refine_source_job_id": face_refine_source_job_id,
                    "face_refine_mode": face_refine_mode if face_refine_mode in ("auto", "latents", "mp4") else "auto",
                    "face_refine_video_file": face_refine_video_file,
                    "face_refine_source_name": face_refine_source_name,
                    "payload_type": payload_type,
                    "form_fields": fields,
                    "files": files,
                    "json_payload": json_payload,
                    "temp_dir": temp_dir,
                    "status": "queued",
                    "progress": 0,
                    "status_text": "Queued",
                    "started_at": 0,
                    "backend_job_id": "",
                    "error": "",
                    "cancelled": False,
                }
                _SHARED_QUEUE.append(item)
                _save_persistent_state_locked()
                _QUEUE_COND.notify_all()
            _log_line(f"Queue {qid}: added {tab} ({size})")
            self._send_json(200, {"id": qid, **_public_queue_snapshot()})

        def _handle_queue_action(self, path: str) -> None:
            rest = path[len("/api/queue/"):]
            parts = rest.split("/", 1)
            item_id = urllib.parse.unquote(parts[0])
            action = parts[1] if len(parts) > 1 else ""

            if action == "move":
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8") or "{}")
                _move_queue_item(item_id, str(req.get("direction", "")))
                self._send_json(200, _public_queue_snapshot())
                return

            if action == "update":
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                content_type = self.headers.get("Content-Type", "")
                uploaded_files: list[tuple[str, str, str]] = []
                upload_temp_dir = ""
                if "multipart/form-data" in content_type.lower():
                    raw_msg = (
                        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
                        + raw
                    )
                    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(raw_msg)
                    req: dict = {}
                    if msg.is_multipart():
                        for part in msg.iter_parts():
                            name = part.get_param("name", header="content-disposition") or ""
                            filename = part.get_filename("")
                            payload = part.get_payload(decode=True)
                            if not isinstance(payload, (bytes, bytearray)):
                                continue
                            if filename is not None and filename != "":
                                if not upload_temp_dir:
                                    os.makedirs(_queue_files_dir(), exist_ok=True)
                                    upload_temp_dir = os.path.join(_queue_files_dir(), uuid.uuid4().hex[:12])
                                    os.makedirs(upload_temp_dir, exist_ok=True)
                                safe_fn = os.path.basename(filename) or f"{name}.bin"
                                dest = os.path.join(upload_temp_dir, f"{len(uploaded_files)}_{safe_fn}")
                                with open(dest, "wb") as f:
                                    f.write(bytes(payload))
                                uploaded_files.append((name, safe_fn, dest))
                            elif name == "payload":
                                try:
                                    parsed = json.loads(bytes(payload).decode("utf-8", errors="replace") or "{}")
                                    if isinstance(parsed, dict):
                                        req.update(parsed)
                                except Exception as exc:
                                    if upload_temp_dir and os.path.isdir(upload_temp_dir):
                                        shutil.rmtree(upload_temp_dir, ignore_errors=True)
                                    self._send_json(400, {"error": f"Invalid payload JSON: {exc}"})
                                    return
                            else:
                                req[name] = bytes(payload).decode("utf-8", errors="replace")
                else:
                    try:
                        req = json.loads(raw.decode("utf-8") or "{}")
                    except Exception as exc:
                        self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                        return
                ok, err_msg = _update_queue_item(
                    item_id,
                    req,
                    uploaded_files=uploaded_files,
                    upload_temp_dir=upload_temp_dir,
                )
                if not ok:
                    self._send_json(400, {"error": err_msg})
                    return
                _log_line(f"Queue {item_id}: updated parameters")
                self._send_json(200, _public_queue_snapshot())
                return

            if action == "retry":
                with _SHARED_QUEUE_LOCK:
                    item = next((q for q in _SHARED_QUEUE if q["id"] == item_id), None)
                    if item and item["status"] == "failed":
                        item["status"] = "queued"
                        item["error"] = ""
                        item["progress"] = 0
                        item["status_text"] = "Queued"
                        _save_persistent_state_locked()
                        _QUEUE_COND.notify_all()
                self._send_json(200, _public_queue_snapshot())
                return

            if action in ("pause", "resume"):
                with _SHARED_QUEUE_LOCK:
                    item = next((q for q in _SHARED_QUEUE if q["id"] == item_id), None)
                    b_id = item.get("backend_job_id", "") if item else ""
                    is_upscale = bool(item and item["tab"] == "upscale")
                if not item or not b_id or is_upscale:
                    self._send_json(400, {"error": "Job cannot be paused/resumed."})
                    return
                target_url = f"{backend_url.rstrip('/')}/v1/videos/{urllib.parse.quote(b_id, safe='')}/{action}"
                try:
                    req = urllib.request.Request(target_url, data=b"", method="POST")
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        data = json.loads(resp.read().decode("utf-8") or "{}")
                    if action == "resume":
                        with _SHARED_QUEUE_LOCK:
                            item["status"] = "running"
                            _QUEUE_COND.notify_all()
                    self._send_json(200, data)
                except urllib.error.HTTPError as http_exc:
                    err_msg = f"HTTP {http_exc.code}"
                    try:
                        err_data = json.loads(http_exc.read().decode("utf-8"))
                        err_msg = (err_data.get("error") or {}).get("message") or err_msg
                    except Exception:
                        pass
                    self._send_json(http_exc.code, {"error": err_msg})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self._send_json(404, {"error": "Unknown queue action"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/api/detect-characters":
                self._handle_detect_characters()
            elif path == "/api/crop-face":
                self._handle_crop_face()
            elif path == "/api/extract-last-frame":
                self._handle_extract_last_frame()
            elif path == "/api/upscale-video":
                self._handle_upscale_post()
            elif path == "/api/queue":
                self._handle_queue_post()
            elif path == "/api/queue/start":
                self._send_json(200, _start_queue())
            elif path == "/api/queue/pause-after-current":
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                enabled = None
                if raw.strip():
                    try:
                        req = json.loads(raw.decode("utf-8"))
                        if isinstance(req, dict) and "enabled" in req:
                            enabled = bool(req["enabled"])
                    except Exception:
                        pass
                self._send_json(200, _toggle_pause_after_current(enabled))
            elif path == "/api/queue/stop":
                self._send_json(200, _stop_queue())
            elif path == "/api/queue/clear":
                with _SHARED_QUEUE_LOCK:
                    kept = []
                    for q in _SHARED_QUEUE:
                        if q["status"] in ("running", "paused"):
                            kept.append(q)
                        else:
                            _cleanup_queue_item_files(q)
                    _SHARED_QUEUE[:] = kept
                    _save_persistent_state_locked()
                self._send_json(200, _public_queue_snapshot())
            elif path == "/api/results/clear":
                with _SHARED_QUEUE_LOCK:
                    for r in _SHARED_RESULTS:
                        _cleanup_result_artifacts(r)
                    _SHARED_RESULTS.clear()
                    _save_persistent_state_locked()
                self._send_json(200, _public_queue_snapshot())
            elif path.startswith("/api/results/") and path.endswith("/regenerate"):
                res_id = urllib.parse.unquote(path[len("/api/results/"):-len("/regenerate")])
                self._handle_result_regenerate(res_id)
            elif path.startswith("/api/results/") and path.endswith("/rename"):
                res_id = urllib.parse.unquote(path[len("/api/results/"):-len("/rename")])
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8") or "{}")
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                raw_name = str((req or {}).get("name", "") or "").strip()
                if not raw_name:
                    self._send_json(400, {"error": "Name is required."})
                    return
                with _SHARED_QUEUE_LOCK:
                    res = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                    if not res:
                        self._send_json(404, {"error": "Completed result not found."})
                        return
                    new_name = _sanitize_video_name(raw_name, str(res.get("name") or res_id))
                    cp = str(res.get("cached_path", "") or "")
                    if cp and os.path.isfile(cp):
                        target_dir = os.path.dirname(cp)
                        new_cp = _unique_mp4_path(target_dir, new_name, current_path=cp)
                        if os.path.abspath(new_cp) != os.path.abspath(cp):
                            try:
                                os.replace(cp, new_cp)
                                res["cached_path"] = new_cp
                            except OSError as exc:
                                self._send_json(500, {"error": f"Rename failed: {exc}"})
                                return
                    res["name"] = new_name
                    if isinstance(res.get("job"), dict):
                        res["job"]["name"] = new_name
                    _save_persistent_state_locked()
                _log_line(f"Result {res_id}: renamed to '{new_name}'")
                self._send_json(200, {"ok": True, "name": new_name, **_public_queue_snapshot()})
            elif path == "/api/logs/clear":
                with _TERMINAL_LOG_LOCK:
                    _TERMINAL_LOGS.clear()
                self._send_json(200, {"lines": []})
            elif path.startswith("/api/queue/"):
                self._handle_queue_action(path)
            else:
                if self.path == "/v1/videos" and vlm_manager is not None:
                    vlm_manager.stop()
                self._proxy()

        def do_DELETE(self) -> None:
            path = self.path.split("?", 1)[0]
            if path.startswith("/api/queue/"):
                item_id = urllib.parse.unquote(path[len("/api/queue/"):])
                with _SHARED_QUEUE_LOCK:
                    item = next((q for q in _SHARED_QUEUE if q["id"] == item_id), None)
                    if item:
                        if item["status"] in ("running", "paused"):
                            item["cancelled"] = True
                            item["status"] = "running"
                            _QUEUE_COND.notify_all()
                        else:
                            _SHARED_QUEUE[:] = [q for q in _SHARED_QUEUE if q["id"] != item_id]
                            _cleanup_queue_item_files(item)
                            _save_persistent_state_locked()
                self._send_json(200, _public_queue_snapshot())
                return
            if path.startswith("/api/results/"):
                res_id = urllib.parse.unquote(path[len("/api/results/"):])
                with _SHARED_QUEUE_LOCK:
                    removed = next((r for r in _SHARED_RESULTS if r.get("id") == res_id), None)
                    if removed:
                        _cleanup_result_artifacts(removed)
                        _SHARED_RESULTS[:] = [r for r in _SHARED_RESULTS if r.get("id") != res_id]
                        _save_persistent_state_locked()
                self._send_json(200, _public_queue_snapshot())
                return
            if self.path.startswith("/api/upscale-video/"):
                task_id = self.path.split("?", 1)[0][len("/api/upscale-video/"):]
                with _UPSCALE_TASKS_LOCK:
                    task = _UPSCALE_TASKS.get(task_id)
                    if task:
                        task["cancelled"] = True
                self._send_json(200, {"id": task_id, "cancelled": True})
                return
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

    def handle_error(self, request, client_address) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (ConnectionResetError, BrokenPipeError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def _find_free_port(start_port: int = 8082) -> int:
    for port in range(start_port, 65535):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise RuntimeError("No free port available for VLM server")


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
    found = shutil.which("gufo.exe") or shutil.which("gufo")
    return found or ""


def _find_mmproj_for_model(model_path: str) -> str:
    model_dir = os.path.dirname(os.path.abspath(model_path))
    for search_dir in (model_dir, os.path.dirname(model_dir)):
        matches = sorted(glob.glob(os.path.join(search_dir, "mmproj*.gguf")))
        if matches:
            return matches[0]
    return ""


def _auto_discover_vlm() -> tuple[str, str]:
    search_roots = []
    hf_hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    if os.path.isdir(hf_hub):
        search_roots.append(hf_hub)
    for local_root in (r"C:\AI", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))):
        if os.path.isdir(local_root) and local_root not in search_roots:
            search_roots.append(local_root)
    if not search_roots:
        return "", ""

    candidates: list[tuple[int, str, str]] = []
    seen = set()
    for root in search_roots:
        for mmproj in glob.glob(os.path.join(root, "**", "mmproj*.gguf"), recursive=True):
            snap_dir = os.path.dirname(mmproj)
            parent_dir = os.path.dirname(snap_dir)
            ggufs = []
            for d in (snap_dir, parent_dir):
                ggufs.extend(glob.glob(os.path.join(d, "*.gguf")))
            for g in ggufs:
                bn = os.path.basename(g).lower()
                if (
                    bn.startswith("mmproj")
                    or bn.startswith("mtp-")
                    or bn.startswith("dspark-")
                    or "-draft" in bn
                    or "draft." in bn
                ):
                    continue
                shard_m = re.search(r"-(\d{5})-of-\d{5}\.gguf$", bn)
                if shard_m and shard_m.group(1) != "00001":
                    continue
                norm_g = os.path.normcase(os.path.abspath(g))
                if norm_g in seen:
                    continue
                seen.add(norm_g)
                try:
                    sz = os.path.getsize(g)
                except OSError:
                    continue
                candidates.append((sz, g, mmproj))
    if not candidates:
        return "", ""
    # Prefer Qwen3.8-Flash-Next over Inkling when available, then smallest GGUF.
    candidates.sort(key=lambda item: (0 if "qwen3.8-flash-next" in item[1].lower() else 1, item[0]))
    _, best_model, best_mmproj = candidates[0]
    return best_model, best_mmproj


def main() -> int:
    parser = argparse.ArgumentParser(description="Gufo Video Studio WebUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--backend", default="http://127.0.0.1:8081")
    parser.add_argument("--model", default="minimax-h3")
    parser.add_argument("--save-dir", default="")
    parser.add_argument("--vision-backend", default="")
    parser.add_argument("--vision-model", default="")
    parser.add_argument("--gufo-exe", default="")
    parser.add_argument("--vlm-model", default="")
    parser.add_argument("--vlm-mmproj", default="")
    parser.add_argument("--vlm-port", type=int, default=0)
    parser.add_argument("--auto-vlm", action="store_true", help="Auto-discover a local GGUF VLM (enabled by default unless --no-vlm)")
    parser.add_argument("--no-vlm", action="store_true", help="Disable auto-discovery of a local GGUF VLM")
    parser.add_argument("--parent-pid", type=int, default=0)
    args = parser.parse_args()

    if args.parent_pid > 0:
        threading.Thread(target=_watch_parent, args=(args.parent_pid,), daemon=True).start()

    vision_backend = args.vision_backend
    vision_model = args.vision_model
    vlm_model_path = args.vlm_model
    vlm_mmproj_path = args.vlm_mmproj
    if not args.no_vlm and not vlm_model_path and not vision_backend:
        vlm_model_path, discovered_mmproj = _auto_discover_vlm()
        if not vlm_mmproj_path:
            vlm_mmproj_path = discovered_mmproj

    vlm_manager = None
    if vlm_model_path and not vision_backend:
        gufo_exe = _find_gufo_exe(args.gufo_exe)
        if gufo_exe:
            if not vlm_mmproj_path:
                vlm_mmproj_path = _find_mmproj_for_model(vlm_model_path)
            vlm_manager = ManagedVlmServer(
                gufo_exe=gufo_exe,
                model_path=vlm_model_path,
                mmproj_path=vlm_mmproj_path,
                port=args.vlm_port,
            )
            print(f"On-demand VLM ready: {os.path.basename(vlm_model_path)}", flush=True)
        elif args.vlm_model:
            print("Error: --vlm-model specified, but gufo.exe was not found.", file=sys.stderr, flush=True)
            return 1

    server = ReusableThreadingHTTPServer(
        (args.host, args.port),
        make_handler(
            args.backend,
            args.model,
            args.save_dir,
            vision_backend,
            vision_model,
            vlm_manager=vlm_manager,
        ),
    )
    print(f"Gufo Video WebUI listening on http://{args.host}:{args.port} -> {args.backend}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if vlm_manager is not None:
            vlm_manager.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
