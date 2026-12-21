#include <string_view>

#include "src/cli/serve/audio_tts_api.hpp"

namespace gufo::server {

std::string_view MusicPage() {
  return R"html(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Gufo Music Studio - ACE-Music V1 Flash</title>
<style>
  :root { --bg: #0f1117; --panel: #181b24; --border: #2a2f3d; --text: #e6e8ef;
    --muted: #8b92a5; --accent: #6366f1; --hover: #4f46e5; --ok: #22c55e; --warn: #f59e0b; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); padding: 24px; }
  .wrap { max-width: 900px; margin: 0 auto; }
  header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; gap: 12px; flex-wrap: wrap; }
  h1 { font-size: 1.45rem; margin: 0; }
  .badge { font-size: 0.82rem; padding: 5px 12px; border-radius: 999px; background: var(--panel); border: 1px solid var(--border); }
  .badge.ok { border-color: var(--ok); color: var(--ok); }
  .badge.warn { border-color: var(--warn); color: var(--warn); }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 20px; margin-bottom: 16px; }
  label { display: block; font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }
  input, select, textarea { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; font-size: 0.95rem; margin-bottom: 14px; }
  textarea { min-height: 150px; resize: vertical; font-family: inherit; }
  .row { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
  .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  .chip { background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 999px;
    padding: 5px 12px; font-size: 0.82rem; cursor: pointer; width: auto; font-weight: 500; }
  .chip:hover { border-color: var(--accent); background: #1e2230; }
  button.primary { background: var(--accent); color: #fff; border: none; border-radius: 8px;
    padding: 12px 20px; font-size: 0.95rem; font-weight: 600; cursor: pointer; width: 100%; }
  button.primary:hover { background: var(--hover); }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .actions { display: flex; gap: 10px; align-items: center; margin-top: 12px; flex-wrap: wrap; }
  .dl { display: none; padding: 8px 14px; border-radius: 8px; background: #222638; color: var(--text);
    text-decoration: none; border: 1px solid var(--border); font-size: 0.88rem; cursor: pointer; }
  .dl:hover { border-color: var(--accent); }
  #status { margin-top: 10px; font-size: 0.9rem; color: var(--muted); white-space: pre-wrap; }
  .hist { display: flex; flex-direction: column; gap: 10px; }
  .hist-item { border: 1px solid var(--border); border-radius: 8px; padding: 12px; background: var(--bg); }
  .hist-meta { font-size: 0.82rem; color: var(--muted); margin-bottom: 8px; }
  .hist-actions { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 8px; }
  .cont-box { display: none; border: 1px solid var(--accent); border-radius: 10px; padding: 14px;
    background: #141827; margin-bottom: 14px; }
  .cont-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
  .cont-title { font-size: 0.9rem; font-weight: 600; color: #c7d2fe; }
  .hint { font-size: 0.8rem; color: var(--muted); margin-top: -8px; margin-bottom: 10px; }
  .cut-wrap { display: flex; gap: 8px; align-items: stretch; }
  .cut-wrap input { margin-bottom: 0; flex: 1; }
  .cut-wrap button { white-space: nowrap; margin-bottom: 0; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1 id="title">Gufo Music Studio (ACE-Music V1 Flash)</h1>
    <span id="badge" class="badge">Connecting...</span>
  </header>
  <div class="card">
    <div id="cont-box" class="cont-box">
      <div class="cont-head">
        <span id="cont-title" class="cont-title">Continuing from track</span>
        <button class="chip" type="button" onclick="clearContinuation()">Clear / New Song</button>
      </div>
      <div class="row">
        <div>
          <label for="cont-mode">Continuation Mode</label>
          <select id="cont-mode" onchange="onContModeChange()">
            <option value="extend">Extend from end</option>
            <option value="cut">Cut &amp; regenerate from timestamp</option>
          </select>
        </div>
        <div id="cut-col" style="display:none;">
          <label for="cut-sec">Cut Point (seconds)</label>
          <div class="cut-wrap">
            <input id="cut-sec" type="number" min="0" step="0.2" value="0" oninput="updateContHint()" />
            <button class="chip" type="button" onclick="usePlayerTime()">Use Player Time</button>
          </div>
        </div>
      </div>
      <div id="cont-hint" class="hint"></div>
    </div>

    <label>Quick Presets</label>
    <div class="presets">
      <button class="chip" type="button" onclick="loadPreset('bengali')">Bengali Folk-Pop</button>
      <button class="chip" type="button" onclick="loadPreset('english')">English Indie Acoustic</button>
      <button class="chip" type="button" onclick="loadPreset('lofi')">Instrumental Chill</button>
    </div>
    <label for="prompt">Style / Instructions</label>
    <input id="prompt" type="text" placeholder="e.g. warm acoustic folk-pop, fingerpicked guitar, soft percussion, expressive male vocals" />
    <label for="lyrics">Lyrics (leave empty for instrumental; when extending, append new verses below existing lyrics)</label>
    <textarea id="lyrics" placeholder="[Verse 1]&#10;Write your lyrics here..."></textarea>
    <div class="row">
      <div>
        <label id="dur-label" for="duration">Duration (seconds, optional)</label>
        <input id="duration" type="number" min="5" max="600" placeholder="Auto (LM planned)" oninput="updateContHint()" />
      </div>
      <div>
        <label for="bpm">Tempo Hint (BPM, optional)</label>
        <input id="bpm" type="number" min="40" max="240" placeholder="Auto (LM planned)" />
      </div>
      <div>
        <label for="seed">Seed (-1 = random)</label>
        <input id="seed" type="number" value="-1" />
      </div>
    </div>
    <button id="gen" class="primary" type="button" onclick="generateMusic()">Generate Music</button>
    <div class="actions">
      <audio id="player" controls style="display:none; flex:1; min-width:260px;"></audio>
      <button id="player-extend" class="dl" type="button" onclick="extendCurrent()">Continue (+30s)</button>
      <button id="player-cut" class="dl" type="button" onclick="cutCurrent()">Cut Here &amp; Regenerate</button>
      <a id="download" class="dl" download="gufo_music.wav">Download WAV</a>
    </div>
    <div id="status"></div>
  </div>
  <div id="hist-card" class="card" style="display:none;">
    <label>Generated Tracks (retained in server session memory for continuation)</label>
    <div id="history" class="hist"></div>
  </div>
</div>
<script>
const API_BASE = location.protocol === "file:" ? "http://127.0.0.1:8080" : "";
let activeModel = "ace-music-v1-flash";
let activeCont = null;
let currentTrack = null;
let activeAudioEl = null;
const TRACKS = new Map();

const PRESETS = {
  bengali: {
    prompt: "Warm melodic Bengali acoustic folk-pop song with expressive male vocals, clean fingerpicked acoustic guitar, subtle bass, soft shaker, and gentle percussion.",
    lyrics: "[Verse 1]\nMeghla dine brishti jhore janlar pashe\nTomar kotha bheshe ashe bheja batashe\nMoner ghore alo jwole tomari name\nHariye jabo duti haat dhore ei shohore\n\n[Chorus]\nO amar priyo gaan tumi shono ki\nHridoyer spondone tumi royechho ki\nShurer bhela bhashiye dilam akash pane\nTomakei khuje pai amar protiti gaane",
    duration: "32",
    seed: "2026"
  },
  english: {
    prompt: "Intimate acoustic pop ballad, fingerpicked acoustic guitar, warm bass, gentle brushes, expressive male vocal.",
    lyrics: "[Verse]\nWalking down the quiet road tonight\nUnderneath the silver moonlight\nEvery shadow fades into the dawn\nHold my hand and keep on moving on",
    duration: "30",
    seed: "42"
  },
  lofi: {
    prompt: "Warm lo-fi chillhop instrumental, mellow Rhodes electric piano, clean muted guitar, dusty boom-bap drums, subtle vinyl warmth.",
    lyrics: "",
    duration: "30",
    seed: "-1"
  }
};

function loadPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  clearContinuation();
  document.getElementById("prompt").value = p.prompt;
  document.getElementById("lyrics").value = p.lyrics;
  document.getElementById("duration").value = p.duration || "";
  document.getElementById("seed").value = p.seed;
}

function clearContinuation() {
  activeCont = null;
  document.getElementById("cont-box").style.display = "none";
  document.getElementById("dur-label").textContent = "Duration (seconds, optional)";
  document.getElementById("gen").textContent = "Generate Music";
  document.getElementById("bpm").disabled = false;
}

function startContinuation(track, mode, cutSec) {
  if (!track || !track.sessionId) return;
  activeCont = track;
  document.getElementById("prompt").value = track.prompt;
  document.getElementById("lyrics").value = track.lyrics;
  document.getElementById("cont-box").style.display = "block";
  document.getElementById("cont-mode").value = mode;
  document.getElementById("bpm").value = track.bpm > 0 ? String(track.bpm) : "";
  document.getElementById("bpm").disabled = true;
  document.getElementById("dur-label").textContent = "Total Target Duration (seconds)";
  document.getElementById("gen").textContent =
    mode === "extend" ? "Continue / Extend Music" : "Cut & Regenerate Music";

  const cutEl = document.getElementById("cut-sec");
  if (mode === "cut") {
    const c = Number.isFinite(cutSec) ? cutSec : Math.max(0, Math.round(track.duration * 5) / 10);
    cutEl.max = String(track.duration.toFixed(1));
    cutEl.value = String(Math.min(track.duration, Math.max(0, c)).toFixed(1));
    document.getElementById("duration").value = String(Math.min(600, Math.max(10, Math.round(track.duration))));
  } else {
    document.getElementById("duration").value = String(Math.min(600, Math.round(track.duration + 30)));
  }
  if (Number(document.getElementById("seed").value) === track.seed) {
    document.getElementById("seed").value = "-1";
  }
  onContModeChange();
}

function onContModeChange() {
  const mode = document.getElementById("cont-mode").value;
  document.getElementById("cut-col").style.display = mode === "cut" ? "block" : "none";
  if (activeCont) {
    document.getElementById("gen").textContent =
      mode === "extend" ? "Continue / Extend Music" : "Cut & Regenerate Music";
  }
  updateContHint();
}

function updateContHint() {
  if (!activeCont) return;
  const info = [];
  info.push(activeCont.duration.toFixed(1) + "s");
  if (activeCont.bpm > 0) info.push(activeCont.bpm + " BPM");
  if (activeCont.keyscale) info.push(activeCont.keyscale);
  document.getElementById("cont-title").textContent =
    "Continuing from " + activeCont.sessionId + " (" + info.join(" | ") + ")";

  const mode = document.getElementById("cont-mode").value;
  const totalDur = Number(document.getElementById("duration").value) || activeCont.duration + 30;
  const cutAt = mode === "extend"
    ? activeCont.duration
    : Math.max(0, Math.min(activeCont.duration, Number(document.getElementById("cut-sec").value) || 0));
  const added = Math.max(0, totalDur - cutAt);
  document.getElementById("cont-hint").textContent =
    "Keeping prefix 0.0s - " + cutAt.toFixed(1) + "s (~" + added.toFixed(1) +
    "s newly generated -> " + totalDur.toFixed(1) +
    "s total). Append new verses below existing lyrics to continue singing new lyrics cleanly.";
}

function usePlayerTime() {
  const el = activeAudioEl || document.getElementById("player");
  if (!el || !Number.isFinite(el.currentTime)) return;
  document.getElementById("cut-sec").value = el.currentTime.toFixed(1);
  updateContHint();
}

function extendCurrent() {
  if (!currentTrack) return;
  startContinuation(currentTrack, "extend", -1);
  generateMusic();
}

function cutCurrent() {
  if (!currentTrack) return;
  const t = document.getElementById("player").currentTime || 0;
  startContinuation(currentTrack, "cut", t);
  document.getElementById("cont-box").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

async function checkStatus() {
  const badge = document.getElementById("badge");
  const title = document.getElementById("title");
  try {
    const res = await fetch(API_BASE + "/v1/models");
    if (res.ok) {
      const data = await res.json();
      const firstId = (data.data && data.data[0] && data.data[0].id) || "";
      if (firstId) activeModel = firstId;
      const ids = (data.data || []).map(m => m.id).join(", ");
      badge.textContent = ids ? "Ready (" + ids + ")" : "gufo.exe Ready";
      badge.className = "badge ok";
      title.textContent = "Gufo Music Studio (" + activeModel + ")";
      return;
    }
    badge.textContent = "Server Error " + res.status;
    badge.className = "badge warn";
  } catch (_) {
    badge.textContent = "Server Offline";
    badge.className = "badge warn";
  }
}

async function generateMusic() {
  const btn = document.getElementById("gen");
  const st = document.getElementById("status");
  const dl = document.getElementById("download");
  const player = document.getElementById("player");
  const btnExt = document.getElementById("player-extend");
  const btnCut = document.getElementById("player-cut");
  btn.disabled = true;
  const started = performance.now();
  const isCont = Boolean(activeCont && activeCont.sessionId);
  const timer = setInterval(() => {
    st.textContent = (isCont ? "Continuing track via gufo.exe on GPU... " : "Generating via gufo.exe on GPU... ") +
      ((performance.now() - started) / 1000).toFixed(1) + "s";
  }, 200);
  try {
    const rawPrompt = document.getElementById("prompt").value.trim();
    const bpm = (!isCont) ? document.getElementById("bpm").value.trim() : "";
    const prompt = bpm ? (rawPrompt ? rawPrompt + ", " + bpm + " bpm" : bpm + " bpm") : rawPrompt;
    const lyrics = document.getElementById("lyrics").value.trim();
    const rawDur = Number(document.getElementById("duration").value);
    const rawSeed = Number(document.getElementById("seed").value);
    const seed = Number.isFinite(rawSeed) && rawSeed >= 0
      ? Math.trunc(rawSeed)
      : Math.floor(Math.random() * 2147483647);
    const payload = {
      model: activeModel,
      input: lyrics || prompt || "instrumental music",
      instructions: prompt || "instrumental music",
      language: "auto",
      response_format: "wav",
      seed: seed
    };
    if (Number.isFinite(rawDur) && rawDur >= 5 && rawDur <= 600) {
      payload.max_new_tokens = Math.round(rawDur * 25);
    }
    let cutUsed = -1;
    if (isCont) {
      payload.continuation_id = activeCont.sessionId;
      const mode = document.getElementById("cont-mode").value;
      if (mode === "cut") {
        cutUsed = Math.max(0, Number(document.getElementById("cut-sec").value) || 0);
        payload.cut_seconds = cutUsed;
      }
    }

    const res = await fetch(API_BASE + "/v1/audio/speech", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    if (!res.ok) {
      st.textContent = "Error " + res.status + ": " + (await res.text());
      return;
    }

    const sessionId = res.headers.get("X-Gufo-Session-Id") || "";
    let meta = {};
    try {
      const mh = res.headers.get("X-Gufo-Music-Meta");
      if (mh) meta = JSON.parse(mh);
    } catch (_) {}

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const durSec = Number(meta.duration_seconds) || rawDur || 30;
    const track = {
      sessionId: sessionId || meta.session_id || "",
      parentId: meta.parent_session_id || (isCont ? activeCont.sessionId : ""),
      prompt: rawPrompt || meta.caption || "Instrumental",
      lyrics: lyrics,
      duration: durSec,
      bpm: Number(meta.bpm) || 0,
      keyscale: meta.keyscale || "",
      seed: seed,
      cutFrame: Number(meta.cut_frame) || 0,
      url: url
    };
    if (track.sessionId) {
      TRACKS.set(track.sessionId, track);
      currentTrack = track;
    }

    player.src = url;
    player.style.display = "block";
    activeAudioEl = player;
    player.play().catch(() => {});
    dl.href = url;
    dl.download = (track.sessionId ? "gufo_" + track.sessionId : "gufo_music_seed_" + seed) + ".wav";
    dl.style.display = "inline-block";
    if (track.sessionId) {
      btnExt.style.display = "inline-block";
      btnCut.style.display = "inline-block";
    }

    const elapsed = ((performance.now() - started) / 1000).toFixed(2);
    const details = [durSec.toFixed(1) + "s"];
    if (track.bpm > 0) details.push(track.bpm + " BPM");
    if (track.keyscale) details.push(track.keyscale);
    if (track.sessionId) details.push("session " + track.sessionId);
    st.textContent = "Generated " + (blob.size / 1048576).toFixed(2) + " MB WAV in " + elapsed +
      "s (" + details.join(" | ") + " | seed " + seed + ")";

    const histCard = document.getElementById("hist-card");
    const hist = document.getElementById("history");
    histCard.style.display = "block";
    const item = document.createElement("div");
    item.className = "hist-item";
    const metaEl = document.createElement("div");
    metaEl.className = "hist-meta";
    const prefixNote = track.cutFrame > 0
      ? " | continued from " + (track.cutFrame / 25).toFixed(1) + "s"
      : "";
    metaEl.textContent = track.prompt + " | " + details.join(" | ") + prefixNote + " | seed " + seed + " | " + elapsed + "s";
    const au = document.createElement("audio");
    au.controls = true;
    au.src = url;
    au.style.width = "100%";
    au.addEventListener("play", () => { activeAudioEl = au; });
    au.addEventListener("seeked", () => { activeAudioEl = au; });
    item.appendChild(metaEl);
    item.appendChild(au);

    if (track.sessionId) {
      const hAct = document.createElement("div");
      hAct.className = "hist-actions";

      const bExt = document.createElement("button");
      bExt.type = "button";
      bExt.className = "chip";
      bExt.textContent = "Extend (+30s)";
      bExt.onclick = () => {
        startContinuation(track, "extend", -1);
        generateMusic();
      };

      const bEdit = document.createElement("button");
      bEdit.type = "button";
      bEdit.className = "chip";
      bEdit.textContent = "Continue / Edit Lyrics";
      bEdit.onclick = () => {
        activeAudioEl = au;
        startContinuation(track, "extend", -1);
        document.getElementById("lyrics").focus();
      };

      const bCut = document.createElement("button");
      bCut.type = "button";
      bCut.className = "chip";
      bCut.textContent = "Cut at Current Time & Regenerate";
      bCut.onclick = () => {
        activeAudioEl = au;
        startContinuation(track, "cut", au.currentTime || 0);
        document.getElementById("cont-box").scrollIntoView({ behavior: "smooth", block: "nearest" });
      };

      hAct.appendChild(bExt);
      hAct.appendChild(bEdit);
      hAct.appendChild(bCut);
      item.appendChild(hAct);
    }

    hist.prepend(item);
    if (track.sessionId) {
      clearContinuation();
    }
  } catch (e) {
    st.textContent = "Request failed: " + e;
  } finally {
    clearInterval(timer);
    btn.disabled = false;
  }
}

loadPreset("bengali");
checkStatus();
setInterval(checkStatus, 5000);
</script>
</body>
</html>
)html";
}

}  // namespace gufo::server
