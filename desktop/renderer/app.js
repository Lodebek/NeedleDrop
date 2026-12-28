const API = "http://127.0.0.1:8787";
const WS_URL = "ws://127.0.0.1:8787/ws?client_id=desktop";

const audio = document.getElementById("audio");
const clockEl = document.getElementById("clock");
const marqueeEl = document.getElementById("marquee");
const shadeTitleEl = document.getElementById("shadeTitle");
const fmtChip = document.getElementById("fmtChip");
const kbpsChip = document.getElementById("kbpsChip");
const yearChip = document.getElementById("yearChip");
const indexBadge = document.getElementById("indexBadge");
const duckBadge = document.getElementById("duckBadge");
const shadeDuck = document.getElementById("shadeDuck");
const duckToggleBtn = document.getElementById("duckToggleBtn");
const wakeToggleBtn = document.getElementById("wakeToggleBtn");
const modeBtn = document.getElementById("modeBtn");
const connLed = document.getElementById("connLed");
const djToast = document.getElementById("djToast");
const seekBar = document.getElementById("seekBar");
const volBar = document.getElementById("volBar");
const playlistEl = document.getElementById("playlist");
const sessionLabelEl = document.getElementById("sessionLabel");
const cmdInput = document.getElementById("cmdInput");
const micBtn = document.getElementById("micBtn");
const voiceMeter = document.getElementById("voiceMeter");
const voiceMeterFill = document.getElementById("voiceMeterFill");
const micSelect = document.getElementById("micSelect");
const phonePopover = document.getElementById("phonePopover");
const phoneUrlEl = document.getElementById("phoneUrl");
const phoneQrEl = document.getElementById("phoneQr");
const phoneCloseBtn = document.getElementById("phoneCloseBtn");
const phoneNewQrBtn = document.getElementById("phoneNewQrBtn");
const phoneCopyBtn = document.getElementById("phoneCopyBtn");
let lastPairUrl = "";
const keysOverlay = document.getElementById("keysOverlay");
const keysListEl = document.getElementById("keysList");
const keysHookStatusEl = document.getElementById("keysHookStatus");
const specCanvas = document.getElementById("spec");
const specCtx = specCanvas.getContext("2d");

let isVoiceListening = false;
let isVoiceDipped = false;

const KEY_ACTIONS = [
  { id: "command", label: "Activate DJ" },
  { id: "nope", label: "Nope (Skip)" },
  { id: "play_pause", label: "Play / Pause" },
  { id: "toggle_duck", label: "Toggle Duck" },
];
let hotkeyState = { available: true, hook_active: false, capturing: null, bindings: {} };

let queue = [];
let history = [];
let currentTrack = null;
let currentIdx = -1;
let userVolume = parseFloat(volBar.value) || 0.82;
let vibeMode = "drift";
let duckEnabled = true;
let wakeEnabled = true;
let isDucked = false;
let wasPlayingBeforeDuck = false;
let expanded = false;
let shade = false;
let aiRadioActive = false;
let aiRadioEpoch = 0;
let aiRadioTitle = "";
let waitingForAiTrack = false;
let drawerTab = "queue"; // "queue" | "favs"
let favorites = [];

// Web Audio graph
let audioCtx = null;
let gainNode = null;
let analyser = null;
let freqData = null;
const peaks = new Float32Array(20);

function ensureAudioGraph() {
  if (audioCtx) {
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    return;
  }
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const src = audioCtx.createMediaElementSource(audio);
  gainNode = audioCtx.createGain();
  gainNode.gain.value = userVolume;
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 64;
  analyser.smoothingTimeConstant = 0.72;
  freqData = new Uint8Array(analyser.frequencyBinCount);
  src.connect(gainNode);
  gainNode.connect(analyser);
  analyser.connect(audioCtx.destination);
}

function fmtTime(sec) {
  if (!isFinite(sec) || sec < 0) return "00:00";
  const s = Math.floor(sec);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function toast(text) {
  djToast.textContent = text;
}

function setMarquee(text) {
  marqueeEl.textContent = text;
  shadeTitleEl.textContent = text;
  if (text.length > 28) marqueeEl.classList.add("scrolling");
  else marqueeEl.classList.remove("scrolling");
}

const nopeBtn = document.getElementById("nopeBtn");
const starBtn = document.getElementById("starBtn");
const riffBtn = document.getElementById("riffBtn");
const tabQueueBtn = document.getElementById("tabQueueBtn");
const tabFavsBtn = document.getElementById("tabFavsBtn");

function syncRiffButton() {
  if (!riffBtn) return;
  if (aiRadioActive) {
    riffBtn.textContent = "■ STOP AI";
    riffBtn.classList.add("radio-on");
    riffBtn.title = "Stop endless AI Radio";
  } else {
    riffBtn.textContent = "⚡ RIFF";
    riffBtn.classList.remove("radio-on");
    riffBtn.title = "Riff on current track (queues AI radio up next)";
  }
}

function updateTrackUI(track) {
  if (!track) return;
  const label = `${track.artist} — ${track.title}`;
  setMarquee(label);
  if (track.is_favorite) {
    fmtChip.textContent = "AI FAV";
    kbpsChip.textContent = track.bpm ? `${track.bpm} BPM` : "SAVED AI";
    yearChip.textContent = track.year || "SAVED";
    if (starBtn) starBtn.textContent = "★ SAVED";
    if (nopeBtn) nopeBtn.textContent = "✕ SKIP";
  } else if (track.is_generated) {
    fmtChip.textContent = "AI GEN";
    kbpsChip.textContent = track.bpm ? `${track.bpm} BPM` : "ACE-STEP";
    yearChip.textContent = "NEW";
    if (starBtn) starBtn.textContent = "★ KEEP AI";
    if (nopeBtn) nopeBtn.textContent = "✕ TRASH AI";
  } else {
    fmtChip.textContent = (track.ext || "").replace(".", "").toUpperCase() || "AUDIO";
    kbpsChip.textContent = track.bitrate ? `${Math.round(track.bitrate / 1000)} kbps` : "VBR";
    yearChip.textContent = track.year || "----";
    if (starBtn) starBtn.textContent = "★ STAR";
    if (nopeBtn) nopeBtn.textContent = "✕ NOPE";
  }
  renderPlaylist();
}

function renderPlaylist() {
  playlistEl.innerHTML = "";
  if (drawerTab === "favs") {
    if (favorites.length === 0) {
      const empty = document.createElement("div");
      empty.className = "pl-empty";
      empty.textContent = "No saved AI tracks yet — hit ★ KEEP AI while one plays!";
      playlistEl.appendChild(empty);
      return;
    }
    favorites.forEach((t, idx) => {
      const row = document.createElement("div");
      row.className = "pl-item" + (currentTrack && t.id === currentTrack.id ? " active" : "");
      const metaParts = [];
      if (t.bpm) metaParts.push(`${t.bpm} BPM`);
      if (t.duration_sec) metaParts.push(fmtTime(t.duration_sec));
      const metaText = metaParts.join(" · ") || "AI FAV";
      row.innerHTML = `<span class="pl-name">${idx + 1}. ${escapeHtml(t.title)}</span><span class="pl-meta">${escapeHtml(metaText)}</span><button type="button" class="pl-del" title="Delete saved AI favorite">×</button>`;
      row.ondblclick = (ev) => {
        if (ev.target && ev.target.classList.contains("pl-del")) return;
        queue = [...favorites];
        playTrack(t, idx);
      };
      row.querySelector(".pl-del").onclick = async (ev) => {
        ev.stopPropagation();
        try {
          await apiJson(`/api/favorites/${t.fav_id}`, { method: "DELETE" });
          toast(`Deleted favorite: ${t.title}`);
          await loadFavorites();
        } catch (e) {
          toast("Delete error: " + e.message);
        }
      };
      playlistEl.appendChild(row);
    });
    return;
  }
  queue.forEach((t, idx) => {
    const row = document.createElement("div");
    row.className = "pl-item" + (currentTrack && t.id === currentTrack.id ? " active" : "");
    const scoreStr = t.score != null ? ` ${t.score.toFixed(2)}` : "";
    row.innerHTML = `<span class="pl-name">${idx + 1}. ${escapeHtml(t.artist)} — ${escapeHtml(t.title)}</span><span class="pl-meta">${escapeHtml(t.reason || "")}${scoreStr}</span>`;
    row.ondblclick = () => playTrack(t, idx);
    playlistEl.appendChild(row);
  });
}

async function loadFavorites() {
  try {
    const res = await apiJson("/api/favorites");
    favorites = res.tracks || [];
    if (tabFavsBtn) tabFavsBtn.textContent = `★ AI FAVS (${favorites.length})`;
    if (drawerTab === "favs") renderPlaylist();
  } catch (_) {}
}

function setDrawerTab(tab) {
  drawerTab = tab === "favs" ? "favs" : "queue";
  if (tabQueueBtn) tabQueueBtn.classList.toggle("active", drawerTab === "queue");
  if (tabFavsBtn) tabFavsBtn.classList.toggle("active", drawerTab === "favs");
  if (drawerTab === "favs") loadFavorites();
  else renderPlaylist();
}

function escapeHtml(s) {
  return String(s || "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function apiJson(path, opts) {
  const res = await fetch(API + path, {
    ...opts,
    headers: {
      "Content-Type": "application/json",
      "X-NeedleDrop-Client": "desktop",
      ...((opts && opts.headers) || {}),
    },
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function playTrack(track, idxInQueue = -1) {
  if (!track) return;
  ensureAudioGraph();
  if (currentTrack && currentTrack.id !== track.id) {
    history.push(currentTrack);
    if (history.length > 50) history.shift();
  }
  currentTrack = track;
  currentIdx = idxInQueue >= 0 ? idxInQueue : queue.findIndex((t) => t.id === track.id);
  updateTrackUI(track);
  updateDesktopMediaSession(track);
  audio.src = track.stream_url ? API + track.stream_url : `${API}/api/audio/${track.id}`;
  if (!isDucked) {
    gainNode.gain.cancelScheduledValues(audioCtx.currentTime);
    gainNode.gain.setValueAtTime(userVolume, audioCtx.currentTime);
    try {
      await audio.play();
    } catch (e) {
      toast(`Playback error: ${e.message}`);
    }
  } else {
    wasPlayingBeforeDuck = true;
  }
  apiJson("/api/now-playing", { method: "POST", body: JSON.stringify(track) }).catch(() => {});
}

async function ensureQueueAndPlay() {
  if (queue.length === 0) {
    await refreshQueue();
  }
  if (queue.length > 0) {
    const nextIdx = currentIdx >= 0 && currentIdx < queue.length ? currentIdx : 0;
    await playTrack(queue[nextIdx], nextIdx);
  }
}

async function playNext(naturalEnd = false) {
  if (naturalEnd && currentTrack && !currentTrack.is_generated) {
    apiJson("/api/dj/feedback", {
      method: "POST",
      body: JSON.stringify({ track_id: currentTrack.id, event: "complete" }),
    }).catch(() => {});
  }
  if (currentIdx + 1 < queue.length) {
    await playTrack(queue[currentIdx + 1], currentIdx + 1);
    return;
  }
  if (aiRadioActive) {
    waitingForAiTrack = true;
    audio.pause();
    toast(`⚡ Generating next ${aiRadioTitle || "AI"} track — starts automatically in a few seconds...`);
    return;
  }
  await refreshQueue();
  if (queue.length > 0) await playTrack(queue[0], 0);
}

async function playPrev() {
  if (audio.currentTime > 4) {
    audio.currentTime = 0;
    return;
  }
  if (history.length > 0) {
    const prev = history.pop();
    await playTrack(prev, -1);
  }
}

async function handleNope(isBan = false) {
  if (!currentTrack) {
    await ensureQueueAndPlay();
    return;
  }
  if (currentTrack.is_favorite) {
    toast("Skipped saved favorite.");
    await playNext(false);
    return;
  }
  if (currentTrack.is_generated) {
    const genId = currentTrack.gen_id;
    toast("✕ Trashed AI track — moving on...");
    try {
      await apiJson(`/api/generated/${genId}/trash`, { method: "POST" });
    } catch (_) {}
    const dropIdx = queue.findIndex((t) => t.id === currentTrack.id);
    if (dropIdx >= 0) {
      queue.splice(dropIdx, 1);
      currentIdx = Math.max(-1, dropIdx - 1);
    }
    currentTrack = null;
    await playNext(false);
    return;
  }
  const ev = isBan ? "ban" : audio.currentTime < 15 ? "skip_early" : "skip_mid";
  const skipped = currentTrack;
  toast(isBan ? `Banned: ${skipped.artist} — steering away...` : `Nope (${ev}) — steering vibe away...`);
  try {
    const res = await apiJson("/api/dj/feedback", {
      method: "POST",
      body: JSON.stringify({ track_id: skipped.id, event: ev }),
    });
    if (res.replacement_tracks && res.replacement_tracks.length > 0) {
      queue = res.replacement_tracks;
      currentIdx = -1;
      await playTrack(queue[0], 0);
      return;
    }
  } catch (e) {
    toast("Feedback error: " + e.message);
  }
  await playNext(false);
}

async function handleStar() {
  if (!currentTrack) return;
  if (currentTrack.is_favorite) {
    toast("Already saved in ★ AI FAVS!");
    return;
  }
  if (currentTrack.is_generated) {
    try {
      const res = await apiJson(`/api/generated/${currentTrack.gen_id}/keep`, { method: "POST" });
      if (res && res.ok) {
        toast("★ SAVED AI track to ★ AI FAVS!");
        loadFavorites();
      } else {
        toast("Keep error: " + ((res && res.error) || "failed"));
      }
    } catch (e) {
      toast("Keep error: " + e.message);
    }
    return;
  }
  try {
    await apiJson("/api/dj/feedback", {
      method: "POST",
      body: JSON.stringify({ track_id: currentTrack.id, event: "star" }),
    });
    toast(`★ Starred ${currentTrack.title} — pulling vibe closer`);
  } catch (e) {
    toast("Star error: " + e.message);
  }
}

async function refreshQueue() {
  try {
    const res = await apiJson("/api/dj/queue?count=16");
    queue = res.tracks || [];
    sessionLabelEl.textContent = res.session_label ? res.session_label.toUpperCase() : "QUEUE";
    currentIdx = -1;
    renderPlaylist();
  } catch (e) {
    toast("Queue error: " + e.message);
  }
}

async function runDjCommand(text, altText = "") {
  const q = (text || "").trim();
  if (!q) return;
  toast(`DJ thinking: "${q}"...`);
  try {
    const res = await apiJson("/api/dj/command", {
      method: "POST",
      body: JSON.stringify({ text: q, alt_text: altText || null }),
    });
    toast(res.summary || "Updated queue.");
    if (res.control_action === "ignore") {
      toast(res.summary || "Ignored non-music speech.");
      return;
    } else if (res.control_action === "skip") {
      await handleNope(false);
      return;
    } else if (res.control_action === "pause") {
      audio.pause();
      return;
    } else if (res.control_action === "resume") {
      togglePlayPause();
      return;
    } else if (res.control_action === "star") {
      await handleStar();
      return;
    } else if (res.control_action === "stop_generate") {
      await exitAiRadio();
      return;
    } else if (res.control_action === "lock_artist") {
      if (res.vibe_mode) {
        vibeMode = res.vibe_mode;
        modeBtn.textContent = vibeMode.toUpperCase();
      }
      if (res.session_label) sessionLabelEl.textContent = res.session_label.toUpperCase();
      const lockedLow = (res.locked_artist || "").trim().toLowerCase();
      const sameArtist = Boolean(
        lockedLow &&
        currentTrack &&
        !currentTrack.is_generated &&
        (currentTrack.artist || "").trim().toLowerCase() === lockedLow
      );
      if (sameArtist) {
        const upcoming = (res.tracks || []).filter((t) => t && String(t.id) !== String(currentTrack.id));
        queue = [currentTrack, ...upcoming];
        currentIdx = 0;
        renderPlaylist();
        toast(`Locked strictly to ${res.locked_artist} — keeping current song playing.`);
      } else if (res.tracks && res.tracks.length > 0) {
        queue = res.tracks;
        await playTrack(queue[0], 0);
      }
      return;
    } else if (res.control_action === "unlock_artist") {
      if (res.vibe_mode) {
        vibeMode = res.vibe_mode;
        modeBtn.textContent = vibeMode.toUpperCase();
      }
      if (res.session_label) sessionLabelEl.textContent = res.session_label.toUpperCase();
      toast(res.summary || "Artist lock cleared — drifting freely again.");
      return;
    } else if (res.control_action === "generate") {
      const plan = res.plan || {};
      const gTitle = plan.gen_title || "AI Track";
      const useAfterCurrent = Boolean(plan.after_current && currentTrack && !audio.paused);
      aiRadioActive = true;
      aiRadioTitle = gTitle;
      waitingForAiTrack = false;
      syncRiffButton();
      sessionLabelEl.textContent = useAfterCurrent ? `NEXT: ${gTitle.toUpperCase()}` : `AI: ${gTitle.toUpperCase()}`;
      toast(
        useAfterCurrent
          ? `⚡ Riffing up next: ${gTitle} (finishes while this track plays)...`
          : `⚡ Starting AI Radio: ${gTitle}...`
      );
      try {
        const gRes = await apiJson("/api/generate", {
          method: "POST",
          body: JSON.stringify({
            prompt: plan.gen_prompt || plan.sonic_descriptor || q,
            title: gTitle,
            instrumental: plan.instrumental !== false,
            duration_sec: plan.duration_sec || 90,
            explicit_duration: Boolean(plan.explicit_duration),
            continuous: true,
            after_current: useAfterCurrent,
            client_id: "desktop",
          }),
        });
        if (!gRes || gRes.ok === false) {
          aiRadioActive = false;
          syncRiffButton();
          toast("AI Gen error: " + ((gRes && gRes.error) || "unavailable"));
        } else if (gRes.epoch) {
          aiRadioEpoch = gRes.epoch;
        }
      } catch (e) {
        aiRadioActive = false;
        syncRiffButton();
        toast("AI Gen error: " + e.message);
      }
      return;
    }
    aiRadioActive = false;
    waitingForAiTrack = false;
    syncRiffButton();
    sessionLabelEl.textContent = (res.session_label || "").toUpperCase();
    if (res.tracks && res.tracks.length > 0) {
      queue = res.tracks;
      await playTrack(queue[0], 0);
    }
  } catch (e) {
    toast("DJ error: " + e.message);
  }
}

async function cycleMode() {
  const order = ["drift", "lock", "explore"];
  const next = order[(order.indexOf(vibeMode) + 1) % order.length];
  try {
    const res = await apiJson("/api/dj/mode", {
      method: "POST",
      body: JSON.stringify({ mode: next }),
    });
    vibeMode = res.mode;
    modeBtn.textContent = vibeMode.toUpperCase();
    toast(`Vibe mode → ${vibeMode.toUpperCase()}`);
  } catch (e) {
    toast("Mode error: " + e.message);
  }
}

function applyDuckState(state) {
  if (!state) return;
  duckEnabled = Boolean(state.enabled);
  const nowDucked = Boolean(state.enabled && state.ducked);
  duckToggleBtn.classList.toggle("active", duckEnabled);
  if (!duckEnabled) {
    duckBadge.textContent = "DUCK: OFF";
    duckBadge.className = "duck-badge off";
    shadeDuck.className = "shade-duck";
    shadeDuck.textContent = "OFF";
  } else if (nowDucked) {
    const src = (state.source || "APP").replace(/\.exe$/i, "");
    duckBadge.textContent = `DUCKED (${src})`;
    duckBadge.className = "duck-badge ducked";
    shadeDuck.className = "shade-duck ducked";
    shadeDuck.textContent = "DUCK";
  } else {
    duckBadge.textContent = "DUCK: READY";
    duckBadge.className = "duck-badge";
    shadeDuck.className = "shade-duck";
    shadeDuck.textContent = "DUCK";
  }

  if (nowDucked && !isDucked) {
    isDucked = true;
    wasPlayingBeforeDuck = !audio.paused;
    if (wasPlayingBeforeDuck && audioCtx && gainNode) {
      const t = audioCtx.currentTime;
      gainNode.gain.cancelScheduledValues(t);
      gainNode.gain.setValueAtTime(Math.max(0.0001, gainNode.gain.value), t);
      gainNode.gain.exponentialRampToValueAtTime(0.0001, t + 0.35);
      setTimeout(() => {
        if (isDucked && !audio.paused) audio.pause();
      }, 370);
    }
  } else if (!nowDucked && isDucked) {
    isDucked = false;
    if (wasPlayingBeforeDuck && currentTrack && audioCtx && gainNode) {
      audio.play().catch(() => {});
      const t = audioCtx.currentTime;
      gainNode.gain.cancelScheduledValues(t);
      gainNode.gain.setValueAtTime(0.0001, t);
      gainNode.gain.exponentialRampToValueAtTime(Math.max(0.01, userVolume), t + 1.1);
    }
    wasPlayingBeforeDuck = false;
  }
}

async function toggleDuck() {
  try {
    const state = await apiJson("/api/ducking/config", {
      method: "POST",
      body: JSON.stringify({ enabled: !duckEnabled }),
    });
    applyDuckState(state);
  } catch (e) {
    toast("Duck toggle error: " + e.message);
  }
}

function togglePlayPause() {
  if (!currentTrack) {
    ensureQueueAndPlay();
    return;
  }
  ensureAudioGraph();
  if (audio.paused) {
    isDucked = false;
    gainNode.gain.cancelScheduledValues(audioCtx.currentTime);
    gainNode.gain.setValueAtTime(userVolume, audioCtx.currentTime);
    audio.play().catch(() => {});
  } else {
    audio.pause();
  }
}

function applyWakeState(state) {
  if (!state || !wakeToggleBtn) return;
  wakeEnabled = Boolean(state.enabled);
  wakeToggleBtn.classList.toggle("active", wakeEnabled && Boolean(state.available));
  if (!state.available) {
    wakeToggleBtn.title = `Wake word unavailable: ${state.last_error || "model missing"}`;
    wakeToggleBtn.textContent = "WAKE!";
  } else if (!wakeEnabled) {
    wakeToggleBtn.title = "Offline 'Hey DJ' wake word: OFF (click to enable)";
    wakeToggleBtn.textContent = "WAKE";
  } else if (state.paused_reason === "ducked") {
    wakeToggleBtn.title = "Offline 'Hey DJ' paused while external audio/call is active";
    wakeToggleBtn.textContent = "WAKE";
  } else {
    wakeToggleBtn.title = "Offline 'Hey DJ' wake word: ON — say 'Hey DJ' anytime (click to disable)";
    wakeToggleBtn.textContent = "WAKE";
  }
}

async function toggleWake() {
  try {
    const state = await apiJson("/api/wakeword/config", {
      method: "POST",
      body: JSON.stringify({ enabled: !wakeEnabled }),
    });
    applyWakeState(state);
    toast(state.enabled ? "Wake word ON — say 'Hey DJ' anytime!" : "Wake word OFF (mic stays closed until hotkey)");
  } catch (e) {
    toast("Wake toggle error: " + e.message);
  }
}

async function pollStatus() {
  try {
    const st = await apiJson("/api/status");
    connLed.classList.add("online");
    const ep = st.embed_progress || {};
    const done = ep.done != null ? ep.done : st.embedded_loaded;
    const total = ep.total != null ? ep.total : st.total_tracks;
    if (done >= total && total > 0) {
      indexBadge.textContent = `INDEX: ${total.toLocaleString()} READY`;
    } else {
      indexBadge.textContent = `INDEX: ${(done / 1000).toFixed(1)}k/${(total / 1000).toFixed(1)}k`;
    }
    if (st.remote_url) phoneUrlEl.textContent = st.remote_url;
    if (st.vibe_mode) {
      vibeMode = st.vibe_mode;
      modeBtn.textContent = vibeMode.toUpperCase();
    }
    if (st.generator && typeof st.generator.radio_active === "boolean") {
      const owner = st.generator.radio_client_id;
      aiRadioActive = Boolean(st.generator.radio_active && (!owner || owner === "desktop"));
      syncRiffButton();
    }
    if (st.hotkeys) renderHotkeys(st.hotkeys);
    if (st.wakeword) applyWakeState(st.wakeword);
    applyDuckState(st.ducking);
  } catch (_) {
    connLed.classList.remove("online");
  }
}

function renderHotkeys(state) {
  if (!state) return;
  hotkeyState = { ...hotkeyState, ...state };
  const bindings = hotkeyState.bindings || {};
  const cap = hotkeyState.capturing;

  if (keysHookStatusEl) {
    if (!hotkeyState.hook_active) {
      keysHookStatusEl.textContent = "Hook inactive: " + (hotkeyState.last_error || "unavailable");
      keysHookStatusEl.style.color = "#ff8c96";
    } else if (cap) {
      keysHookStatusEl.textContent = "PRESS ANY KEY NOW... (ESC to cancel)";
      keysHookStatusEl.style.color = "#ffb020";
    } else {
      keysHookStatusEl.textContent = "Click SET, then press ANY key (Logitech Music, Media Stop, F12, etc.)";
      keysHookStatusEl.style.color = "#6de89c";
    }
  }

  if (keysListEl) {
    keysListEl.innerHTML = "";
    KEY_ACTIONS.forEach(({ id, label }) => {
      const b = bindings[id];
      const isCap = cap === id;
      const row = document.createElement("div");
      row.className = "key-row" + (isCap ? " capturing" : "");
      const keyText = isCap ? "PRESS ANY KEY..." : b && b.label ? b.label : "Unassigned";
      row.innerHTML = `
        <span class="key-label">${escapeHtml(label)}</span>
        <span class="key-val">${escapeHtml(keyText)}</span>
        <button class="wbtn wbtn-sm" data-set="${id}">${isCap ? "..." : "SET"}</button>
        <button class="wbtn wbtn-sm" data-clr="${id}">CLR</button>
      `;
      row.querySelector(`[data-set="${id}"]`).onclick = async () => {
        try {
          const st = await apiJson("/api/hotkeys/capture", {
            method: "POST",
            body: JSON.stringify({ action: id }),
          });
          renderHotkeys(st);
        } catch (e) {
          toast("Capture error: " + e.message);
        }
      };
      row.querySelector(`[data-clr="${id}"]`).onclick = async () => {
        try {
          const st = await apiJson("/api/hotkeys/clear", {
            method: "POST",
            body: JSON.stringify({ action: id }),
          });
          renderHotkeys(st);
          toast(`Cleared key for ${label}`);
        } catch (e) {
          toast("Clear error: " + e.message);
        }
      };
      keysListEl.appendChild(row);
    });
  }

  const hkStatusEl = document.getElementById("hkStatus");
  if (hkStatusEl) {
    const cmd = (bindings.command && bindings.command.label) || "none";
    const nope = (bindings.nope && bindings.nope.label) || "none";
    const pp = (bindings.play_pause && bindings.play_pause.label) || "none";
    hkStatusEl.textContent = `Hook ${hotkeyState.hook_active ? "✓" : "✗"} | DJ: ${cmd} | Play: ${pp} | Nope: ${nope}`;
    hkStatusEl.style.color = hotkeyState.hook_active ? "#5ee694" : "#ff8c96";
  }
  cmdInput.placeholder = `${(bindings.command && bindings.command.label) || "KEYS"}: play me Miles Davis / bridge Yes to Miles`;
}

function openKeysOverlay() {
  phonePopover.classList.add("hidden");
  keysOverlay.classList.remove("hidden");
  if (shade) {
    shade = false;
    window.ambiance.setMode(expanded ? "expanded" : "normal");
  }
  renderHotkeys(hotkeyState);
}

async function closeKeysOverlay() {
  if (hotkeyState.capturing) {
    try {
      const st = await apiJson("/api/hotkeys/cancel", { method: "POST" });
      renderHotkeys(st);
    } catch (_) {}
  }
  keysOverlay.classList.add("hidden");
}

function dipForVoice(active) {
  if (!audioCtx || !gainNode) return;
  const t = audioCtx.currentTime;
  if (active && !isVoiceDipped) {
    isVoiceDipped = true;
    if (!isDucked && !audio.paused) {
      gainNode.gain.cancelScheduledValues(t);
      gainNode.gain.setValueAtTime(Math.max(0.0001, gainNode.gain.value), t);
      gainNode.gain.exponentialRampToValueAtTime(Math.max(0.0001, userVolume * 0.12), t + 0.18);
    }
  } else if (!active && isVoiceDipped) {
    isVoiceDipped = false;
    if (!isDucked) {
      gainNode.gain.cancelScheduledValues(t);
      gainNode.gain.setValueAtTime(Math.max(0.0001, gainNode.gain.value), t);
      gainNode.gain.exponentialRampToValueAtTime(Math.max(0.01, userVolume), t + 0.35);
    }
  }
}

async function triggerVoiceListen() {
  try {
    const res = await apiJson("/api/voice/listen", { method: "POST" });
    if (res && res.ok === false) toast(res.error || "Voice unavailable");
  } catch (e) {
    toast("Voice error: " + e.message);
  }
}

function routeVoiceTranscript(raw, altText = "") {
  const text = (raw || "").trim();
  if (!text) return;
  const norm = text.toLowerCase().replace(/[.!?,]+$/g, "").trim();
  cmdInput.value = text;
  if (["nope", "skip", "next", "next track", "next song", "not feeling this"].includes(norm)) {
    handleNope(false);
  } else if (["pause", "stop", "quiet", "shut up"].includes(norm)) {
    audio.pause();
    toast(`Voice: "${text}" → Paused`);
  } else if (["play", "resume", "unpause"].includes(norm)) {
    togglePlayPause();
    toast(`Voice: "${text}" → Playing`);
  } else if (["star", "love this", "more like this", "like this", "favorite", "keep", "keep this", "save", "save this"].includes(norm)) {
    handleStar();
  } else if (["trash", "trash this", "delete", "delete this"].includes(norm)) {
    handleNope(false);
  } else {
    runDjCommand(text, altText);
  }
}

function handleVoiceEvent(m) {
  if (m.status === "listening") {
    isVoiceListening = true;
    micBtn.classList.add("listening");
    micBtn.textContent = "●";
    voiceMeter.classList.remove("hidden");
    voiceMeterFill.style.width = `${Math.round((m.level || 0) * 100)}%`;
    dipForVoice(true);
    toast(m.speech ? "● Hearing you... (2.6s pause sends)" : "● LISTENING... speak freely (2.6s pause sends, or tap Music key)");
  } else if (m.status === "transcribing") {
    isVoiceListening = false;
    micBtn.classList.remove("listening");
    micBtn.textContent = "MIC";
    voiceMeter.classList.add("hidden");
    dipForVoice(false);
    toast("Transcribing locally...");
  } else if (m.status === "transcribed") {
    isVoiceListening = false;
    micBtn.classList.remove("listening");
    micBtn.textContent = "MIC";
    voiceMeter.classList.add("hidden");
    dipForVoice(false);
    routeVoiceTranscript(m.text, m.alt_text || "");
  } else if (m.status === "idle") {
    isVoiceListening = false;
    micBtn.classList.remove("listening");
    micBtn.textContent = "MIC";
    voiceMeter.classList.add("hidden");
    dipForVoice(false);
    if (m.reason === "no_speech") toast("Didn't catch anything — try again or type.");
    else if (m.reason === "error") toast("Mic error: " + (m.error || "unknown"));
  }
}

async function loadMicDevices() {
  if (!micSelect) return;
  try {
    const res = await apiJson("/api/voice/devices");
    micSelect.innerHTML = "";
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = "Windows Default Microphone";
    if (res.selected_index == null) defOpt.selected = true;
    micSelect.appendChild(defOpt);
    (res.devices || []).forEach((d) => {
      const opt = document.createElement("option");
      opt.value = String(d.index);
      const tag = d.is_default ? " [default]" : "";
      opt.textContent = `${d.name}${tag} (${d.hostapi})`;
      if (res.selected_index === d.index) opt.selected = true;
      micSelect.appendChild(opt);
    });
  } catch (_) {}
}

function connectWs() {
  const ws = new WebSocket(WS_URL);
  ws.onopen = () => connLed.classList.add("online");
  ws.onmessage = async (ev) => {
    try {
      const m = JSON.parse(ev.data);
      if (m.type === "init") {
        applyDuckState(m.ducking);
        if (m.hotkeys) renderHotkeys(m.hotkeys);
        if (m.wakeword) applyWakeState(m.wakeword);
      } else if (m.type === "duck") {
        applyDuckState(m.state);
      } else if (m.type === "wakeword_state") {
        applyWakeState(m.state);
      } else if (m.type === "wakeword") {
        await window.ambiance.bringToFront();
        keysOverlay.classList.add("hidden");
        cmdInput.focus();
        cmdInput.select();
        toast(`Heard "${m.phrase || "Hey DJ"}" — listening...`);
      } else if (m.type === "voice") {
        handleVoiceEvent(m);
      } else if (m.type === "generate") {
        if (m.client_id && m.client_id !== "desktop") return;
        if (m.status === "station_started") {
          aiRadioActive = true;
          aiRadioEpoch = m.epoch || aiRadioEpoch;
          aiRadioTitle = m.title || "AI Radio";
          syncRiffButton();
          sessionLabelEl.textContent = m.after_current ? `NEXT: ${aiRadioTitle.toUpperCase()}` : `AI: ${aiRadioTitle.toUpperCase()}`;
          toast(
            m.waiting_gpu
              ? `⚡ Switching AI Radio → ${aiRadioTitle} (finishing current GPU pass)...`
              : m.after_current
                ? `⚡ Riffing up next: ${aiRadioTitle} (generating while this track plays)...`
                : `⚡ AI Radio ON: ${aiRadioTitle} — generating fast opener...`
          );
        } else if (m.status === "generating") {
          if (m.epoch && aiRadioEpoch && m.epoch !== aiRadioEpoch) return;
          toast(`⚡ AI Radio: generating ${m.title || aiRadioTitle} #${m.track_num || 1} (${m.elapsed_sec || 0}s)...`);
        } else if (m.status === "ready" && m.track) {
          if (m.epoch && aiRadioEpoch && m.epoch !== aiRadioEpoch) return;
          if (m.after_current && currentTrack && !audio.paused) {
            // Keep current song playing undisturbed; queue riff right after it!
            const insertAt = currentIdx >= 0 ? currentIdx + 1 : queue.length;
            queue = queue.slice(0, insertAt);
            queue.push(m.track);
            renderPlaylist();
            toast(`⚡ Riff ready up next: ${m.track.title} (starts after this track — or hit ▶|)`);
          } else if (m.auto_play) {
            queue = [m.track];
            currentIdx = -1;
            waitingForAiTrack = false;
            await playTrack(m.track, 0);
            toast(`⚡ AI Radio ON: ${m.track.title} — next track pre-generating in background!`);
          } else {
            queue.push(m.track);
            renderPlaylist();
            if (waitingForAiTrack || (audio.paused && !currentTrack)) {
              waitingForAiTrack = false;
              await playTrack(m.track, queue.length - 1);
            } else {
              toast(`⚡ Queued next AI track: ${m.track.title} (ready)`);
            }
          }
        } else if (m.status === "stopped") {
          aiRadioActive = false;
          waitingForAiTrack = false;
          syncRiffButton();
        } else if (m.status === "error") {
          aiRadioActive = false;
          waitingForAiTrack = false;
          syncRiffButton();
          toast(`AI Gen error: ${m.error || "failed"}`);
        }
      } else if (m.type === "hotkey") {
        if (m.action === "command") {
          await window.ambiance.bringToFront();
          keysOverlay.classList.add("hidden");
          cmdInput.focus();
          cmdInput.select();
          triggerVoiceListen();
        } else if (m.action === "nope") {
          handleNope(false);
        } else if (m.action === "play_pause") {
          togglePlayPause();
        } else if (m.action === "toggle_duck") {
          toggleDuck();
        }
      } else if (m.type === "hotkey_capture") {
        if (m.status === "waiting") {
          renderHotkeys({ ...hotkeyState, capturing: m.action });
        } else if (m.status === "bound") {
          renderHotkeys({ ...hotkeyState, capturing: null, bindings: m.bindings });
          toast(`Bound ${m.action} → ${m.binding.label} (saved!)`);
        } else if (m.status === "cancelled") {
          renderHotkeys({ ...hotkeyState, capturing: null });
          toast("Key capture cancelled.");
        } else if (m.status === "cleared") {
          renderHotkeys({ ...hotkeyState, capturing: null, bindings: m.bindings });
        }
      } else if (m.type === "mode") {
        vibeMode = m.mode;
        modeBtn.textContent = vibeMode.toUpperCase();
      } else if (m.type === "remote") {
        if (m.action === "play_pause") togglePlayPause();
        else if (m.action === "nope") handleNope(false);
        else if (m.action === "star") handleStar();
        else if (m.action === "toggle_duck") toggleDuck();
        else if (m.action === "cycle_mode") cycleMode();
        else if (m.action === "stop_ai") {
          aiRadioActive = false;
          waitingForAiTrack = false;
          syncRiffButton();
          await apiJson("/api/generate/stop", { method: "POST" }).catch(() => {});
          sessionLabelEl.textContent = "";
          toast("Stopped AI Radio (remote).");
        } else if (m.action === "command" && m.payload && m.payload.text) {
          cmdInput.value = m.payload.text;
          runDjCommand(m.payload.text);
        }
      }
    } catch (_) {}
  };
  ws.onclose = () => {
    connLed.classList.remove("online");
    setTimeout(connectWs, 2000);
  };
}

// 20-bar Winamp spectrum analyzer with falling peak caps (runs only while playing & visible, ~25 FPS)
let specRafId = null;
let lastSpecTs = 0;

function clearSpectrum() {
  specCtx.fillStyle = "#040906";
  specCtx.fillRect(0, 0, specCanvas.width, specCanvas.height);
}

function stopSpectrum() {
  if (specRafId !== null) {
    cancelAnimationFrame(specRafId);
    specRafId = null;
  }
}

function startSpectrum() {
  if (specRafId !== null || document.hidden) return;
  lastSpecTs = 0;
  specRafId = requestAnimationFrame(drawSpectrumFrame);
}

function drawSpectrumFrame(ts) {
  specRafId = null;
  if (document.hidden) return;

  if (ts - lastSpecTs >= 40) {
    lastSpecTs = ts;
    const w = specCanvas.width;
    const h = specCanvas.height;
    specCtx.fillStyle = "#040906";
    specCtx.fillRect(0, 0, w, h);

    const bars = 20;
    const bw = 4;
    const gap = 2;
    let anyActive = false;
    if (analyser && !audio.paused) {
      analyser.getByteFrequencyData(freqData);
    }
    for (let i = 0; i < bars; i++) {
      const raw = analyser && !audio.paused ? freqData[Math.min(freqData.length - 1, Math.floor(i * 1.3))] / 255 : 0;
      const bh = Math.round(raw * (h - 2));
      if (raw > peaks[i]) peaks[i] = raw;
      else peaks[i] = Math.max(0, peaks[i] - 0.03);
      if (peaks[i] > 0.04) anyActive = true;

      const x = i * (bw + gap);
      for (let y = 0; y < bh; y += 3) {
        const ratio = y / h;
        specCtx.fillStyle = ratio > 0.75 ? "#ff4455" : ratio > 0.48 ? "#ffd44d" : "#00ff66";
        specCtx.fillRect(x, h - y - 2, bw, 2);
      }
      const py = h - Math.round(peaks[i] * (h - 2)) - 2;
      if (peaks[i] > 0.04) {
        specCtx.fillStyle = "#d9ffe8";
        specCtx.fillRect(x, Math.max(0, py), bw, 1);
      }
    }

    if (audio.paused && !anyActive) {
      clearSpectrum();
      return;
    }
  }

  specRafId = requestAnimationFrame(drawSpectrumFrame);
}

let lastDesktopPosSyncAt = 0;

function updateDesktopPositionState(force = false) {
  if (!("mediaSession" in navigator) || typeof navigator.mediaSession.setPositionState !== "function" || !currentTrack) return;
  const now = Date.now();
  if (!force && (now - lastDesktopPosSyncAt) < 5000) return;
  const dur = (isFinite(audio.duration) && audio.duration > 0)
    ? audio.duration
    : (isFinite(currentTrack.duration_sec) && currentTrack.duration_sec > 0 ? Number(currentTrack.duration_sec) : 0);
  if (!(dur > 0)) return;
  const pos = Math.max(0, Math.min(dur, isFinite(audio.currentTime) ? audio.currentTime : 0));
  const rate = (isFinite(audio.playbackRate) && audio.playbackRate > 0) ? audio.playbackRate : 1.0;
  try {
    navigator.mediaSession.setPositionState({ duration: dur, playbackRate: rate, position: pos });
    lastDesktopPosSyncAt = now;
  } catch (_) {}
}

function updateDesktopMediaSession(track) {
  if (!("mediaSession" in navigator) || !track) return;
  const artwork = (!track.is_generated && !track.is_favorite && track.id != null)
    ? [
        { src: `${API}/api/artwork/${encodeURIComponent(track.id)}`, sizes: "512x512" },
        { src: `${API}/icons/icon-512.png`, sizes: "512x512", type: "image/png" },
      ]
    : [{ src: `${API}/icons/icon-512.png`, sizes: "512x512", type: "image/png" }];
  try {
    navigator.mediaSession.metadata = new MediaMetadata({
      title: track.title || "Untitled",
      artist: track.artist || "NeedleDrop",
      album: track.album || (track.is_generated ? "NeedleDrop AI" : "NeedleDrop"),
      artwork,
    });
    navigator.mediaSession.playbackState = audio.paused ? "paused" : "playing";
  } catch (_) {}
  updateDesktopPositionState(true);
}

if ("mediaSession" in navigator) {
  const safeSet = (name, fn) => {
    try { navigator.mediaSession.setActionHandler(name, fn); } catch (_) {}
  };
  safeSet("play", () => {
    if (!currentTrack) ensureQueueAndPlay();
    else { ensureAudioGraph(); audio.play().catch(() => {}); }
  });
  safeSet("pause", () => audio.pause());
  safeSet("stop", () => {
    audio.pause();
    audio.currentTime = 0;
    clockEl.textContent = "00:00";
    updateDesktopMediaSession(currentTrack);
  });
  safeSet("nexttrack", () => playNext(false));
  safeSet("previoustrack", () => playPrev());
  safeSet("seekto", (details) => {
    if (!details || !isFinite(details.seekTime) || !isFinite(audio.duration) || audio.duration <= 0) return;
    audio.currentTime = Math.max(0, Math.min(audio.duration, details.seekTime));
    updateDesktopPositionState(true);
  });
}

audio.addEventListener("play", () => {
  startSpectrum();
  updateDesktopMediaSession(currentTrack);
});
audio.addEventListener("playing", () => updateDesktopMediaSession(currentTrack));
audio.addEventListener("pause", () => updateDesktopMediaSession(currentTrack));
audio.addEventListener("loadedmetadata", () => updateDesktopPositionState(true));
audio.addEventListener("durationchange", () => updateDesktopPositionState(true));
audio.addEventListener("seeked", () => updateDesktopPositionState(true));
audio.addEventListener("ratechange", () => updateDesktopPositionState(true));
audio.addEventListener("timeupdate", () => updateDesktopPositionState(false));
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopSpectrum();
  else if (!audio.paused) startSpectrum();
});

// Wire DOM controls
document.getElementById("playBtn").onclick = () => {
  if (!currentTrack) ensureQueueAndPlay();
  else {
    ensureAudioGraph();
    audio.play().catch(() => {});
  }
};
document.getElementById("pauseBtn").onclick = () => audio.pause();
document.getElementById("stopBtn").onclick = () => {
  audio.pause();
  audio.currentTime = 0;
  clockEl.textContent = "00:00";
};
document.getElementById("prevBtn").onclick = playPrev;
document.getElementById("nextBtn").onclick = () => playNext(false);
document.getElementById("nopeBtn").onclick = () => handleNope(false);
document.getElementById("banBtn").onclick = () => handleNope(true);
document.getElementById("starBtn").onclick = handleStar;
async function exitAiRadio() {
  aiRadioActive = false;
  waitingForAiTrack = false;
  syncRiffButton();
  await apiJson("/api/generate/stop?client_id=desktop", { method: "POST" }).catch(() => {});
  const wasPlayingAi = Boolean(currentTrack && currentTrack.is_generated && !currentTrack.is_favorite);
  queue = queue.filter((t) => !(t && t.is_generated && !t.is_favorite));
  if (wasPlayingAi) {
    currentIdx = -1;
    sessionLabelEl.textContent = "";
    if (queue.length > 0) {
      await playTrack(queue[0], 0);
    } else {
      await refreshQueue();
      if (queue.length > 0) await playTrack(queue[0], 0);
    }
    toast("Exited AI Radio — back to your library.");
  } else {
    renderPlaylist();
    sessionLabelEl.textContent = "";
    toast("Stopped AI Radio & cleared queued AI tracks.");
  }
}

if (riffBtn) {
  riffBtn.onclick = async () => {
    if (aiRadioActive || (currentTrack && currentTrack.is_generated && !currentTrack.is_favorite)) {
      await exitAiRadio();
    } else if (currentTrack) {
      runDjCommand("riff on this track");
    } else {
      toast("Play a track first to riff on it, or say a vibe!");
    }
  };
}
if (tabQueueBtn) tabQueueBtn.onclick = () => setDrawerTab("queue");
if (tabFavsBtn) tabFavsBtn.onclick = () => setDrawerTab("favs");
modeBtn.onclick = cycleMode;
duckToggleBtn.onclick = toggleDuck;
if (wakeToggleBtn) wakeToggleBtn.onclick = toggleWake;
document.getElementById("refreshQueueBtn").onclick = () => {
  if (drawerTab === "favs") loadFavorites();
  else refreshQueue();
};

document.getElementById("shadePlayBtn").onclick = togglePlayPause;
document.getElementById("shadeNextBtn").onclick = () => playNext(false);
document.getElementById("shadeNopeBtn").onclick = () => handleNope(false);

document.getElementById("keysBtn").onclick = () => {
  if (keysOverlay.classList.contains("hidden")) openKeysOverlay();
  else closeKeysOverlay();
};
document.getElementById("keysCloseBtn").onclick = closeKeysOverlay;
document.getElementById("keysDoneBtn").onclick = closeKeysOverlay;
document.getElementById("keysCancelBtn").onclick = async () => {
  try {
    const st = await apiJson("/api/hotkeys/cancel", { method: "POST" });
    renderHotkeys(st);
  } catch (_) {}
};
document.getElementById("openKeysFromSettings").onclick = openKeysOverlay;
async function refreshPairQr() {
  if (!phoneQrEl) return;
  phoneQrEl.textContent = "Generating...";
  lastPairUrl = "";
  try {
    const data = await apiJson("/api/auth/pair-code", { method: "POST" });
    if (data.svg) phoneQrEl.innerHTML = data.svg;
    if (data.display_url && phoneUrlEl) phoneUrlEl.textContent = data.display_url;
    if (data.url) lastPairUrl = data.url;
  } catch (e) {
    phoneQrEl.textContent = "QR error";
  }
}

document.getElementById("phoneBtn").onclick = () => {
  const opening = phonePopover.classList.contains("hidden");
  phonePopover.classList.toggle("hidden");
  if (opening) refreshPairQr();
};
if (phoneCloseBtn) phoneCloseBtn.onclick = () => phonePopover.classList.add("hidden");
if (phoneNewQrBtn) phoneNewQrBtn.onclick = refreshPairQr;
if (phoneCopyBtn) {
  phoneCopyBtn.onclick = async () => {
    if (!lastPairUrl) return;
    try {
      await navigator.clipboard.writeText(lastPairUrl);
      phoneCopyBtn.textContent = "COPIED!";
      setTimeout(() => { phoneCopyBtn.textContent = "COPY LINK"; }, 1500);
    } catch (_) {
      toast("Copy failed — use http://127.0.0.1:8787/pair");
    }
  };
}
document.getElementById("plBtn").onclick = () => {
  if (shade) return;
  expanded = !expanded;
  document.body.className = expanded ? "mode-expanded" : "mode-normal";
  document.getElementById("plBtn").classList.toggle("active", expanded);
  window.ambiance.setMode(expanded ? "expanded" : "normal");
};
document.getElementById("shadeBtn").onclick = () => {
  shade = !shade;
  if (shade) {
    document.body.className = "mode-shade";
    window.ambiance.setMode("shade");
  } else {
    document.body.className = expanded ? "mode-expanded" : "mode-normal";
    window.ambiance.setMode(expanded ? "expanded" : "normal");
  }
};
document.getElementById("pinBtn").onclick = async () => {
  const pinned = await window.ambiance.togglePin();
  document.getElementById("pinBtn").classList.toggle("active", pinned);
};
document.getElementById("minBtn").onclick = () => window.ambiance.minimize();
document.getElementById("closeBtn").onclick = () => window.ambiance.close();

micBtn.onclick = triggerVoiceListen;
if (micSelect) {
  micSelect.onchange = async () => {
    const val = micSelect.value === "" ? null : parseInt(micSelect.value, 10);
    await apiJson("/api/voice/config", {
      method: "POST",
      body: JSON.stringify({ device_index: val }),
    }).catch(() => {});
    toast(val == null ? "Mic → Windows Default" : `Mic switched to device #${val}`);
  };
}
cmdInput.addEventListener("input", () => {
  if (isVoiceListening) {
    apiJson("/api/voice/cancel", { method: "POST" }).catch(() => {});
  }
});

document.getElementById("cmdForm").onsubmit = (ev) => {
  ev.preventDefault();
  const val = cmdInput.value;
  cmdInput.value = "";
  runDjCommand(val);
};

document.getElementById("saveSettingsBtn").onclick = async () => {
  const delay = parseFloat(document.getElementById("duckDelay").value) || 2.5;
  await apiJson("/api/ducking/config", {
    method: "POST",
    body: JSON.stringify({ resume_delay_sec: delay }),
  }).catch(() => {});
  toast(`Applied auto-duck resume delay = ${delay}s`);
};

volBar.oninput = () => {
  userVolume = parseFloat(volBar.value);
  if (audioCtx && gainNode && !isDucked) {
    gainNode.gain.setValueAtTime(userVolume, audioCtx.currentTime);
  }
};
seekBar.oninput = () => {
  if (audio.duration) {
    audio.currentTime = (parseFloat(seekBar.value) / 100) * audio.duration;
  }
};

audio.ontimeupdate = () => {
  clockEl.textContent = fmtTime(audio.currentTime);
  if (audio.duration) {
    seekBar.value = (audio.currentTime / audio.duration) * 100;
  }
};
audio.onended = () => playNext(true);
audio.onerror = () => {
  if (currentTrack) {
    toast(`Decode error on ${currentTrack.ext} — skipping...`);
    setTimeout(() => playNext(false), 600);
  }
};

// IPC hooks from Electron main
window.ambiance.on("cmd:focus-command", () => {
  cmdInput.focus();
  cmdInput.select();
});
window.ambiance.on("cmd:nope", () => handleNope(false));
window.ambiance.on("cmd:play-pause", togglePlayPause);
window.ambiance.on("cmd:toggle-duck", toggleDuck);
window.ambiance.on("cmd:open-keys", openKeysOverlay);
window.ambiance.on("window:mode-changed", (mode) => {
  shade = mode === "shade";
  expanded = mode === "expanded";
  document.body.className = `mode-${mode}`;
  document.getElementById("plBtn").classList.toggle("active", expanded);
});

// Boot
(async function boot() {
  try {
    const pids = await window.ambiance.getPids();
    await apiJson("/api/ducking/config", {
      method: "POST",
      body: JSON.stringify({ ignore_pids: pids }),
    });
  } catch (_) {}
  await pollStatus();
  await loadMicDevices();
  await refreshQueue();
  await loadFavorites();
  connectWs();
  try {
    if (await window.ambiance.shouldOpenKeys()) openKeysOverlay();
  } catch (_) {}
  setInterval(() => {
    if (!document.hidden) pollStatus();
  }, 30000);
  clearSpectrum();
  if (!audio.paused) startSpectrum();
})();
