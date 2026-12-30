/* ════════════════════════════════════════════
   IBVAP Command Center — Frontend Application
   Preserves all existing backend API integrations
   ════════════════════════════════════════════ */

const API = window.location.origin;

// ── State ──
let cameras = [];
let cameraCatalog = [];
let events = [];
let selectedCamera = null;
let audio = null;
let editingCameraId = null;
let zoneConfig = null;
let zonePoints = [];
let zoneImage = null;
let c2Status = { enabled: false, operational: false };
let systemHealth = {};

// ── DOM refs ──
const $ = id => document.getElementById(id);
const grid = $('cameraGrid');
const eventsList = $('eventsList');
const drawer = $('eventDrawer');
const feedSelect = $('gridLayout');
let lastSmartFocusAt = 0;
let clipPollGeneration = 0;
let wsConnected = false;
let wsRetryAttempt = 0;
function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[character]));
}

function showToast(message, type = 'info') {
  let host = document.getElementById('toastContainer');
  if (!host) {
    host = document.createElement('div');
    host.id = 'toastContainer';
    host.className = 'toast-container';
    document.body.appendChild(host);
  }
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.textContent = String(message ?? '');
  host.appendChild(el);
  setTimeout(() => { el.classList.add('toast-hide'); setTimeout(() => el.remove(), 300); }, 4000);
}

function isNewStatus(status) {
  const s = String(status || '').toUpperCase();
  return s === 'NEW' || s === 'UNREVIEWED';
}

function updateAlertIndicators() {
  $('eventCount').textContent = events.length;
  const newCount = events.filter(x => isNewStatus(x.status)).length;
  $('alertCountInd').textContent = newCount;
  const alertDot = $('indAlerts')?.querySelector('.dot');
  if (alertDot) alertDot.className = `dot ${newCount > 0 ? 'dot-red' : 'dot-green'}`;
}

async function requestJson(path, options = {}) {
  const response = await fetch(`${API}${path}`, { ...options, signal: AbortSignal.timeout(20000) });
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail || `Request failed (${response.status})`);
  return result;
}

// ════════════════ PAGE ROUTING ════════════════

function navigateTo(page) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));
  const pageEl = $(`page-${page}`);
  const navEl = document.querySelector(`[data-page="${page}"]`);
  if (pageEl) pageEl.classList.add('active');
  if (navEl) navEl.classList.add('active');

  // Load page-specific data
  if (page === 'incidents') renderIncidents();
  if (page === 'cameras') renderCamerasPage();
  if (page === 'health') renderHealthPage();
  if (page === 'watchlist') loadWatchlist();
  if (page === 'rules') renderRulesPage();
  if (page === 'hub') renderAiHubPage();
  if (page === 'search') renderSearchPage();
}

document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', e => {
    e.preventDefault();
    navigateTo(item.dataset.page);
  });
});

// Sidebar toggle (supports both desktop collapse and mobile slide-out drawer)
$('sidebarToggle').onclick = () => {
  if (window.innerWidth <= 800) {
    $('sidebar').classList.toggle('mobile-open');
  } else {
    $('sidebar').classList.toggle('collapsed');
  }
};
document.querySelectorAll('.nav-item').forEach(item => {
  item.addEventListener('click', () => {
    if (window.innerWidth <= 800) $('sidebar').classList.remove('mobile-open');
  });
});

// Grid layout
$('gridLayout').onchange = () => {
  grid.className = `camera-grid grid-${$('gridLayout').value}`;
};

// Tab switching
document.querySelectorAll('.tab').forEach(tab => {
  tab.onclick = () => {
    const parent = tab.closest('.page');
    parent.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    parent.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));
    tab.classList.add('active');
    const target = $(`tab-${tab.dataset.tab}`);
    if (target) target.classList.add('active');
  };
});

// ════════════════ CAMERA LOADING ════════════════

async function loadCameras() {
  try {
    const [activeResponse, catalogResponse] = await Promise.all([
      fetch(`${API}/cameras`), fetch(`${API}/camera-catalog`)
    ]);
    cameras = await activeResponse.json();
    const savedCameras = await catalogResponse.json();
    const activeById = Object.fromEntries(cameras.map(camera => [camera.camera_id, camera]));
    cameraCatalog = savedCameras.map(saved => ({
      ...saved, ...(activeById[saved.camera_id] || {}), saved: true,
      status: activeById[saved.camera_id]?.status || 'saved',
      ai_active: !!activeById[saved.camera_id]?.ai_active,
      preview_only: !!activeById[saved.camera_id]?.preview_only,
    }));
  } catch { return; }

  if (!selectedCamera && cameras.length) selectedCamera = cameras[0].camera_id;

  // Update top bar indicator
  const online = cameras.filter(c => c.status === 'running').length;
  $('cameraCountInd').textContent = `${online}/${cameras.length}`;
  const indCam = $('indCameras');
  indCam.querySelector('.dot').className = `dot ${cameras.length && online === cameras.length ? 'dot-green' : (online > 0 ? 'dot-amber' : 'dot-red')}`;

  // Patch camera grid in-place to preserve live MJPEG streams and Smart Focus order
  const desiredIds = new Set(cameras.map(c => c.camera_id));
  grid.querySelectorAll('.camera-tile').forEach(tile => {
    if (!desiredIds.has(tile.dataset.camera)) tile.remove();
  });

  cameras.forEach(c => {
    const isRunning = c.status === 'running';
    const statusClass = isRunning ? 'online' : (c.preview_only ? 'preview' : 'offline');
    const statusLabel = isRunning ? (c.ai_active ? 'AI ACTIVE' : 'PREVIEW') : String(c.status || 'OFFLINE').toUpperCase();
    let tile = Array.from(grid.querySelectorAll('.camera-tile')).find(el => el.dataset.camera === c.camera_id);
    if (!tile) {
      tile = document.createElement('button');
      tile.className = 'camera-tile';
      tile.dataset.camera = c.camera_id;
      tile.innerHTML = `
        <div class="tile-header">
          <span class="cam-name"></span>
          <span class="cam-status"></span>
        </div>
        <img class="tile-video" src="/live/mjpeg/${encodeURIComponent(c.camera_id)}" alt="${escapeHtml(c.camera_id)}" loading="lazy">
        <div class="tile-footer">
          <span class="tile-meta"></span>
          <span class="ai-fps" id="metric-${escapeHtml(c.camera_id)}">— FPS</span>
        </div>`;
      tile.onclick = () => focusCamera(c.camera_id);
      grid.appendChild(tile);
    }
    tile.classList.toggle('focused', c.camera_id === selectedCamera);
    const nameEl = tile.querySelector('.cam-name');
    if (nameEl) nameEl.textContent = c.name || c.camera_id;
    const statusEl = tile.querySelector('.cam-status');
    if (statusEl) {
      statusEl.className = `cam-status ${statusClass}`;
      statusEl.textContent = statusLabel;
    }
    const metaEl = tile.querySelector('.tile-meta');
    if (metaEl) metaEl.textContent = `${c.resolution || '—'} · ${c.source_type || 'unknown'}`;
  });

  // Populate incident filter
  const filterCam = $('filterCamera');
  if (filterCam) {
    const current = filterCam.value;
    filterCam.innerHTML = '<option value="">All Cameras</option>' +
      cameraCatalog.map(c => `<option value="${escapeHtml(c.camera_id)}">${escapeHtml(c.name || c.camera_id)}</option>`).join('');
    filterCam.value = current;
  }
}

function focusCamera(id) {
  selectedCamera = id;
  document.querySelectorAll('.camera-tile').forEach(t =>
    t.classList.toggle('focused', t.dataset.camera === id)
  );
}

function eventPriorityScore(event) {
  const severity = { CRITICAL: 100, HIGH: 75, MEDIUM: 45, LOW: 20, INFO: 0 }[String(event.severity).toUpperCase()] || 0;
  const confidence = Number(event.metadata?.detection_confidence ?? event.confidence ?? 0) * 20;
  const correlation = Math.min(20, Number(event.metadata?.correlated_event_count || 1) * 5);
  return severity + Number(event.score || 0) * 0.35 + confidence + correlation;
}

function applySmartFocus(event) {
  if (!$('smartFocusEnabled')?.checked || eventPriorityScore(event) < 105) return;
  const now = Date.now();
  if (now - lastSmartFocusAt < 1500) return;
  lastSmartFocusAt = now;
  focusCamera(event.camera_id);
  const tile = document.querySelector(`[data-camera="${event.camera_id}"]`);
  if (tile) {
    tile.parentElement?.prepend(tile);
    tile.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }
  const reasons = event.metadata?.priority_reasons || [];
  const reason = reasons[0] || event.explanation;
  const banner = $('smartFocusReason');
  banner.hidden = false;
  banner.textContent = `SMART FOCUS · ${event.camera_id}: ${reason}`;
  setTimeout(() => { if (banner.textContent.includes(event.camera_id)) banner.hidden = true; }, 12000);
}

// ════════════════ STATUS POLLING ════════════════

async function pollStatus() {
  if (!cameras.length) return;
  try {
    const [healthArr, sys] = await Promise.all([
      fetch(`${API}/health/cameras`).then(r => r.json()),
      fetch(`${API}/health/system`).then(r => r.json()),
    ]);
    systemHealth = sys;
    const byId = Object.fromEntries(healthArr.map(h => [h.camera_id, h]));
    healthArr.forEach(h => {
      const detail = $(`diagnostic-${h.camera_id}`);
      if (!detail) return;
      const objects = Object.values(h.unattended_objects || {}).map(p => `${p.status}: ${p.elapsed_seconds}/${p.required_seconds}s`).join(', ');
      detail.textContent = h.last_error || `Faces: ${h.visible_face_count ?? 0} | Crowd surge: ${h.crowd_surge_status || 'disabled'}${objects ? ' | Bag: ' + objects : ''}`;
    });

    // Per-camera metrics
    let totalFps = 0;
    cameras.forEach(c => {
      const h = byId[c.camera_id] || {};
      const el = $(`metric-${c.camera_id}`);
      if (el) {
        const aiFps = h.ai_fps ?? 0;
        const dispFps = h.display_fps ?? 0;
        el.textContent = `${dispFps} / ${aiFps} AI FPS`;
        totalFps += dispFps;
      }
    });

    // Footer bar
    $('footCpu').textContent = `CPU ${sys.cpu_percent ?? '—'}%`;
    $('footRam').textContent = `RAM ${sys.ram_mb ?? '—'} MB`;
    $('footGpu').textContent = `GPU ${sys.gpu_utilization_percent ?? '—'}% · ${sys.gpu_memory_used_mb ?? '—'}/${sys.gpu_total_mb ?? '—'} MB`;
    $('footFps').textContent = `FPS ${totalFps.toFixed(0)}`;
    $('footCameras').textContent = `${sys.online_cameras ?? 0}/${sys.camera_count ?? 0} cams`;
    $('footEvents').textContent = `${sys.event_count ?? 0} events`;

  } catch (e) { console.warn('Status poll error', e); }
}

// ════════════════ C2 STATUS ════════════════

async function pollC2() {
  try {
    const r = await fetch(`${API}/health/c2`);
    c2Status = await r.json();
    const ind = $('indC2');
    const dot = ind.querySelector('.dot');
    const txt = $('c2StatusText');
    if (c2Status.operational) {
      dot.className = 'dot dot-green';
      txt.textContent = 'CONNECTED';
    } else if (c2Status.enabled) {
      dot.className = 'dot dot-red';
      txt.textContent = 'OFFLINE';
    } else {
      dot.className = 'dot dot-muted';
      txt.textContent = 'DISABLED';
    }
    // Footer
    const pending = c2Status.outbox?.pending ?? 0;
    $('footC2').textContent = c2Status.operational
      ? `C2 ● SYNCED` : (c2Status.enabled ? `C2 ✕ OFFLINE (${pending} pending)` : 'C2 DISABLED');
    $('footC2').style.color = c2Status.operational ? 'var(--green)' : (c2Status.enabled ? 'var(--red)' : '');
  } catch { }
}

// ════════════════ AUDIT STATUS ════════════════

async function pollAudit() {
  try {
    const result = await (await fetch(`${API}/audit/verify`)).json();
    const ind = $('indAudit');
    const dot = ind.querySelector('.dot');
    dot.className = `dot ${result.valid ? 'dot-green' : 'dot-red'}`;
  } catch { }
}

// ════════════════ EVENTS ════════════════

function addEvent(e, fresh = true) {
  if (events.some(x => x.event_id === e.event_id)) return;
  events.unshift(e);
  if (events.length > 200) events = events.slice(0, 200);

  updateAlertIndicators();

  eventsList.querySelector('.empty-state')?.remove();

  const sev = String(e.severity).toLowerCase();
  const card = document.createElement('div');
  card.className = `event-card sev-${escapeHtml(sev)}`;
  card.dataset.eventId = e.event_id;

  const statusClass = e.status === 'NEW' ? 'status-new' :
    (e.status === 'ACKNOWLEDGED' ? 'status-acknowledged' : 'status-resolved');

  card.innerHTML = `
    <div class="event-severity">${escapeHtml(e.severity)}</div>
    <div class="event-title">${escapeHtml(e.explanation)}</div>
    <div class="event-meta">
      <span class="cam-tag">${escapeHtml(e.camera_id)}</span>
      <span>${new Date(e.timestamp_utc).toLocaleTimeString()}</span>
      <span class="event-status-badge ${statusClass}">${escapeHtml(e.status)}</span>
    </div>`;

  card.onclick = () => openDrawer(e);
  eventsList.prepend(card);

  if (fresh) {
    playTone(sev);
    flashCamera(e.camera_id);
    applySmartFocus(e);
  }

  while (eventsList.children.length > 60) eventsList.lastChild.remove();
}

function flashCamera(cameraId) {
  const tile = Array.from(document.querySelectorAll('.camera-tile')).find(el => el.dataset.camera === cameraId);
  if (!tile) return;
  tile.classList.add('alert-flash');
  setTimeout(() => tile.classList.remove('alert-flash'), 2500);
}

// ════════════════ EVENT DRAWER ════════════════

function openDrawer(e) {
  delete drawer.dataset.incidentId;
  delete drawer.dataset.incidentEventIds;
  const sev = String(e.severity).toLowerCase();
  $('drawerTitle').textContent = e.explanation;

  const snapshot = e.snapshot_path || (e.evidence_path ? `${e.evidence_path}/snapshot.jpg` : null);
  const clip = e.clip_path || (e.evidence_path ? `${e.evidence_path}/incident.mp4` : null);

  const sevColors = { critical: 'var(--red)', high: 'var(--red)', medium: 'var(--amber)', warning: 'var(--amber)', low: 'var(--blue)', info: 'var(--text-3)' };
  const metadata = e.metadata || {};
  const priorityReasons = metadata.priority_reasons || [];
  const signals = metadata.contributing_signals || [e.event_type];
  const cues = metadata.cues || {};
  const bbox = metadata.track_context?.bbox;
  const safeId = escapeHtml(e.event_id);

  $('drawerBody').innerHTML = `
    <div class="detail-row"><span class="label">Severity</span><span class="value" style="color:${sevColors[sev] || 'var(--text)'}">${escapeHtml(e.severity)} · score ${escapeHtml(e.score ?? '—')}</span></div>
    <div class="detail-row"><span class="label">Event Type</span><span class="value">${escapeHtml(e.event_type || '—')}</span></div>
    <div class="detail-row"><span class="label">Camera</span><span class="value">${escapeHtml(e.camera_id)}</span></div>
    <div class="detail-row"><span class="label">Timestamp</span><span class="value">${new Date(e.timestamp_utc).toLocaleString()}</span></div>
    <div class="detail-row"><span class="label">Track ID</span><span class="value">${escapeHtml(e.track_id ?? '—')}</span></div>
    <div class="detail-row"><span class="label">Object Type</span><span class="value">${escapeHtml(e.object_type || '—')}</span></div>
    <div class="detail-row"><span class="label">Zone</span><span class="value">${escapeHtml(e.zone_id || '—')}</span></div>
    <div class="detail-row"><span class="label">Status</span><span class="value">${escapeHtml(e.status)}</span></div>
    ${metadata.incident_id ? `<div class="detail-row"><span class="label">Incident</span><span class="value">${escapeHtml(metadata.incident_id)} · ${escapeHtml(metadata.correlated_event_count || 1)} signal(s)</span></div>` : ''}
    ${bbox ? `<div class="detail-row"><span class="label">Evidence box</span><span class="value">x1 ${escapeHtml(bbox[0])}, y1 ${escapeHtml(bbox[1])}, x2 ${escapeHtml(bbox[2])}, y2 ${escapeHtml(bbox[3])}</span></div>` : ''}
    ${priorityReasons.length ? `<div class="evidence-annotation"><strong>Why this was prioritized</strong><ul>${priorityReasons.map(reason => `<li>${escapeHtml(reason)}</li>`).join('')}</ul></div>` : ''}
    ${signals.length ? `<div class="evidence-annotation"><strong>Incident timeline signals</strong><div>${signals.map((signal, index) => `<span class="cam-tag">${index + 1}. ${escapeHtml(signal)}</span>`).join(' ')}</div></div>` : ''}
    ${Object.keys(cues).length ? `<div class="evidence-annotation"><strong>Observed cues</strong><div>${Object.entries(cues).map(([key, value]) => `${escapeHtml(key.replaceAll('_', ' '))}: ${escapeHtml(value ?? '—')}`).join(' · ')}</div></div>` : ''}
    ${metadata.claim_limit ? `<p class="camera-ai-notice">Limit: ${escapeHtml(metadata.claim_limit)}</p>` : ''}
    ${snapshot ? `<img class="evidence-img" src="${escapeHtml(snapshot)}" alt="Evidence snapshot" onerror="this.style.display='none'">` : ''}
    ${clip ? `<div id="evidenceClipArea" data-event-id="${safeId}"><small style="color:var(--text-3)">Encoding the post-event buffer…</small></div>` : ''}
    <label style="display:block;margin-top:12px;color:var(--text-3);font-size:12px">Operator note
      <textarea id="operatorNote" maxlength="1000" placeholder="Optional factual note">${escapeHtml(e.operator_note)}</textarea>
    </label>
    ${e.evidence_path ? `<button id="localSummaryBtn" class="btn btn-secondary btn-sm" onclick="requestLocalSummary('${safeId}')">Ask local vision for summary</button><p id="localSummary" style="color:var(--text-3);font-size:11px;margin-top:4px"></p>` : ''}
    <div class="drawer-actions">
      ${e.status === 'NEW' ? `<button class="btn btn-green" onclick="updateEventStatus('${safeId}','acknowledge')">Acknowledge</button>` : ''}
      ${e.status !== 'RESOLVED' ? `<button class="btn btn-primary" onclick="updateEventStatus('${safeId}','resolve')">Resolve</button>
      <button class="btn btn-muted btn-sm" onclick="updateEventStatus('${safeId}','false-positive')">False Positive</button>` : ''}
    </div>`;

  drawer.classList.add('open');
  if (clip) waitForEvidenceClip(e.event_id, clip);
}

async function waitForEvidenceClip(eventId, clipPath) {
  const generation = ++clipPollGeneration;
  for (let attempt = 0; attempt < 60; attempt += 1) {
    const area = $('evidenceClipArea');
    if (!area || area.dataset.eventId !== eventId || generation !== clipPollGeneration) return;
    try {
      const response = await fetch(`${API}/events/${encodeURIComponent(eventId)}/clip-status?t=${Date.now()}`);
      const result = await response.json();
      if (generation !== clipPollGeneration || $('evidenceClipArea') !== area) return;
      if (result.state === 'failed') {
        area.textContent = `Clip unavailable: ${result.error || 'encoding failed'}. Snapshot evidence is retained.`;
        return;
      }
      if (response.ok && result.ready) {
        area.innerHTML = `<video class="evidence-video" controls preload="metadata" src="${escapeHtml(clipPath)}?t=${Date.now()}"></video><small style="color:var(--green)">Evidence clip ready · ${(result.size_bytes / 1048576).toFixed(1)} MB</small>`;
        return;
      }
    } catch { }
    area.innerHTML = `<small style="color:var(--text-3)">Encoding evidence clip… ${attempt + 1}s</small>`;
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
  const area = $('evidenceClipArea');
  if (area?.dataset.eventId === eventId) area.innerHTML = '<small style="color:var(--amber)">Clip encoding did not finish. Snapshot evidence is still available.</small>';
}

function closeDrawer() { clipPollGeneration += 1; drawer.classList.remove('open'); }
$('drawerClose').onclick = closeDrawer;
drawer.querySelector('.drawer-overlay').onclick = closeDrawer;

async function updateEventStatus(id, action) {
  const note = $('operatorNote')?.value.trim() || null;
  const incidentId = drawer.dataset.incidentId;
  if (incidentId && ['acknowledge', 'resolve'].includes(action)) {
    try {
      const updated = await requestJson(`/incidents/${encodeURIComponent(incidentId)}/${action}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ operator_note: note })
      });
      events.forEach(event => { if (updated.event_ids.includes(event.event_id)) event.status = updated.status; });
      updateAlertIndicators();
      closeDrawer();
      await renderIncidents();
    } catch (error) { showToast(error.message, 'error'); }
    return;
  }
  if (incidentId && action === 'false-positive') {
    const linkedIds = (drawer.dataset.incidentEventIds || id).split(',').filter(Boolean);
    try {
      await Promise.all(linkedIds.map(eventId =>
        requestJson(`/events/${encodeURIComponent(eventId)}/false-positive`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ operator_note: note })
        })
      ));
      events.forEach(event => { if (linkedIds.includes(event.event_id)) event.status = 'RESOLVED'; });
      updateAlertIndicators();
      closeDrawer();
      await renderIncidents();
    } catch (error) { showToast(error.message, 'error'); }
    return;
  }
  try {
    const updated = await requestJson(`/events/${encodeURIComponent(id)}/${action}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ operator_note: note })
    });
    const ev = events.find(x => x.event_id === id);
    if (ev) Object.assign(ev, updated);
    const card = Array.from(document.querySelectorAll('.event-card')).find(el => el.dataset.eventId === id);
    if (card) {
      const badge = card.querySelector('.event-status-badge');
      if (badge) {
        badge.textContent = updated.status;
        badge.className = `event-status-badge ${updated.status === 'NEW' ? 'status-new' : (updated.status === 'ACKNOWLEDGED' ? 'status-acknowledged' : 'status-resolved')}`;
      }
    }
    updateAlertIndicators();
    closeDrawer();
  } catch (error) { showToast(`Could not update event: ${error.message}`, 'error'); }
}

async function requestLocalSummary(id) {
  const out = $('localSummary');
  const button = $('localSummaryBtn');
  if (!out || button?.disabled) return;
  if (button) button.disabled = true;
  const generation = clipPollGeneration;
  out.textContent = 'Analyzing incident with local vision…';
  try {
    let result = await requestJson(`/events/${encodeURIComponent(id)}/local-summary?background=true`, { method: 'POST' });
    const deadline = Date.now() + 120000;
    while (result.status === 'pending' && Date.now() < deadline) {
      if (!out.isConnected || generation !== clipPollGeneration) return;
      out.textContent = `Local vision is loading/analyzing; first use may take up to 90 seconds. Evidence summary: ${result.summary}`;
      await new Promise(resolve => setTimeout(resolve, 1200));
      if (!out.isConnected || generation !== clipPollGeneration) return;
      result = await requestJson(`/events/${encodeURIComponent(id)}/local-summary`);
    }
    if (!out.isConnected || generation !== clipPollGeneration) return;
    out.textContent = `${result.fallback ? 'Evidence summary (not an AI image description): ' : 'AI single-frame description — verify: '}${result.summary}${result.reason ? ` (${result.reason})` : ''}`;
  } catch (error) {
    out.textContent = `Could not load summary: ${error.message}`;
  } finally {
    if (button?.isConnected) button.disabled = false;
  }
}

// ════════════════ AUDIO ════════════════

$('soundEnable').onclick = async () => {
  const C = window.AudioContext || window.webkitAudioContext;
  if (!C) return;
  audio ||= new C();
  await audio.resume();
  $('soundEnable').textContent = '🔊';
  $('soundEnable').classList.add('enabled');
};

function playTone(severity) {
  if (severity === 'info' || !audio || audio.state !== 'running') return;
  const strong = ['critical', 'high'].includes(severity);
  const o = audio.createOscillator(), g = audio.createGain();
  o.frequency.value = strong ? 820 : 480;
  g.gain.setValueAtTime(strong ? 0.14 : 0.045, audio.currentTime);
  o.connect(g).connect(audio.destination);
  o.start();
  o.stop(audio.currentTime + (strong ? 0.65 : 0.16));
}

// ════════════════ HISTORY & WEBSOCKET ════════════════

async function loadHistory() {
  try {
    const evts = await (await fetch(`${API}/events?limit=40`)).json();
    evts.reverse().forEach(e => addEvent(e, false));
  } catch { }
}

function connectWebSocket() {
  const ws = new WebSocket(`${API.replace('http', 'ws')}/live/events`);
  ws.onopen = () => {
    wsConnected = true;
    wsRetryAttempt = 0;
    const ind = $('indWs');
    ind.querySelector('.dot').className = 'dot dot-green';
  };
  ws.onmessage = m => {
    try { addEvent(JSON.parse(m.data)); } catch { }
  };
  ws.onerror = () => {
    wsConnected = false;
    const ind = $('indWs');
    ind.querySelector('.dot').className = 'dot dot-red';
  };
  ws.onclose = () => {
    wsConnected = false;
    const ind = $('indWs');
    ind.querySelector('.dot').className = 'dot dot-red';
    const delay = Math.min(30000, 1000 * Math.pow(2, wsRetryAttempt++));
    setTimeout(connectWebSocket, delay);
  };
}

// ════════════════ INCIDENTS PAGE ════════════════

let lastFilteredIncidents = [];

async function renderIncidents() {
  const camFilter = $('filterCamera').value;
  const sevFilter = $('filterSeverity').value;
  const statusFilter = $('filterStatus').value;
  const searchQuery = ($('filterSearch')?.value || '').trim().toLowerCase();

  let filtered = [];
  try { filtered = await (await fetch(`${API}/incidents?limit=200`)).json(); }
  catch { filtered = events.map(e => ({ incident_id: e.metadata?.incident_id || e.event_id, camera_id: e.camera_id,
    last_seen: e.timestamp_utc, severity: e.severity, status: e.status, title: e.explanation,
    event_count: 1, event_ids: [e.event_id] })); }
  if (camFilter) filtered = filtered.filter(e => e.camera_id === camFilter);
  if (sevFilter) filtered = filtered.filter(e => String(e.severity).toLowerCase() === sevFilter);
  if (statusFilter) filtered = filtered.filter(e => e.status === statusFilter);
  if (searchQuery) {
    filtered = filtered.filter(e =>
      `${e.incident_id} ${e.camera_id} ${e.title} ${e.severity} ${e.status}`.toLowerCase().includes(searchQuery)
    );
  }
  lastFilteredIncidents = filtered;

  const table = $('incidentTable');
  table.innerHTML = `
    <div class="incident-row header">
      <span>Time</span><span>Camera</span><span>Event</span><span>Severity</span><span>Status</span><span></span>
    </div>
    ${filtered.slice(0, 100).map(e => {
      const sev = String(e.severity).toLowerCase();
      const sevColor = { critical: 'var(--red)', high: 'var(--red)', medium: 'var(--amber)', warning: 'var(--amber)', low: 'var(--blue)', info: 'var(--text-3)' }[sev] || 'var(--text-3)';
      const statusClass = e.status === 'NEW' ? 'status-new' : (e.status === 'ACKNOWLEDGED' ? 'status-acknowledged' : 'status-resolved');
      return `<div class="incident-row" onclick="openIncident('${escapeHtml(e.incident_id)}')">
        <span>${new Date(e.last_seen).toLocaleTimeString()}</span>
        <span>${escapeHtml(e.camera_id)}</span>
        <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${escapeHtml(e.title)} · ${escapeHtml(e.event_count)} signal(s)</span>
        <span><span class="sev-dot" style="background:${sevColor}"></span>${escapeHtml(e.severity)}</span>
        <span class="event-status-badge ${statusClass}">${escapeHtml(e.status)}</span>
        <span style="color:var(--text-3)">${e.evidence_path ? '📎' : ''}</span>
      </div>`;
    }).join('')}
    ${filtered.length === 0 ? '<p class="empty-state">No incidents match filters.</p>' : ''}`;
}

async function openIncident(incidentId) {
  try {
    const incident = await requestJson(`/incidents/${encodeURIComponent(incidentId)}`);
    const primary = (incident.events || []).sort((a, b) => Number(b.score || 0) - Number(a.score || 0))[0];
    if (primary) {
      primary.metadata = { ...(primary.metadata || {}), incident_summary: incident.summary,
        contributing_signals: incident.signals, priority_reasons: incident.priority_reasons,
        correlated_event_count: incident.event_count };
      openDrawer(primary);
      drawer.dataset.incidentId = incidentId;
      drawer.dataset.incidentEventIds = (incident.event_ids || [primary.event_id]).join(',');
    }
  } catch (error) { showToast(`Could not load incident: ${error.message}`, 'error'); }
}

// Global lookup for onclick
window.openDrawer = openDrawer;
window.openIncident = openIncident;
window.updateEventStatus = updateEventStatus;
window.requestLocalSummary = requestLocalSummary;

// Filter handlers
['filterCamera', 'filterSeverity', 'filterStatus'].forEach(id => {
  $(id).onchange = renderIncidents;
});

$('clearHistoryBtn').onclick = async () => {
  if (!confirm('Clear all incident and event history? Evidence files and the tamper-evident audit log will be retained.')) return;
  try {
    const result = await requestJson('/incidents?confirm=true', { method: 'DELETE' });
    events = [];
    eventsList.innerHTML = '<p class="empty-state">No incidents yet.</p>';
    updateAlertIndicators();
    $('footEvents').textContent = '0 events';
    await renderIncidents();
    showToast(`Cleared ${result.incidents_cleared} incidents and ${result.events_cleared} events.`, 'success');
  } catch (error) { showToast(error.message || 'Could not clear history.', 'error'); }
};

// ════════════════ CAMERAS PAGE ════════════════

async function renderCamerasPage() {
  const container = $('cameraCards');
  let health = systemHealth;
  try { health = await (await fetch(`${API}/health/system`)).json(); } catch { }
  const limit = health.max_active_ai_cameras;
  const active = health.ai_camera_count;
  const capacityNotice = Number.isFinite(limit)
    ? `<p class="camera-ai-notice">AI capacity: <strong>${active}/${limit}</strong> feeds. Preview-only feeds show video but do not detect people. Use <strong>Run AI</strong> to promote one; when full, another feed becomes preview-only.</p>`
    : '';
  container.innerHTML = capacityNotice + cameraCatalog.map(c => {
    const isRunning = c.status === 'running';
    const isSaved = c.status === 'saved';
    const statusDot = isRunning ? (c.ai_active ? 'dot-green' : 'dot-amber') : 'dot-muted';
    const modeLabel = c.ai_active ? 'AI ACTIVE - person detection enabled' : (c.preview_only ? 'PREVIEW ONLY - no person detection' : 'SAVED - ready to start');
    return `<div class="cam-mgmt-card">
      <h3>
        <span>${escapeHtml(c.name || c.camera_id)}</span>
        <span><span class="dot ${statusDot}" style="display:inline-block"></span> ${isRunning ? 'ONLINE' : (isSaved ? 'SAVED' : 'OFFLINE')}</span>
      </h3>
      <div class="cam-detail">ID: ${c.camera_id}</div>
      <div class="cam-detail">Source: ${c.source_type} · ${escapeHtml(c.source_uri || '—')}</div>
      <div class="cam-detail">Resolution: ${c.resolution || '—'} · Priority: ${c.priority || 'NORMAL'}</div>
      <div class="cam-detail ${c.ai_active ? 'ai-active' : 'ai-inactive'}">${modeLabel} | Target FPS: ${c.ai_target_fps ?? '-'}</div>
      <div class="cam-detail" id="diagnostic-${c.camera_id}">${escapeHtml(c.last_error || '')}</div>
      <div class="cam-actions">
        <button class="btn btn-sm" onclick="editCamera('${c.camera_id}')">Edit</button>
        <button class="btn btn-sm" onclick="editZones('${c.camera_id}')">Zones</button>
        ${isRunning
          ? `${!c.ai_active ? `<button class="btn btn-sm btn-green" onclick="activateCamera('${c.camera_id}')">Run AI</button>` : ''}
             <button class="btn btn-sm btn-danger" onclick="stopCamera('${c.camera_id}')">Stop</button>
             <button class="btn btn-sm" onclick="restartCamera('${c.camera_id}')">Restart</button>`
          : `<button class="btn btn-sm btn-green" onclick="activateCamera('${c.camera_id}')">Start Saved Feed</button>`}
        <button class="btn btn-sm btn-muted" onclick="removeCamera('${c.camera_id}')">Delete Saved</button>
      </div>
    </div>`;
  }).join('') || '<p class="empty-state">No cameras registered.</p>';
}

// Camera actions (exposed globally)
window.editCamera = async (id) => {
  editingCameraId = id;
  const config = await (await fetch(`${API}/cameras/${id}/config`)).json();
  const a = config.analytics || {};
  const night = typeof a.night_mode === 'object' ? a.night_mode : {};
  $('addDialogTitle').textContent = `Edit Camera — ${config.name || id}`;
  $('cameraName').value = config.name || '';
  $('cameraId').value = config.camera_id;
  $('cameraId').disabled = true;
  $('sourceType').value = config.source_type;
  $('sourceUri').value = config.source_uri;
  $('cameraPriority').value = config.priority || 'NORMAL';
  $('aiTargetFps').value = config.ai_target_fps ?? 6;
  $('analyticsPriority').value = a.resource_priority === 'fire_smoke' ? 'fire_smoke' : 'balanced';
  $('anprEnabled').checked = getAnalyticsFlag(a, 'anpr');
  $('faceEnabled').checked = getAnalyticsFlag(a, 'face_detection');
  $('faceRecognitionEnabled').checked = getAnalyticsFlag(a, 'face_recognition');
  $('nightModeEnabled').checked = getAnalyticsFlag(a, 'night_mode');
  $('safetyEnabled').checked = a.safety === undefined ? true : getAnalyticsFlag(a, 'safety');
  $('unattendedSeconds').value = a.safety?.unattended_object?.duration_seconds ?? 8;
  $('fightEnabled').checked = a.behavior?.fighting?.enabled !== false && a.behavior?.enabled !== false;
  $('sceneCrowdSurgeEnabled').checked = !!a.crowd_surge?.enabled;
  $('cameraIntegrityEnabled').checked = a.camera_integrity === undefined ? true : getAnalyticsFlag(a, 'camera_integrity');
  $('fireSmokeEnabled').checked = a.fire_smoke === undefined ? true : getAnalyticsFlag(a, 'fire_smoke');
  $('poseEnabled').checked = a.pose === undefined ? true : getAnalyticsFlag(a, 'pose');
  $('audioEnabled').checked = a.audio === undefined ? true : getAnalyticsFlag(a, 'audio');
  $('nightModeMethod').value = night.method || 'clahe';
  $('nightModeThreshold').value = night.brightness_threshold ?? 55;
  updateAnalyticsPriorityControls();
  $('feedHint').textContent = '';
  await refreshLocalVideos();
  $('addDialog').showModal();
};

window.editZones = (id) => {
  selectedCamera = id;
  openZoneEditor();
};

window.activateCamera = async (id) => {
  const response = await fetch(`${API}/cameras/${id}/activate`, { method: 'POST' });
  const result = await response.json();
  if (!response.ok) { alert(result.detail || 'Could not start AI for this feed.'); return; }
  if (result.preview_replaced) {
    const replaced = cameraCatalog.find(camera => camera.camera_id === result.preview_replaced);
    alert(`AI is now running for this feed. ${replaced?.name || result.preview_replaced} was switched to preview-only to stay within the device limit.`);
  }
  await loadCameras();
  renderCamerasPage();
};

window.stopCamera = async (id) => {
  if (!confirm('Stop this camera? Its settings remain saved.')) return;
  try { await requestJson(`/cameras/${id}/deactivate`, { method: 'POST' }); }
  catch (error) { alert(error.message); return; }
  await loadCameras();
  renderCamerasPage();
};

window.restartCamera = async (id) => {
  try { await requestJson(`/cameras/${id}/restart`, { method: 'POST' }); }
  catch (error) { alert(error.message); return; }
  await loadCameras();
  renderCamerasPage();
};

window.removeCamera = async (id) => {
  if (!confirm('Delete this saved camera entry? Evidence and boundaries are retained.')) return;
  try { await requestJson(`/cameras/${id}`, { method: 'DELETE' }); }
  catch (error) { alert(error.message); return; }
  await loadCameras();
  renderCamerasPage();
};

function getAnalyticsFlag(analytics, key) {
  const val = analytics?.[key];
  if (val && typeof val === 'object') return !!val.enabled;
  return !!val;
}

// ════════════════ HEALTH PAGE ════════════════

async function renderHealthPage() {
  try {
    const [sys, healthArr, c2, healthAlerts] = await Promise.all([
      fetch(`${API}/health/system`).then(r => r.json()),
      fetch(`${API}/health/cameras`).then(r => r.json()),
      fetch(`${API}/health/c2`).then(r => r.json()),
      fetch(`${API}/health/alerts`).then(r => r.json()),
    ]);

    $('healthCards').innerHTML = `
      <div class="health-card"><div class="hc-label">System</div><div class="hc-value" style="color:var(--green)">ONLINE</div><div class="hc-sub">${escapeHtml(sys.gpu_name || 'CPU Mode')}</div></div>
      <div class="health-card"><div class="hc-label">Cameras</div><div class="hc-value">${escapeHtml(sys.online_cameras ?? 0)}/${escapeHtml(sys.camera_count ?? 0)}</div><div class="hc-sub">active</div></div>
      <div class="health-card"><div class="hc-label">CPU</div><div class="hc-value">${escapeHtml(sys.cpu_percent ?? '—')}%</div></div>
      <div class="health-card"><div class="hc-label">RAM</div><div class="hc-value">${escapeHtml(sys.ram_mb ?? '—')}</div><div class="hc-sub">MB</div></div>
      <div class="health-card"><div class="hc-label">GPU</div><div class="hc-value">${escapeHtml(sys.gpu_utilization_percent ?? '—')}%</div><div class="hc-sub">${escapeHtml(sys.gpu_memory_used_mb ?? '—')} / ${escapeHtml(sys.gpu_total_mb ?? '—')} MB VRAM</div></div>
      <div class="health-card"><div class="hc-label">Events</div><div class="hc-value">${escapeHtml(sys.event_count ?? 0)}</div><div class="hc-sub">total recorded</div></div>`;

    $('healthAlertList').innerHTML = healthAlerts.length
      ? healthAlerts.map(alert => `<div class="conn-card"><div class="conn-dot" style="background:${alert.severity === 'HIGH' ? 'var(--red)' : 'var(--amber)'}"></div><div><div class="conn-label">${escapeHtml(alert.camera_id)} · ${escapeHtml(String(alert.type).replaceAll('_', ' ').toUpperCase())}</div><div class="conn-detail">${escapeHtml(alert.reason)}</div></div></div>`).join('')
      : '<div class="conn-card"><div class="conn-dot" style="background:var(--green)"></div><div><div class="conn-label">No active degradation</div><div class="conn-detail">All monitored thresholds are currently healthy.</div></div></div>';

    $('healthTable').innerHTML = `
      <div class="ht-row header"><span>Camera</span><span>Status</span><span>Input FPS</span><span>AI FPS</span><span>Last Frame</span><span>Analytics</span></div>
      ${healthArr.map(h => `<div class="ht-row">
        <span>${escapeHtml(h.name || h.camera_id)}</span>
        <span style="color:${h.source_status === 'running' ? 'var(--green)' : 'var(--red)'}">${escapeHtml((h.source_status || 'offline').toUpperCase())}</span>
        <span>${escapeHtml(h.input_fps ?? '—')}</span>
        <span>${escapeHtml(h.ai_fps ?? '—')}</span>
        <span>${h.last_frame_utc ? new Date(h.last_frame_utc).toLocaleTimeString() : '—'}</span>
        <span style="font-size:10px;color:var(--text-3)">${escapeHtml(Object.entries(h.analytics_status || {}).map(([k, v]) => `${k}:${v}`).join(' · ') || '—')}</span>
      </div>`).join('')}`;

    const dbHealthy = !healthAlerts.some(a => a.type === 'database_write_error');
    const aiActiveCount = Number(sys.ai_camera_count ?? 0);
    $('connectivityStatus').innerHTML = `
      <div class="conn-card"><div class="conn-dot" style="background:${wsConnected ? 'var(--green)' : 'var(--red)'}"></div><div><div class="conn-label">WebSocket</div><div class="conn-detail">${wsConnected ? 'Live event stream connected' : 'Disconnected — retrying'}</div></div></div>
      <div class="conn-card"><div class="conn-dot" style="background:${c2.operational ? 'var(--green)' : (c2.enabled ? 'var(--red)' : 'var(--text-3)')}"></div><div><div class="conn-label">C2 Upstream</div><div class="conn-detail">${c2.operational ? 'Connected & syncing' : (c2.enabled ? `OFFLINE — ${escapeHtml(c2.outbox?.pending ?? 0)} pending` : 'Disabled')}</div></div></div>
      <div class="conn-card"><div class="conn-dot" style="background:${dbHealthy ? 'var(--green)' : 'var(--red)'}"></div><div><div class="conn-label">SQLite</div><div class="conn-detail">${dbHealthy ? 'Local event store healthy' : 'Database write error detected'}</div></div></div>
      <div class="conn-card"><div class="conn-dot" style="background:${aiActiveCount > 0 ? 'var(--green)' : 'var(--amber)'}"></div><div><div class="conn-label">Local AI</div><div class="conn-detail">${aiActiveCount > 0 ? `${escapeHtml(aiActiveCount)} active AI feed(s)` : 'No active AI feeds'}</div></div></div>`;
  } catch (e) { console.warn('Health page error', e); }
}

// ════════════════ WATCHLIST PAGE ════════════════

async function loadWatchlist() {
  try {
    const [plates, persons] = await Promise.all([
      fetch(`${API}/watchlist/plates`).then(response => response.json()),
      fetch(`${API}/face-gallery/persons`).then(response => response.json()),
    ]);
    $('plateList').innerHTML = `
      <div class="wl-row header"><span>Plate</span><span>Category</span><span>Notes</span><span>Actions</span></div>
      ${plates.map(p => `<div class="wl-row">
        <span style="font-weight:600;font-family:monospace">${escapeHtml(p.plate)}</span>
        <span><span class="event-status-badge ${p.category === 'watchlist' ? 'status-new' : 'status-resolved'}">${escapeHtml((p.category || 'watchlist').toUpperCase())}</span></span>
        <span style="color:var(--text-3)">${escapeHtml(p.notes || '—')}</span>
        <span><button class="btn btn-sm btn-danger" onclick="removePlate('${escapeHtml(p.plate)}')">Remove</button></span>
      </div>`).join('') || '<p class="empty-state">No plates in watchlist.</p>'}`;
    $('personList').innerHTML = `
      <div class="wl-row header"><span>Name</span><span>Category</span><span>Reference</span><span>Actions</span></div>
      ${persons.map(person => `<div class="wl-row">
        <span style="font-weight:600">${escapeHtml(person.display_name)}</span>
        <span><span class="event-status-badge ${person.category === 'WATCHLIST' ? 'status-new' : 'status-resolved'}">${escapeHtml(person.category)}</span></span>
        <span style="color:var(--text-3)">${escapeHtml(person.consent_reference)} · ${escapeHtml(person.embedding_count)} sample(s)</span>
        <span><button class="btn btn-sm btn-danger" onclick="removePerson('${escapeHtml(person.person_id)}')">Remove</button></span>
      </div>`).join('') || '<p class="empty-state">No people enrolled yet.</p>'}`;
  } catch (error) { showToast(`Could not load watchlist: ${error.message}`, 'error'); }
}

$('addPlateBtn').onclick = async () => {
  const plate = $('newPlate').value.trim().toUpperCase();
  if (!plate) return;
  try {
    await requestJson(`/watchlist/plates/${encodeURIComponent(plate)}`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ category: $('newPlateCategory').value, notes: $('newPlateNote').value.trim() || null, active: true })
    });
    $('newPlate').value = '';
    $('newPlateNote').value = '';
    loadWatchlist();
  } catch (error) { showToast(`Could not add plate: ${error.message}`, 'error'); }
};

window.removePlate = async (plate) => {
  try {
    await requestJson(`/watchlist/plates/${encodeURIComponent(plate)}`, { method: 'DELETE' });
    loadWatchlist();
  } catch (error) { showToast(`Could not remove plate: ${error.message}`, 'error'); }
};

$('enrollPersonBtn').onclick = async () => {
  const name = $('personName').value.trim();
  const consent = $('personConsent').value.trim();
  const image = $('personImage').files[0];
  if (!name || !consent || !image) {
    $('personEnrollHint').textContent = 'Choose a clear image and enter both a name and consent / authorization reference.';
    return;
  }
  const form = new FormData();
  form.append('image', image);
  form.append('name', name);
  form.append('category', $('personCategory').value);
  form.append('consent_reference', consent);
  $('enrollPersonBtn').disabled = true;
  $('personEnrollHint').textContent = 'Checking face quality and creating the local embedding…';
  try {
    const response = await fetch(`${API}/face-gallery/enroll`, { method: 'POST', body: form });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || 'Enrollment failed');
    $('personEnrollHint').textContent = `Enrolled ${result.name}. Raw image stored: no. Quality: ${result.quality_score}.`;
    $('personName').value = '';
    $('personConsent').value = '';
    $('personImage').value = '';
    await loadWatchlist();
  } catch (error) {
    $('personEnrollHint').textContent = error.message;
  } finally {
    $('enrollPersonBtn').disabled = false;
  }
};

window.removePerson = async personId => {
  if (!confirm('Remove this person and all local face embeddings?')) return;
  try {
    await requestJson(`/face-gallery/persons/${encodeURIComponent(personId)}`, { method: 'DELETE' });
    loadWatchlist();
  } catch (error) { showToast(`Could not remove person: ${error.message}`, 'error'); }
};

// ════════════════ RULES PAGE ════════════════

async function renderRulesPage() {
  const container = $('rulesContent');
  container.innerHTML = '';
  const list = cameraCatalog.length ? cameraCatalog : cameras;

  for (const c of list) {
    try {
      const zones = await (await fetch(`${API}/cameras/${encodeURIComponent(c.camera_id)}/zones`)).json();
      const rules = zones.rules || {};
      const config = await (await fetch(`${API}/cameras/${encodeURIComponent(c.camera_id)}/config`)).json();
      const analytics = config.analytics || {};

      const ruleItems = [
        { name: 'Virtual Fence / Intrusion', active: (zones.zones?.length > 0) },
        { name: 'Line Crossing', active: (zones.lines?.length > 0) },
        { name: 'Loitering', active: !!rules.loitering?.enabled },
        { name: 'Wrong Direction', active: !!rules.wrong_direction?.enabled },
        { name: 'After Hours', active: !!rules.after_hours?.enabled },
        { name: 'Rapid Movement', active: !!rules.rapid_movement?.enabled },
        { name: 'Stopped Vehicle', active: !!rules.stopped_vehicle?.enabled },
        { name: 'Crowd Surge', active: !!rules.crowd_surge?.enabled },
        { name: 'Entry / Exit Counting', active: (zones.lines?.length > 0) },
        { name: 'Gate Tailgating Cue', active: !!rules.tailgating?.enabled },
        { name: 'Boundary Climbing Cue', active: !!rules.climbing?.enabled },
        { name: 'Repeat Visit Pattern', active: !!rules.repeat_visit?.enabled },
        { name: 'Route Deviation', active: !!rules.route_deviation?.enabled },
        { name: 'Collapse / Low Posture / Unattended Object', active: analytics.safety === undefined ? true : getAnalyticsFlag(analytics, 'safety') },
        { name: 'Camera Integrity', active: analytics.camera_integrity === undefined ? true : getAnalyticsFlag(analytics, 'camera_integrity') },
        { name: '17-Keypoint Pose Enrichment', active: analytics.pose === undefined ? true : getAnalyticsFlag(analytics, 'pose') },
        { name: 'Trained Fire / Smoke', active: analytics.fire_smoke === undefined ? true : getAnalyticsFlag(analytics, 'fire_smoke') },
        { name: 'Live Audio + AudioSet', active: analytics.audio === undefined ? true : getAnalyticsFlag(analytics, 'audio') },
        { name: 'Animal Movement', active: rules.animal_movement === undefined ? true : !!rules.animal_movement?.enabled },
        { name: 'Face Detection', active: getAnalyticsFlag(analytics, 'face_detection') },
        { name: 'Face Recognition', active: getAnalyticsFlag(analytics, 'face_recognition') },
        { name: 'ANPR', active: getAnalyticsFlag(analytics, 'anpr') },
        { name: 'Night Mode', active: getAnalyticsFlag(analytics, 'night_mode') },
      ];

      container.innerHTML += `<div class="rules-card">
        <h3>${escapeHtml(c.name || c.camera_id)}</h3>
        ${ruleItems.map(r => `<div class="rule-item">
          <span>${escapeHtml(r.name)}</span>
          <span class="rule-toggle"><span class="active-dot ${r.active ? 'rule-active' : 'rule-inactive'}"></span>${r.active ? 'Enabled' : 'Disabled'}</span>
        </div>`).join('')}
        <div style="margin-top:10px">
          <button class="btn btn-sm" onclick="editZones('${c.camera_id}')">Edit Zones</button>
          <button class="btn btn-sm" onclick="editCamera('${c.camera_id}')">Edit Analytics</button>
        </div>
      </div>`;
    } catch { }
  }
  if (!cameras.length) container.innerHTML = '<p class="empty-state">No cameras configured.</p>';
}

// ════════════════ ZONE EDITOR (preserved) ════════════════

async function openZoneEditor() {
  if (!selectedCamera) return;
  zoneConfig = await (await fetch(`${API}/cameras/${selectedCamera}/zones`)).json();
  $('boundaryMode').value = 'zone';
  const current = zoneConfig.zones?.[0];
  const rules = zoneConfig.rules || {};
  const after = rules.after_hours || {};
  const direction = rules.wrong_direction || {};
  const stopped = rules.stopped_vehicle || {};
  const surge = rules.crowd_surge || {};
  const tailgating = rules.tailgating || {};
  const climbing = rules.climbing || {};
  const repeatVisit = rules.repeat_visit || {};
  const routeDeviation = rules.route_deviation || {};
  zonePoints = current?.points?.map(p => [...p]) || [];
  $('zoneName').value = current?.name || 'Restricted Area';
  $('zoneType').value = current?.type || 'restricted';
  $('afterHoursEnabled').checked = !!after.enabled;
  $('afterHoursStart').value = after.start || '22:00';
  $('afterHoursEnd').value = after.end || '05:00';
  $('wrongDirectionEnabled').checked = !!direction.enabled;
  $('directionX').value = direction.vector?.[0] ?? 1;
  $('directionY').value = direction.vector?.[1] ?? 0;
  $('stoppedVehicleEnabled').checked = !!stopped.enabled;
  $('stoppedVehicleSeconds').value = stopped.duration_seconds ?? 15;
  $('crowdSurgeEnabled').checked = !!surge.enabled;
  $('tailgatingEnabled').checked = !!tailgating.enabled;
  $('climbingEnabled').checked = !!climbing.enabled;
  $('repeatVisitEnabled').checked = !!repeatVisit.enabled;
  $('routeDeviationEnabled').checked = !!routeDeviation.enabled;
  $('animalMovementEnabled').checked = zoneConfig.rules?.animal_movement?.enabled ?? true;
  zoneImage = new Image();
  zoneImage.onload = () => {
    $('zoneCanvas').width = zoneImage.naturalWidth;
    $('zoneCanvas').height = zoneImage.naturalHeight;
    drawZoneCanvas();
    $('zoneDialog').showModal();
  };
  zoneImage.onerror = () => {
    showToast(`Could not load camera frame for ${selectedCamera}.`, 'error');
  };
  zoneImage.src = `${API}/live/frame/${encodeURIComponent(selectedCamera)}?t=${Date.now()}`;
}

function drawZoneCanvas() {
  if (!zoneImage) return;
  const isLine = $('boundaryMode').value === 'line';
  const canvas = $('zoneCanvas');
  const c = canvas.getContext('2d');
  c.drawImage(zoneImage, 0, 0);
  if (!zonePoints.length) return;
  c.beginPath();
  zonePoints.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y));
  if (!isLine && zonePoints.length > 2) {
    c.closePath();
    c.fillStyle = 'rgba(240,68,85,.22)';
    c.fill();
  }
  c.strokeStyle = '#f04455';
  c.lineWidth = Math.max(2, canvas.width / 500);
  c.stroke();
  zonePoints.forEach(([x, y]) => {
    c.beginPath();
    c.arc(x, y, Math.max(5, canvas.width / 180), 0, Math.PI * 2);
    c.fillStyle = '#fff';
    c.fill();
  });
  $('zoneHint').textContent = isLine
    ? `${zonePoints.length} point(s). Use 2 points for a tripwire line.`
    : `${zonePoints.length} point(s). Use at least 3 for a polygon.`;
}

$('zoneCanvas').onclick = e => {
  const r = $('zoneCanvas').getBoundingClientRect();
  zonePoints.push([
    Math.round((e.clientX - r.left) * $('zoneCanvas').width / r.width),
    Math.round((e.clientY - r.top) * $('zoneCanvas').height / r.height)
  ]);
  drawZoneCanvas();
};

$('zoneClose').onclick = () => $('zoneDialog').close();
$('undoPoint').onclick = () => { zonePoints.pop(); drawZoneCanvas(); };
$('clearPoints').onclick = () => { zonePoints = []; drawZoneCanvas(); };
$('boundaryMode').onchange = () => {
  const isLine = $('boundaryMode').value === 'line';
  const existing = isLine ? zoneConfig?.lines?.[0] : zoneConfig?.zones?.[0];
  if (isLine && existing?.start && existing?.end) {
    zonePoints = [[...existing.start], [...existing.end]];
    $('zoneName').value = existing.name || 'Virtual Boundary';
  } else if (!isLine && existing?.points?.length) {
    zonePoints = existing.points.map(p => [...p]);
    $('zoneName').value = existing.name || 'Restricted Area';
  } else {
    zonePoints = [];
    $('zoneName').value = isLine ? 'Virtual Boundary' : 'Restricted Area';
  }
  drawZoneCanvas();
};

$('saveZone').onclick = async () => {
  const isLine = $('boundaryMode').value === 'line';
  if (zonePoints.length < (isLine ? 2 : 3)) {
    $('zoneHint').textContent = `Add at least ${isLine ? 2 : 3} points.`;
    return;
  }
  if (isLine) {
    const existingLines = Array.isArray(zoneConfig.lines) ? [...zoneConfig.lines] : [];
    const updatedLine = { ...(existingLines[0] || { id: 'boundary_line_1', direction: 'any' }), name: $('zoneName').value.trim() || 'Virtual Boundary', start: zonePoints[0], end: zonePoints[1] };
    if (existingLines.length) existingLines[0] = updatedLine;
    else existingLines.push(updatedLine);
    zoneConfig.lines = existingLines;
  } else {
    const existingZones = Array.isArray(zoneConfig.zones) ? [...zoneConfig.zones] : [];
    const updatedZone = { ...(existingZones[0] || { id: 'configured_zone_1' }), name: $('zoneName').value.trim() || 'Configured Area', type: $('zoneType').value, points: zonePoints };
    if (existingZones.length) existingZones[0] = updatedZone;
    else existingZones.push(updatedZone);
    zoneConfig.zones = existingZones;
  }
  zoneConfig.rules ||= {};
  zoneConfig.rules.after_hours = { ...(zoneConfig.rules.after_hours || {}), enabled: $('afterHoursEnabled').checked, start: $('afterHoursStart').value || '22:00', end: $('afterHoursEnd').value || '05:00', object_classes: ['person', 'vehicle'], cooldown_seconds: 60, event_type: 'after_hours_movement' };
  zoneConfig.rules.wrong_direction = { ...(zoneConfig.rules.wrong_direction || {}), enabled: $('wrongDirectionEnabled').checked, vector: [Number($('directionX').value) || 0, Number($('directionY').value) || 0], cosine_threshold: -0.5, min_observations: 3, min_duration_seconds: 0.5, cooldown_seconds: 60, event_type: 'wrong_direction' };
  zoneConfig.rules.stopped_vehicle = { ...(zoneConfig.rules.stopped_vehicle || {}), enabled: $('stoppedVehicleEnabled').checked, duration_seconds: Math.max(3, Number($('stoppedVehicleSeconds').value) || 15), stationary_speed_px_s: 8, zone_types: ['road', 'loading', 'no_stopping'], cooldown_seconds: 60 };
  zoneConfig.rules.crowd_surge = { min_people: 4, proximity_px: 150, mean_speed_px_s: 150, direction_coherence: 0.55, duration_seconds: 0.8, zone_types: ['restricted', 'public', 'concourse'], cooldown_seconds: 45, ...(zoneConfig.rules.crowd_surge || {}), enabled: $('crowdSurgeEnabled').checked };
  zoneConfig.rules.tailgating = { ...(zoneConfig.rules.tailgating || {}), enabled: $('tailgatingEnabled').checked, min_people: 2, window_seconds: 2, cooldown_seconds: 30 };
  zoneConfig.rules.climbing = { ...(zoneConfig.rules.climbing || {}), enabled: $('climbingEnabled').checked, vertical_speed_px_s: 160, vertical_dominance: 1.4, bbox_height_change_ratio: 0.15, cooldown_seconds: 45 };
  zoneConfig.rules.repeat_visit = { ...(zoneConfig.rules.repeat_visit || {}), enabled: $('repeatVisitEnabled').checked, visit_count: 3, window_seconds: 120, cooldown_seconds: 120 };
  zoneConfig.rules.route_deviation = { ...(zoneConfig.rules.route_deviation || {}), enabled: $('routeDeviationEnabled').checked, duration_seconds: 2, object_classes: ['person', 'vehicle'], zone_types: ['route_corridor'], cooldown_seconds: 60 };
  zoneConfig.rules.animal_movement = { ...(zoneConfig.rules.animal_movement || {}), enabled: $('animalMovementEnabled').checked, zone_types: ['restricted', 'perimeter', 'wildlife'], cooldown_seconds: 30 };
  const response = await fetch(`${API}/cameras/${selectedCamera}/zones`, { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(zoneConfig) });
  if (response.ok) {
    $('zoneHint').textContent = 'Boundary saved and applied.';
    setTimeout(() => $('zoneDialog').close(), 600);
  } else $('zoneHint').textContent = 'Could not save boundary.';
};

// ════════════════ ADD/EDIT CAMERA DIALOG ════════════════

let qrPairToken = null;
let qrPollTimer = null;

function stopQrPolling() {
  if (qrPollTimer) {
    clearInterval(qrPollTimer);
    qrPollTimer = null;
  }
}

function resetQrPanel() {
  stopQrPolling();
  qrPairToken = null;
  if ($('qrPairBody')) $('qrPairBody').hidden = true;
  if ($('qrCopyLinkBtn')) $('qrCopyLinkBtn').hidden = true;
  if ($('qrLivePreview')) { $('qrLivePreview').hidden = true; $('qrLivePreview').removeAttribute('src'); }
  if ($('qrSvgWrap')) $('qrSvgWrap').innerHTML = '';
  if ($('qrPairUrl')) $('qrPairUrl').textContent = '';
  if ($('qrPairMeta')) $('qrPairMeta').textContent = 'Waiting for phone to scan…';
  if ($('qrPairStatus')) {
    $('qrPairStatus').textContent = 'Generate a QR code and scan it with your phone camera.';
    $('qrPairStatus').className = 'qr-pair-status';
  }
  if ($('qrGenerateBtn')) $('qrGenerateBtn').textContent = 'Scan QR Code';
}

async function pollQrPair() {
  if (!qrPairToken) return;
  try {
    const res = await fetch(`${API}/cameras/qr-pair/${encodeURIComponent(qrPairToken)}`);
    if (!res.ok) return;
    const sess = await res.json();
    if (sess.status === 'streaming') {
      $('qrPairStatus').textContent = `Phone connected · ${sess.frame_count} frame(s)${sess.resolution ? ' · ' + sess.resolution : ''}`;
      $('qrPairStatus').className = 'qr-pair-status live';
      $('qrPairMeta').textContent = 'Receiving live frames! Click Save to add this phone camera.';
      if ($('sourceType')) $('sourceType').value = 'rtsp';
      if ($('sourceUri')) $('sourceUri').value = `qr_stream://${qrPairToken}`;
      if (!$('cameraId').value.trim() && !editingCameraId) {
        $('cameraId').value = `phone_qr_${qrPairToken.slice(0, 5).toLowerCase()}`;
      }
      if (!$('cameraName').value.trim()) {
        $('cameraName').value = `Phone QR Cam (${qrPairToken.slice(0, 4)})`;
      }
      if (sess.has_frame && $('qrLivePreview')) {
        $('qrLivePreview').src = `${API}/cameras/qr-pair/${encodeURIComponent(qrPairToken)}/frame?t=${Date.now()}`;
        $('qrLivePreview').hidden = false;
      }
    } else if (sess.status === 'url_received' && sess.rtsp_url) {
      $('qrPairStatus').textContent = 'Stream URL received from phone!';
      $('qrPairStatus').className = 'qr-pair-status live';
      $('qrPairMeta').textContent = `Linked URL: ${sess.rtsp_url}`;
      if ($('sourceType')) $('sourceType').value = 'rtsp';
      if ($('sourceUri')) $('sourceUri').value = sess.rtsp_url;
      stopQrPolling();
    }
  } catch { }
}

if ($('qrGenerateBtn')) {
  $('qrGenerateBtn').onclick = async () => {
    stopQrPolling();
    const btn = $('qrGenerateBtn');
    btn.disabled = true;
    $('qrPairStatus').textContent = 'Generating pairing QR code…';
    try {
      const data = await requestJson('/cameras/qr-pair', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: $('cameraName').value.trim(),
          camera_id: $('cameraId').value.trim(),
        }),
      });
      qrPairToken = data.token;
      $('qrSvgWrap').innerHTML = data.qr_svg || '';
      $('qrPairUrl').textContent = data.pair_url || '';
      $('qrPairBody').hidden = false;
      $('qrCopyLinkBtn').hidden = false;
      $('qrPairStatus').textContent = 'Scan this QR code with your phone camera to connect.';
      $('qrPairStatus').className = 'qr-pair-status';
      $('qrPairMeta').textContent = `Expires in ~${Math.round((data.expires_in_seconds || 900) / 60)} min. Waiting for phone…`;
      btn.textContent = 'Regenerate QR';
      qrPollTimer = setInterval(pollQrPair, 1500);
    } catch (err) {
      $('qrPairStatus').textContent = `Could not generate QR: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  };
}

if ($('qrCopyLinkBtn')) {
  $('qrCopyLinkBtn').onclick = async () => {
    const url = $('qrPairUrl')?.textContent?.trim();
    if (!url) return;
    try {
      await navigator.clipboard.writeText(url);
      showToast('Phone pairing link copied.', 'success');
    } catch {
      showToast(url, 'info');
    }
  };
}

$('addCameraBtn').onclick = async () => {
  editingCameraId = null;
  resetQrPanel();
  $('addDialogTitle').textContent = 'Register Camera Feed';
  $('cameraName').value = '';
  $('cameraId').value = '';
  $('cameraId').disabled = false;
  $('sourceType').value = 'rtsp';
  $('sourceUri').value = '';
  $('cameraPriority').value = 'NORMAL';
  $('aiTargetFps').value = 6;
  $('analyticsPriority').value = 'balanced';
  $('anprEnabled').checked = false;
  $('faceEnabled').checked = false;
  $('faceRecognitionEnabled').checked = false;
  $('nightModeEnabled').checked = false;
  $('safetyEnabled').checked = true;
  $('unattendedSeconds').value = 8;
  $('fightEnabled').checked = true;
  $('sceneCrowdSurgeEnabled').checked = false;
  $('cameraIntegrityEnabled').checked = true;
  $('fireSmokeEnabled').checked = true;
  $('poseEnabled').checked = true;
  $('audioEnabled').checked = true;
  if ($('ppeEnabled')) $('ppeEnabled').checked = false;
  if ($('weaponEnabled')) $('weaponEnabled').checked = false;
  if ($('privacyBlurEnabled')) $('privacyBlurEnabled').checked = false;
  if ($('vadEnabled')) $('vadEnabled').checked = false;
  if ($('semanticIndexEnabled')) $('semanticIndexEnabled').checked = false;
  $('nightModeMethod').value = 'clahe';
  $('nightModeThreshold').value = 55;
  updateAnalyticsPriorityControls();
  $('feedHint').textContent = '';
  await refreshLocalVideos();
  $('addDialog').showModal();
};

$('addClose').onclick = () => { stopQrPolling(); $('addDialog').close(); };
$('addDialog')?.addEventListener('close', stopQrPolling);

function updateAnalyticsPriorityControls() {
  const firePriority = $('analyticsPriority').value === 'fire_smoke';
  for (const id of ['anprEnabled', 'faceEnabled', 'faceRecognitionEnabled', 'poseEnabled']) {
    $(id).disabled = firePriority;
  }
  $('analyticsPriorityHint').textContent = firePriority
    ? 'Face detection, face recognition, pose and plate OCR are paused on this camera to prioritize fire / smoke. Your selections are retained for Balanced analytics. Keep fire / smoke detection enabled below.'
    : 'All selected analytics can run on this camera.';
}
$('analyticsPriority').onchange = updateAnalyticsPriorityControls;

$('cameraPriority').onchange = () => {
  if (!$('aiTargetFps').value || Number($('aiTargetFps').value) === 6)
    $('aiTargetFps').value = $('cameraPriority').value === 'HIGH' ? 12 : ($('cameraPriority').value === 'PREVIEW_ONLY' ? 0.2 : 6);
};

$('testFeed').onclick = async () => {
  const source_type = $('sourceType').value;
  const source_uri = $('sourceUri').value.trim();
  if (!source_uri) { $('feedHint').textContent = 'Paste the phone stream URL first.'; return; }
  $('feedHint').textContent = 'Testing stream (this can take up to 8 seconds)…';
  $('testFeed').disabled = true;
  try {
    const response = await fetch(`${API}/cameras/test-source`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source_type, source_uri })
    });
    const result = await response.json();
    $('feedHint').textContent = result.ok
      ? `Connected: ${result.resolution} at ${result.fps} FPS. You can save this feed.`
      : `Could not connect: ${result.detail || 'unknown error'}`;
  } catch {
    $('feedHint').textContent = 'Could not contact the local server. Confirm IBVAP is running.';
  } finally {
    $('testFeed').disabled = false;
  }
};

$('saveFeed').onclick = async () => {
  const id = editingCameraId || $('cameraId').value.trim().toLowerCase().replace(/[^a-z0-9_]/g, '_');
  const payload = {
    camera_id: id,
    name: $('cameraName').value.trim() || id,
    source_type: $('sourceType').value,
    source_uri: $('sourceUri').value.trim(),
    priority: $('cameraPriority').value,
    ai_target_fps: Math.max(0.2, Math.min(30, Number($('aiTargetFps').value) || 6)),
    analytics: {
      resource_priority: $('analyticsPriority').value,
      anpr: { enabled: $('anprEnabled').checked },
      face_detection: { enabled: $('faceEnabled').checked },
      face_recognition: { enabled: $('faceRecognitionEnabled').checked },
      safety: { enabled: $('safetyEnabled').checked, unattended_object: { duration_seconds: Math.max(2, Math.min(600, Number($('unattendedSeconds').value) || 8)) } },
      behavior: { enabled: true, fighting: { enabled: $('fightEnabled').checked } },
      crowd_surge: { enabled: $('sceneCrowdSurgeEnabled').checked },
      camera_integrity: { enabled: $('cameraIntegrityEnabled').checked },
      pose: { enabled: $('poseEnabled').checked },
      fire_smoke: { enabled: $('fireSmokeEnabled').checked },
      audio: { enabled: $('audioEnabled').checked },
      ppe: { enabled: Boolean($('ppeEnabled')?.checked) },
      weapon: { enabled: Boolean($('weaponEnabled')?.checked) },
      privacy_blur: { enabled: Boolean($('privacyBlurEnabled')?.checked) },
      audio_vad: { enabled: Boolean($('vadEnabled')?.checked) },
      semantic_search: { enabled: Boolean($('semanticIndexEnabled')?.checked) },
      night_mode: { enabled: $('nightModeEnabled').checked, method: $('nightModeMethod').value, brightness_threshold: Math.max(1, Math.min(254, Number($('nightModeThreshold').value) || 55)) },
      event_cooldown_seconds: 5
    }
  };
  if (!id || !payload.source_uri) { $('feedHint').textContent = 'Camera ID and source are required.'; return; }
  const saveBtn = $('saveFeed');
  if (saveBtn) saveBtn.disabled = true;
  try {
    const response = await fetch(editingCameraId ? `${API}/cameras/${encodeURIComponent(editingCameraId)}` : `${API}/cameras`, {
      method: editingCameraId ? 'PUT' : 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const result = await response.json();
    if (response.ok) {
      $('feedHint').textContent = 'Saved successfully.';
      setTimeout(() => { $('addDialog').close(); loadCameras().then(() => { if ($('page-cameras')?.classList.contains('active')) renderCamerasPage(); }); }, 700);
    } else $('feedHint').textContent = result.detail || 'Could not save feed.';
  } catch (error) {
    $('feedHint').textContent = `Could not save feed: ${error.message}`;
  } finally {
    if (saveBtn) saveBtn.disabled = false;
  }
};

async function refreshLocalVideos() {
  try {
    const videos = await (await fetch(`${API}/media/videos`)).json();
    $('localVideoPicker').innerHTML = '<option value="">Choose a local video…</option>' +
      videos.map(v => `<option value="${escapeHtml(v.source_uri)}">${escapeHtml(v.name)}</option>`).join('');
  } catch { }
}

$('localVideoPicker').onchange = () => {
  if ($('localVideoPicker').value) {
    $('sourceType').value = 'file';
    $('sourceUri').value = $('localVideoPicker').value;
  }
};

// ════════════════ USER-FRIENDLY CONTROLS & SHORTCUTS ════════════════

if ($('filterSearch')) {
  $('filterSearch').addEventListener('input', () => renderIncidents());
}

if ($('clearFiltersBtn')) {
  $('clearFiltersBtn').onclick = () => {
    if ($('filterSearch')) $('filterSearch').value = '';
    $('filterCamera').value = '';
    $('filterSeverity').value = '';
    $('filterStatus').value = '';
    renderIncidents();
  };
}

if ($('exportCsvBtn')) {
  $('exportCsvBtn').onclick = () => {
    const rows = lastFilteredIncidents || [];
    if (!rows.length) { showToast('No incidents to export.', 'info'); return; }
    const esc = value => `"${String(value ?? '').replaceAll('"', '""')}"`;
    const header = ['incident_id', 'last_seen', 'camera_id', 'severity', 'status', 'event_count', 'title'].join(',');
    const body = rows.map(r => [r.incident_id, r.last_seen, r.camera_id, r.severity, r.status, r.event_count, r.title].map(esc).join(',')).join('\n');
    const blob = new Blob([`${header}\n${body}\n`], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `ibvap-incidents-${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    showToast(`Exported ${rows.length} incident(s) to CSV.`, 'success');
  };
}

if ($('cameraSearch')) {
  $('cameraSearch').addEventListener('input', () => {
    const q = $('cameraSearch').value.trim().toLowerCase();
    document.querySelectorAll('#cameraCards .cam-mgmt-card').forEach(card => {
      card.style.display = !q || card.textContent.toLowerCase().includes(q) ? '' : 'none';
    });
  });
}

if ($('rulesSearch')) {
  $('rulesSearch').addEventListener('input', () => {
    const q = $('rulesSearch').value.trim().toLowerCase();
    document.querySelectorAll('#rulesContent .rules-card').forEach(card => {
      card.style.display = !q || card.textContent.toLowerCase().includes(q) ? '' : 'none';
    });
  });
}

// ════════════════ AI HUB & INTEGRATIONS PAGE ════════════════

let hubDataCache = null;
let hubDatasetsCache = null;
let hubActiveFilter = 'all';

const PILLAR_LABELS = {
  streaming_nvr: 'Streaming & NVR',
  tracking_analytics: 'Tracking & Analytics',
  night_vision: 'Night Vision',
  safety_hazards: 'Safety & Hazards',
  anpr_identity_privacy: 'ANPR & Privacy',
  audio_intelligence: 'Audio Intelligence',
  vlm_video_search: 'Video Search',
};

function prettyPillar(slug) {
  return PILLAR_LABELS[slug] || String(slug || '').replaceAll('_', ' ');
}

function prettyTask(slug) {
  return String(slug || '').replaceAll('_', ' ');
}

function prettyMode(mode) {
  return {
    docker_service: 'Docker Service',
    python_optional: 'Python Plugin',
    vendor_optional: 'Optional Module',
    vendor_cli: 'Discovery Tool',
    reference_or_docker: 'Reference / Docker',
    reference: 'Reference Blueprint',
  }[mode] || String(mode || '').replaceAll('_', ' ');
}

function hubInstallCommand(m) {
  if (m.pip_package) return `pip install ${m.pip_package}`;
  if (m.mode === 'docker_service') return `docker compose -f docker-compose.integrations.yml up -d ${m.id}`;
  return `python scripts/import_integrations.py --ids ${m.id}`;
}

function openHubDrawer(m) {
  $('drawerTitle').textContent = m.name;
  const cmd = hubInstallCommand(m);
  const readyLabel = m.python_installed ? 'Ready to Run' : (m.cloned ? 'Source Available' : 'Cataloged');
  const hfRow = m.hf_model
    ? `<div class="drawer-kv" style="grid-column:1 / -1;"><div class="drawer-kv-label">Pretrained Model</div><div class="drawer-kv-value">${escapeHtml(m.hf_model)}</div></div>`
    : '';
  $('drawerBody').innerHTML = `
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px;">
      <span class="hub-chip">${escapeHtml(prettyPillar(m.pillar))}</span>
      <span class="hub-chip">${escapeHtml(prettyMode(m.mode))}</span>
      <span class="hub-chip ${m.commercial_ok ? 'commercial' : ''}">${m.commercial_ok ? 'Commercial OK' : 'Review License'}</span>
    </div>
    <div class="drawer-kv-grid">
      <div class="drawer-kv"><div class="drawer-kv-label">Status</div><div class="drawer-kv-value">${escapeHtml(readyLabel)}</div></div>
      <div class="drawer-kv"><div class="drawer-kv-label">Active</div><div class="drawer-kv-value">${m.enabled ? 'Enabled' : 'Disabled'}</div></div>
      <div class="drawer-kv"><div class="drawer-kv-label">License</div><div class="drawer-kv-value">${escapeHtml(m.license)}</div></div>
      <div class="drawer-kv"><div class="drawer-kv-label">Local Files</div><div class="drawer-kv-value">${m.cloned ? 'Downloaded' : 'Not downloaded'}</div></div>
      ${hfRow}
    </div>
    <p style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:var(--text-2);margin:14px 0 8px;">Capabilities</p>
    <div class="hub-chips" style="margin-bottom:14px;">${(m.tasks || []).map(t => `<span class="hub-chip">${escapeHtml(prettyTask(t))}</span>`).join('')}</div>
    <div style="display:flex;gap:8px;margin-top:12px;flex-wrap:wrap;">
      <button type="button" class="btn btn-primary btn-sm" id="hubRunCheckBtn">Run Health Check</button>
      <button type="button" class="btn btn-secondary btn-sm" id="hubCopyCmdBtn">Copy Setup Command</button>
    </div>
    <div id="hubCheckOut" class="drawer-status-card" hidden></div>
    <details class="drawer-details">
      <summary>Developer setup command</summary>
      <code class="drawer-code" style="display:block;font-size:11px;padding:10px 12px;border-radius:10px;background:#1f241c;color:#f5eed7;word-break:break-word;">${escapeHtml(cmd)}</code>
    </details>
  `;
  $('hubCopyCmdBtn').onclick = async () => {
    try { await navigator.clipboard.writeText(cmd); showToast('Setup command copied.', 'success'); }
    catch { showToast('Command ready under Developer setup.', 'info'); }
  };
  $('hubRunCheckBtn').onclick = async () => {
    const out = $('hubCheckOut');
    out.hidden = false;
    out.className = 'drawer-status-card';
    out.textContent = 'Running health check…';
    try {
      const result = await requestJson(`/integrations/${encodeURIComponent(m.id)}/check`, { method: 'POST' });
      const isCloned = Boolean(result.cloned ?? m.cloned);
      const ok = Boolean(result.available || isCloned);
      out.className = `drawer-status-card ${ok ? '' : 'warn'}`;
      const pkgText = result.python_installed ? 'Installed' : (result.pip_package ? `Optional (${result.pip_package} not installed)` : 'Not required');
      const localText = isCloned ? 'Present locally' : 'Not cloned yet';
      out.innerHTML = `<strong>${ok ? 'Healthy — ready for use' : 'Needs setup before running'}</strong><br>Enabled: ${result.enabled ? 'Yes' : 'No'} · Local source: ${escapeHtml(localText)} · Runtime package: ${escapeHtml(pkgText)}`;
      showToast(`Checked ${m.name}.`, 'success');
    } catch (err) {
      out.className = 'drawer-status-card warn';
      out.textContent = `Could not complete check: ${err.message}`;
    }
  };
  drawer.classList.add('open');
}

async function toggleHubModule(id, enabled) {
  try {
    await requestJson(`/integrations/${encodeURIComponent(id)}/toggle`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    });
    const item = (hubDataCache?.integrations || []).find(x => x.id === id);
    if (item) item.enabled = enabled;
    // Patch label & KPI in-place to avoid re-rendering the entire grid / flickering
    const card = document.querySelector(`[data-hub-id="${CSS.escape(id)}"]`);
    if (card) {
      const lbl = card.querySelector('.switch-label span');
      if (lbl) lbl.textContent = enabled ? 'ON' : 'OFF';
    }
    const enabledCount = (hubDataCache?.integrations || []).filter(x => x.enabled).length;
    const enabledCardVal = document.querySelector('#hubSummary .health-card:nth-child(3) .hc-value');
    if (enabledCardVal) enabledCardVal.textContent = String(enabledCount);
    showToast(`${item?.name || id} ${enabled ? 'enabled' : 'disabled'}.`, 'success');
    if (hubActiveFilter === 'enabled') renderAiHubPage();
  } catch (err) {
    showToast(`Toggle failed: ${err.message}`, 'error');
  }
}

async function renderAiHubPage() {
  const summaryEl = $('hubSummary');
  const modulesEl = $('hubModules');
  const datasetsEl = $('hubDatasets');
  if (!summaryEl || !modulesEl || !datasetsEl) return;

  try {
    if (!hubDataCache) hubDataCache = await fetch(`${API}/integrations`).then(r => r.json());
    if (!hubDatasetsCache) hubDatasetsCache = await fetch(`${API}/training/datasets`).then(r => r.json());
  } catch (err) {
    modulesEl.innerHTML = `<p class="empty-state">Could not load AI Hub: ${escapeHtml(err.message)}</p>`;
    return;
  }

  const items = hubDataCache.integrations || [];
  const datasets = hubDatasetsCache.datasets || [];
  const q = ($('hubSearch')?.value || '').trim().toLowerCase();
  const pillar = $('hubPillarFilter')?.value || '';

  const filtered = items.filter(m => {
    if (pillar && m.pillar !== pillar) return false;
    if (hubActiveFilter === 'enabled' && !m.enabled) return false;
    if (hubActiveFilter === 'cloned' && !m.cloned) return false;
    if (hubActiveFilter === 'ready' && !m.python_installed) return false;
    if (hubActiveFilter === 'commercial' && !m.commercial_ok) return false;
    if (!q) return true;
    const hay = `${m.id} ${m.name} ${m.pillar} ${m.license} ${(m.tasks || []).join(' ')} ${m.hf_model || ''}`.toLowerCase();
    return hay.includes(q);
  });

  const enabledCount = items.filter(m => m.enabled).length;
  summaryEl.innerHTML = `
    <div class="health-card"><div class="hc-label">TOTAL MODULES</div><div class="hc-value">${escapeHtml(hubDataCache.total ?? items.length)}</div></div>
    <div class="health-card"><div class="hc-label">CLONED LOCALLY</div><div class="hc-value">${escapeHtml(hubDataCache.cloned_count ?? 0)}</div></div>
    <div class="health-card"><div class="hc-label">ENABLED</div><div class="hc-value">${escapeHtml(enabledCount)}</div></div>
    <div class="health-card"><div class="hc-label">PILLARS</div><div class="hc-value">${escapeHtml(Object.keys(hubDataCache.pillars || {}).length)}</div></div>
    <div class="health-card"><div class="hc-label">DATASETS</div><div class="hc-value">${escapeHtml(datasets.length)}</div></div>
    <div class="health-card"><div class="hc-label">SHOWING</div><div class="hc-value">${escapeHtml(filtered.length)}</div></div>
  `;

  if (!filtered.length) {
    modulesEl.innerHTML = '<p class="empty-state">No modules match your search/filter.</p>';
  } else {
    modulesEl.innerHTML = filtered.map(m => {
      const stateCls = m.python_installed ? 'online' : (m.cloned ? 'preview' : 'offline');
      const stateLabel = m.python_installed ? 'READY' : (m.cloned ? 'CLONED' : 'CATALOGED');
      const tasks = (m.tasks || []).slice(0, 4).map(t => `<span class="hub-chip">${escapeHtml(prettyTask(t))}</span>`).join('');
      return `
        <article class="hub-card" data-hub-id="${escapeHtml(m.id)}">
          <div class="hub-card-top">
            <strong>${escapeHtml(m.name)}</strong>
            <span class="cam-status ${stateCls}">${stateLabel}</span>
          </div>
          <div class="hub-meta">${escapeHtml(prettyPillar(m.pillar))} · ${escapeHtml(m.license)}</div>
          <div class="hub-chips">${tasks}</div>
          <div class="hub-card-actions">
            <label class="switch-label">
              <input type="checkbox" class="hub-toggle-input" data-id="${escapeHtml(m.id)}" ${m.enabled ? 'checked' : ''}>
              <span>${m.enabled ? 'ON' : 'OFF'}</span>
            </label>
            <button type="button" class="btn btn-secondary btn-sm hub-inspect-btn" data-id="${escapeHtml(m.id)}">Inspect</button>
          </div>
        </article>`;
    }).join('');
    modulesEl.querySelectorAll('.hub-toggle-input').forEach(el => {
      el.onchange = () => toggleHubModule(el.dataset.id, el.checked);
    });
    modulesEl.querySelectorAll('.hub-inspect-btn').forEach(btn => {
      btn.onclick = () => {
        const item = items.find(x => x.id === btn.dataset.id);
        if (item) openHubDrawer(item);
      };
    });
  }

  datasetsEl.innerHTML = datasets.map(d => `
    <article class="hub-card">
      <div class="hub-card-top">
        <strong>${escapeHtml(d.id)}</strong>
        <span class="hub-chip">${escapeHtml(d.category)}</span>
      </div>
      <div class="hub-meta">${escapeHtml(d.scale)}</div>
      <div class="hub-chips">${(d.classes || []).slice(0, 6).map(c => `<span class="hub-chip">${escapeHtml(c)}</span>`).join('')}</div>
      <div class="hub-meta">Model: ${escapeHtml(d.recommended_model)}</div>
    </article>`).join('');
}

document.querySelectorAll('#hubStatusPills [data-hub-filter]').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#hubStatusPills [data-hub-filter]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    hubActiveFilter = btn.dataset.hubFilter;
    renderAiHubPage();
  };
});

if ($('hubSearch')) $('hubSearch').addEventListener('input', renderAiHubPage);
if ($('hubPillarFilter')) $('hubPillarFilter').addEventListener('change', renderAiHubPage);

// ════════════════ NATURAL-LANGUAGE SEARCH PAGE ════════════════

async function runGlobalSearch() {
  const q = ($('globalSearchInput')?.value || '').trim();
  const cam = $('searchCamera')?.value || '';
  const sev = $('searchSeverity')?.value || '';
  const resultsEl = $('searchResults');
  const summaryEl = $('searchSummary');
  if (!resultsEl) return;
  try {
    const params = new URLSearchParams({ q, limit: '60' });
    if (cam) params.set('camera_id', cam);
    if (sev) params.set('severity', sev);
    const data = await fetch(`${API}/search?${params.toString()}`).then(r => r.json());
    if ($('searchModeBadge')) {
      $('searchModeBadge').textContent = data.mode === 'siglip_qdrant' ? 'SIGLIP + QDRANT' : 'INDEXED KEYWORD';
    }
    if (summaryEl) {
      summaryEl.textContent = `${data.count} matching event(s)${q ? ` for "${q}"` : ''}.`;
    }
    if (!data.results?.length) {
      resultsEl.innerHTML = '<p class="empty-state">No matching events yet. Send a Test Alert on the Dashboard or adjust your query.</p>';
      return;
    }
    resultsEl.innerHTML = data.results.map(ev => `
      <article class="hub-card" style="cursor:pointer;" data-event-id="${escapeHtml(ev.event_id)}">
        <div class="hub-card-top">
          <strong>${escapeHtml(ev.event_type)}</strong>
          <span class="hub-chip">${escapeHtml(ev.severity)}</span>
        </div>
        <div class="hub-meta">${escapeHtml(ev.camera_id)} · ${escapeHtml(String(ev.timestamp_utc || '').replace('T', ' ').slice(0, 19))}</div>
        <p style="font-size:12px;color:var(--text);margin:0;">${escapeHtml(ev.explanation || '')}</p>
        <div class="hub-chips">
          <span class="hub-chip">${escapeHtml(ev.status)}</span>
          <span class="hub-chip">score ${escapeHtml(ev.search_score)}</span>
        </div>
      </article>`).join('');
    resultsEl.querySelectorAll('[data-event-id]').forEach(card => {
      card.onclick = () => {
        const ev = data.results.find(x => x.event_id === card.dataset.eventId);
        if (ev) openDrawer(ev);
      };
    });
  } catch (err) {
    resultsEl.innerHTML = `<p class="empty-state">Search error: ${escapeHtml(err.message)}</p>`;
  }
}

function renderSearchPage() {
  const camSel = $('searchCamera');
  if (camSel) {
    const current = camSel.value;
    camSel.innerHTML = '<option value="">All Cameras</option>' +
      cameraCatalog.map(c => `<option value="${escapeHtml(c.camera_id)}">${escapeHtml(c.name || c.camera_id)}</option>`).join('');
    camSel.value = current;
  }
  runGlobalSearch();
}

if ($('globalSearchBtn')) $('globalSearchBtn').onclick = runGlobalSearch;
if ($('globalSearchInput')) $('globalSearchInput').addEventListener('keydown', e => { if (e.key === 'Enter') runGlobalSearch(); });
if ($('searchCamera')) $('searchCamera').onchange = runGlobalSearch;
if ($('searchSeverity')) $('searchSeverity').onchange = runGlobalSearch;

if ($('sendTestAlertBtn')) {
  $('sendTestAlertBtn').onclick = async () => {
    const btn = $('sendTestAlertBtn');
    const camId = selectedCamera || cameras[0]?.camera_id || 'north_gate';
    btn.disabled = true;
    try {
      const event = await requestJson('/events', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          event_type: 'test_alert',
          camera_id: camId,
          severity: 'MEDIUM',
          score: 65,
          confidence: 0.99,
          explanation: `[TEST] Operator verification alert on ${camId}`,
          metadata: { test_event: true, priority_reasons: ['Manual operator pipeline check'] },
        }),
      });
      addEvent(event, true);
      showToast(`Test alert sent for ${camId}.`, 'success');
    } catch (error) {
      showToast(`Could not send test alert: ${error.message}`, 'error');
    } finally {
      btn.disabled = false;
    }
  };
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && drawer.classList.contains('open')) {
    closeDrawer();
    return;
  }
  const tag = document.activeElement?.tagName;
  if (e.key === '/' && tag !== 'INPUT' && tag !== 'TEXTAREA' && tag !== 'SELECT') {
    const activeSearch = document.querySelector('.page.active .search-input');
    if (activeSearch) {
      e.preventDefault();
      activeSearch.focus();
    }
  }
});

// ════════════════ INITIALIZATION ════════════════

(async function init() {
  await loadCameras();
  pollStatus();
  pollC2();
  pollAudit();
  loadHistory();
  connectWebSocket();

  // Polling intervals
  setInterval(pollStatus, 2000);
  setInterval(loadCameras, 12000);
  setInterval(pollC2, 5000);
  setInterval(pollAudit, 15000);
})();
