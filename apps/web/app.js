import {
  fetchAwake,
  fetchHealth,
  fetchInfo,
  fetchPlato,
  fetchPoolStats,
  fetchSparse,
  streamChat,
  triggerAwakeStep,
} from '/api.js';

const STORAGE_KEY = 'ceml_chat_history_v1';
const SESSION_KEY = 'ceml_session_id_v1';

const el = {
  tabs: [...document.querySelectorAll('.tab-item')],
  views: {
    chat: document.getElementById('view-chat'),
    telemetry: document.getElementById('view-telemetry'),
    benchmarks: document.getElementById('view-benchmarks'),
  },
  headerStatus: document.getElementById('headerStatus'),
  bootBanner: document.getElementById('bootBanner'),
  bootPhase: document.getElementById('bootPhase'),
  bootDetail: document.getElementById('bootDetail'),
  bootProgressFill: document.getElementById('bootProgressFill'),

  modeSelect: document.getElementById('modeSelect'),
  kvSelect: document.getElementById('kvSelect'),
  tempSelect: document.getElementById('tempSelect'),
  clearChatBtn: document.getElementById('clearChatBtn'),
  messages: document.getElementById('messages'),
  emptyState: document.getElementById('emptyState'),
  starterList: document.getElementById('starterList'),
  chatForm: document.getElementById('chatForm'),
  promptInput: document.getElementById('promptInput'),
  sendBtn: document.getElementById('sendBtn'),
  stopBtn: document.getElementById('stopBtn'),

  inspRoute: document.getElementById('inspRoute'),
  inspMargin: document.getElementById('inspMargin'),
  inspTtft: document.getElementById('inspTtft'),
  inspTps: document.getElementById('inspTps'),
  inspVram: document.getElementById('inspVram'),
  inspTokens: document.getElementById('inspTokens'),
  inspMathAns: document.getElementById('inspMathAns'),
  inspMathLoops: document.getElementById('inspMathLoops'),
  inspMathTrace: document.getElementById('inspMathTrace'),
  inspFocusPages: document.getElementById('inspFocusPages'),
  inspDevice: document.getElementById('inspDevice'),
  inspParams: document.getElementById('inspParams'),
  inspPlatoCos: document.getElementById('inspPlatoCos'),
  inspSparseSplit: document.getElementById('inspSparseSplit'),
  inspPoolSlots: document.getElementById('inspPoolSlots'),
  inspPoolHits: document.getElementById('inspPoolHits'),
  inspPoolSwaps: document.getElementById('inspPoolSwaps'),
  inspPoolMem: document.getElementById('inspPoolMem'),

  platoTelemetry: document.getElementById('platoTelemetry'),
  sparseTelemetry: document.getElementById('sparseTelemetry'),
  awakeTelemetry: document.getElementById('awakeTelemetry'),
  awakeStepBtn: document.getElementById('awakeStepBtn'),
};

let history = loadHistory();
let sessionId = loadOrCreateSessionId();
let activeAbort = null;
let backendReady = false;

function newSessionId() {
  const id = `web-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  try { localStorage.setItem(SESSION_KEY, id); } catch { /* ignore */ }
  return id;
}

function loadOrCreateSessionId() {
  try {
    const existing = localStorage.getItem(SESSION_KEY);
    if (existing) return existing;
  } catch { /* ignore */ }
  return newSessionId();
}

function loadHistory() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveHistory() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(-24)));
  } catch {
    // ignore storage quota failures
  }
}

function formatRouteLabel(route) {
  switch (route) {
    case 'fast_135m': return { label: 'Fast path (SmolLM2-135M)', cls: 'route-fast' };
    case 'escalated_360m': return { label: 'Escalated (SmolLM2-360M)', cls: 'route-esc' };
    case 'math_cortex': return { label: 'Carry-Chain Math Cortex', cls: 'route-math' };
    case 'standalone_360m': return { label: 'Standalone SmolLM2-360M', cls: '' };
    case 'standalone_135m': return { label: 'Standalone SmolLM2-135M', cls: '' };
    default: return { label: route || 'Idle', cls: '' };
  }
}

function setKvRows(container, rows) {
  container.innerHTML = '';
  for (const [k, v] of rows) {
    const row = document.createElement('div');
    const dt = document.createElement('dt');
    dt.textContent = k;
    const dd = document.createElement('dd');
    dd.className = 'mono';
    dd.textContent = String(v);
    row.append(dt, dd);
    container.appendChild(row);
  }
}

function renderMessages() {
  for (const node of [...el.messages.querySelectorAll('.msg')]) {
    node.remove();
  }
  el.emptyState.hidden = history.length > 0;
  for (const m of history) {
    appendMessageNode(m.role, m.content, m.meta || '');
  }
  el.messages.scrollTop = el.messages.scrollHeight;
}

function appendMessageNode(role, text, meta = '') {
  el.emptyState.hidden = true;
  const wrap = document.createElement('article');
  wrap.className = `msg ${role}`;

  const roleEl = document.createElement('div');
  roleEl.className = 'msg-role';
  roleEl.textContent = role === 'user' ? 'You' : 'ce-ml';

  const bodyEl = document.createElement('div');
  bodyEl.className = 'msg-body';
  bodyEl.textContent = text;

  wrap.append(roleEl, bodyEl);
  let metaEl = null;
  if (meta || role === 'assistant') {
    metaEl = document.createElement('div');
    metaEl.className = 'msg-meta';
    metaEl.textContent = meta;
    wrap.appendChild(metaEl);
  }

  el.messages.appendChild(wrap);
  el.messages.scrollTop = el.messages.scrollHeight;
  return { wrap, bodyEl, metaEl };
}

function updateInspectorRoute(data) {
  const { label, cls } = formatRouteLabel(data.route);
  el.inspRoute.textContent = label;
  el.inspRoute.className = `mono ${cls}`.trim();
  el.inspMargin.textContent = typeof data.margin === 'number' ? data.margin.toFixed(2) : '-';

  if (data.math_answer) {
    el.inspMathAns.textContent = `${data.math_answer} (${Math.round((data.math_conf || 0) * 100)}%)`;
    el.inspMathLoops.textContent = data.math_loops ? `${data.math_loops} / 4` : '-';
    el.inspMathTrace.textContent = data.math_steps || '-';
  } else {
    el.inspMathAns.textContent = 'Not triggered';
    el.inspMathLoops.textContent = '-';
    el.inspMathTrace.textContent = '-';
  }

  if (Array.isArray(data.focus_pages) && data.focus_pages.length > 0) {
    const comp = data.focus_compression ? ` (${data.focus_compression[0]} -> ${data.focus_compression[1]} tok)` : '';
    el.inspFocusPages.textContent = `Pages [${data.focus_pages.join(', ')}]${comp}`;
  } else {
    el.inspFocusPages.textContent = 'Full prompt';
  }
}

function updateInspectorDone(done) {
  el.inspTtft.textContent = typeof done.ttft_ms === 'number' ? `${done.ttft_ms} ms` : '-';
  el.inspTps.textContent = typeof done.tok_per_sec === 'number' ? `${done.tok_per_sec.toFixed(1)} tok/s` : '-';
  el.inspVram.textContent = typeof done.vram_bytes === 'number' && done.vram_bytes > 0
    ? `${(done.vram_bytes / 1024).toFixed(0)} KB (${done.kv_cache})`
    : (done.kv_cache || '-');
  el.inspTokens.textContent = typeof done.tokens === 'number' ? String(done.tokens) : '-';
}

async function pollStatus() {
  try {
    const [health, info, pool] = await Promise.all([fetchHealth(), fetchInfo(), fetchPoolStats()]);
    backendReady = Boolean(health.models_ready);

    if (health.phase === 'ready') {
      el.bootBanner.hidden = true;
      el.headerStatus.textContent = `Ready on ${health.device}`;
      el.headerStatus.className = 'header-status status-ok';
    } else if (health.phase === 'error') {
      el.bootBanner.hidden = false;
      el.bootPhase.textContent = 'Startup error';
      el.bootDetail.textContent = health.error || 'Backend reported an error';
      el.bootProgressFill.style.width = '100%';
      el.headerStatus.textContent = 'Backend error';
      el.headerStatus.className = 'header-status status-err';
    } else {
      el.bootBanner.hidden = false;
      el.bootPhase.textContent = health.models_ready ? 'Chat ready (calibrating cortices)' : 'Starting GPU runtime';
      el.bootDetail.textContent = health.detail || health.phase;
      el.bootProgressFill.style.width = `${Math.max(8, health.progress_pct || 10)}%`;
      el.headerStatus.textContent = health.models_ready ? 'Chat ready (warming up)' : `Booting (${health.progress_pct}%)`;
      el.headerStatus.className = 'header-status status-warn';
    }

    el.inspDevice.textContent = info.device || '-';
    el.inspParams.textContent = info.params > 0 ? `${(info.params / 1e6).toFixed(1)}M` : 'Loading...';
    el.inspPlatoCos.textContent = info.plato_t1_t2_cos > 0 ? info.plato_t1_t2_cos.toFixed(3) : 'Calibrating...';
    el.inspSparseSplit.textContent = `${info.sparse_fast_135m} fast / ${info.sparse_escalated_360m} esc`;

    if (pool && el.inspPoolSlots) {
      el.inspPoolSlots.textContent = `${pool.active_gpu_sessions} GPU / ${pool.idle_ram_sessions} RAM`;
      el.inspPoolHits.textContent = String(pool.prefix_hits ?? 0);
      el.inspPoolSwaps.textContent = `${pool.swap_outs ?? 0} out / ${pool.swap_ins ?? 0} in`;
      const vMb = ((pool.gpu_vram_bytes ?? 0) / (1024 * 1024)).toFixed(2);
      const rMb = ((pool.cpu_ram_bytes ?? 0) / (1024 * 1024)).toFixed(2);
      el.inspPoolMem.textContent = `${vMb} MB / ${rMb} MB`;
    }

    el.sendBtn.disabled = !backendReady || Boolean(activeAbort);
  } catch {
    backendReady = false;
    el.headerStatus.textContent = 'Backend offline';
    el.headerStatus.className = 'header-status status-err';
    el.sendBtn.disabled = true;
  }
}

async function refreshTelemetryView() {
  try {
    const [plato, sparse, awake] = await Promise.all([fetchPlato(), fetchSparse(), fetchAwake()]);

    if (plato && typeof plato.t1_to_t2_unseen_cos === 'number') {
      setKvRows(el.platoTelemetry, [
        ['Teacher 1', 'SmolLM2-360M (d=960)'],
        ['Teacher 2', 'SmolLM2-135M (d=576)'],
        ['360M to 135M Unseen Cos', plato.t1_to_t2_unseen_cos.toFixed(4)],
        ['360M to 135M Unseen CKA', plato.t1_to_t2_unseen_cka.toFixed(4)],
        ['Layer-swap Top-5 flip', `${plato.t1_to_t2_swap_top5_pct.toFixed(1)}% (self ${plato.self_swap_top5_pct.toFixed(1)}%)`],
        ['Student alignment Cos', `${plato.student_before_cos.toFixed(3)} -> ${plato.student_after_cos.toFixed(3)}`],
        ['Student steps', plato.student_plato_steps],
      ]);
    } else {
      setKvRows(el.platoTelemetry, [['Status', 'Calibrating in background...']]);
    }

    setKvRows(el.sparseTelemetry, [
      ['Chat fast path (135M)', sparse.chat_fast_135m ?? 0],
      ['Chat escalated (360M)', sparse.chat_escalated_360m ?? 0],
      ['Math Cortex offloads', sparse.math_offloads ?? 0],
      ['Eval total requests', sparse.total ?? 0],
      ['Eval escalation rate', `${(sparse.escalation_pct ?? 0).toFixed(1)}%`],
    ]);

    if (awake && typeof awake.awake_steps_completed === 'number') {
      setKvRows(el.awakeTelemetry, [
        ['Awake RL steps', awake.awake_steps_completed],
        ['GRPO rollouts verified', awake.grpo_rollouts_verified],
        ['Local-ALICE syncs', awake.alice_local_syncs],
        ['Mistake replay buffer', awake.replay_mistakes_buffered],
        ['Unseen accuracy', `${awake.latest_unseen_algebra_acc.toFixed(1)}%`],
        ['Updated', `${awake.last_updated_secs_ago}s ago`],
      ]);
    } else {
      setKvRows(el.awakeTelemetry, [['Status', 'Training initial Carry-Chain Math Cortex...']]);
    }
  } catch (err) {
    setKvRows(el.platoTelemetry, [['Error', err.message]]);
  }
}

async function sendPrompt(text) {
  const trimmed = text.trim();
  if (!trimmed || !backendReady || activeAbort) return;

  history.push({ role: 'user', content: trimmed });
  appendMessageNode('user', trimmed);
  saveHistory();

  el.promptInput.value = '';
  autoResizeTextarea();

  const assistantNode = appendMessageNode('assistant', '', 'Routing...');
  let replyAccum = '';
  let lastRouteMeta = null;

  activeAbort = new AbortController();
  el.sendBtn.disabled = true;
  el.stopBtn.hidden = false;

  const payload = {
    session_id: sessionId,
    messages: history.map(({ role, content }) => ({ role, content })),
    mode: el.modeSelect.value,
    kv_cache: el.kvSelect.value,
    temperature: parseFloat(el.tempSelect.value),
    max_tokens: 180,
  };

  try {
    await streamChat(
      payload,
      {
        onRoute(routeData) {
          lastRouteMeta = routeData;
          updateInspectorRoute(routeData);
          const { label } = formatRouteLabel(routeData.route);
          const m = typeof routeData.margin === 'number' ? ` | margin ${routeData.margin.toFixed(2)}` : '';
          assistantNode.metaEl.textContent = `${label}${m} | streaming...`;
        },
        onToken(tok) {
          replyAccum += tok.text || '';
          assistantNode.bodyEl.textContent = replyAccum;
          el.messages.scrollTop = el.messages.scrollHeight;
        },
        onDone(done) {
          updateInspectorDone(done);
          const { label } = formatRouteLabel(done.route);
          const vramKb = done.vram_bytes > 0 ? ` | ${(done.vram_bytes / 1024).toFixed(0)} KB KV` : '';
          const metaStr = `${label} | ${done.tokens} tok @ ${done.tok_per_sec.toFixed(1)} tok/s | TTFT ${done.ttft_ms} ms${vramKb}`;
          assistantNode.metaEl.textContent = metaStr;
          history.push({ role: 'assistant', content: replyAccum, meta: metaStr });
          saveHistory();
        },
        onError(err) {
          assistantNode.bodyEl.textContent = `Error: ${err.error || 'generation failed'}`;
          assistantNode.metaEl.textContent = 'Request failed';
        },
      },
      activeAbort.signal,
    );
  } catch (err) {
    if (err.name === 'AbortError') {
      assistantNode.metaEl.textContent = 'Generation stopped';
      if (replyAccum.trim()) {
        history.push({ role: 'assistant', content: replyAccum.trim(), meta: 'Stopped early' });
        saveHistory();
      }
    } else {
      assistantNode.bodyEl.textContent = `Error: ${err.message}`;
      assistantNode.metaEl.textContent = 'Connection error';
    }
  } finally {
    activeAbort = null;
    el.stopBtn.hidden = true;
    el.sendBtn.disabled = !backendReady;
    pollStatus();
  }
}

function autoResizeTextarea() {
  el.promptInput.style.height = 'auto';
  el.promptInput.style.height = `${Math.min(el.promptInput.scrollHeight, 160)}px`;
}

// View switching
for (const tab of el.tabs) {
  tab.addEventListener('click', () => {
    const target = tab.dataset.view;
    for (const t of el.tabs) {
      t.setAttribute('aria-selected', String(t === tab));
    }
    for (const [name, sec] of Object.entries(el.views)) {
      sec.hidden = name !== target;
    }
    if (target === 'telemetry') {
      refreshTelemetryView();
    }
  });
}

el.chatForm.addEventListener('submit', (e) => {
  e.preventDefault();
  sendPrompt(el.promptInput.value);
});

el.promptInput.addEventListener('input', autoResizeTextarea);
el.promptInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendPrompt(el.promptInput.value);
  }
});

el.stopBtn.addEventListener('click', () => {
  if (activeAbort) activeAbort.abort();
});

el.clearChatBtn.addEventListener('click', () => {
  if (activeAbort) activeAbort.abort();
  history = [];
  sessionId = newSessionId();
  saveHistory();
  renderMessages();
});

el.starterList.addEventListener('click', (e) => {
  const btn = e.target.closest('.starter-link');
  if (btn && btn.dataset.prompt) {
    sendPrompt(btn.dataset.prompt);
  }
});

el.awakeStepBtn.addEventListener('click', async () => {
  el.awakeStepBtn.disabled = true;
  el.awakeStepBtn.textContent = 'Running step...';
  try {
    await triggerAwakeStep();
    await refreshTelemetryView();
    await pollStatus();
  } catch (err) {
    el.awakeStepBtn.textContent = err.message;
    setTimeout(() => { el.awakeStepBtn.textContent = 'Run Awake-TTT step'; }, 2500);
    el.awakeStepBtn.disabled = false;
    return;
  }
  el.awakeStepBtn.textContent = 'Run Awake-TTT step';
  el.awakeStepBtn.disabled = false;
});

renderMessages();
pollStatus();
setInterval(pollStatus, 4000);
