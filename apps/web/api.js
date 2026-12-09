// Clean typed API & SSE client for the ce-ml Rust backend

export async function fetchHealth() {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchInfo() {
  const res = await fetch('/api/info');
  if (!res.ok) throw new Error(`Info request failed (${res.status})`);
  return res.json();
}

export async function fetchPlato() {
  const res = await fetch('/api/plato');
  return res.json();
}

export async function fetchSparse() {
  const res = await fetch('/api/sparse');
  return res.json();
}

export async function fetchAwake() {
  const res = await fetch('/api/awake');
  return res.json();
}

export async function fetchPoolStats() {
  const res = await fetch('/api/pool/stats');
  if (!res.ok) return null;
  return res.json();
}

export async function triggerAwakeStep() {
  const res = await fetch('/api/awake/step', { method: 'POST', body: '{}' });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    throw new Error(err.error || `HTTP ${res.status}`);
  }
  return res.json();
}

/**
 * Streams a chat completion over Server-Sent Events (`POST /api/chat/stream`).
 * Callbacks: `{ onRoute, onToken, onDone, onError }`, plus optional AbortSignal.
 */
export async function streamChat(payload, { onRoute, onToken, onDone, onError }, signal) {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ error: `Server returned ${res.status}` }));
    throw new Error(err.error || `Server returned ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent = 'message';

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let splitIdx;
    while ((splitIdx = buffer.indexOf('\n\n')) !== -1) {
      const frame = buffer.slice(0, splitIdx);
      buffer = buffer.slice(splitIdx + 2);
      currentEvent = 'message';
      let dataStr = '';

      for (const line of frame.split('\n')) {
        if (line.startsWith('event:')) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataStr += line.slice(5).trim();
        }
      }
      if (!dataStr) continue;

      let parsed;
      try {
        parsed = JSON.parse(dataStr);
      } catch {
        continue;
      }

      if (currentEvent === 'route' && onRoute) onRoute(parsed);
      else if (currentEvent === 'token' && onToken) onToken(parsed);
      else if (currentEvent === 'done' && onDone) onDone(parsed);
      else if (currentEvent === 'error' && onError) onError(parsed);
    }
  }
}
