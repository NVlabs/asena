// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

window.floorAlignment = (() => {
  let sending = false, errorUntil = 0;
  const demo = new URLSearchParams(location.search).has('demo');
  const button = () => document.getElementById('flooralignbtn');
  const note = () => document.getElementById('flooralignstatus');
  function paint(reply, force = false) {
    if (!force && (sending || Date.now() < errorUntil)) return;
    const b = button(), n = note();
    if (!b || !n) return;
    if (demo) { b.disabled = true; n.textContent = 'Floor alignment unavailable in demo.'; return; }
    const a = reply && reply.status === 'ok' ? reply.alignment : null;
    const running = a && ['collecting', 'fitting'].includes(a.state);
    b.disabled = !!running || sending;
    b.textContent = running ? 'ALIGNING…' : 'ALIGN FLOOR';
    if (!a) {
      n.textContent = (reply && reply.message) || 'Floor alignment status unavailable.';
      if (reply && reply.alignment && reply.alignment.values) {
        n.textContent += ' · Previous alignment remains in use.';
      }
      n.style.color = 'var(--amb)';
      return;
    }
    const labels = {uncalibrated: 'Not aligned this session', collecting: 'Collecting fresh scans',
      fitting: 'Fitting the floor', aligned: 'Floor aligned', failed: 'Alignment refused'};
    let text = labels[a.state] || a.state || 'Unknown alignment state';
    if (a.message) text += ' · ' + a.message;
    const v = a.values;
    if (a.state === 'failed') text += v ? ' · Previous alignment remains in use.' : ' · No alignment applied.';
    if (a.state === 'aligned' && v) {
      text += ` · roll ${Number(v.roll_deg).toFixed(2)}° · pitch ${Number(v.pitch_deg).toFixed(2)}° · height ${Number(v.tz).toFixed(3)} m`;
    }
    const f = a.fit;
    if (f && Number.isFinite(f.rms_mm)) text += ` · floor RMS ${f.rms_mm.toFixed(1)} mm`;
    n.textContent = text;
    n.style.color = a.state === 'aligned' ? 'var(--grn)' : a.state === 'failed' ? 'var(--red)' : 'var(--dim)';
  }
  async function refresh() {
    if (demo) { paint(null, true); return; }
    try {
      const r = await fetch('/api/floorfit', {cache: 'no-store', signal: AbortSignal.timeout(4000)});
      paint(await r.json());
    } catch (e) { paint({status: 'error', message: 'Floor alignment status unavailable: ' + e}); }
  }
  async function start() {
    if (sending || demo) return;
    sending = true; errorUntil = 0;
    if (button()) { button().disabled = true; button().textContent = 'REQUESTING…'; }
    if (note()) note().textContent = 'Requesting floor alignment… keep standing still.';
    let reply;
    try {
      for (let attempt = 0; attempt < 2; attempt++) {
        const r = await fetch('/api/floorfit', {method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({values: {apply: 1}, token: sessionStorage.getItem('gate_token') || ''}),
          signal: AbortSignal.timeout(4000)});
        reply = await r.json();
        if (reply.error !== 'auth' || attempt > 0) break;
        const token = prompt('gate token (printed by `just groot-up`):');
        if (!token) break;
        sessionStorage.setItem('gate_token', token.trim());
      }
    } catch (e) {
      reply = {status: 'error', message: 'Request not confirmed; check alignment status before retrying. ' + e};
    } finally { sending = false; }
    if (!reply || reply.status !== 'ok') errorUntil = Date.now() + 8000;
    paint(reply, true);
  }
  return {paint, start, refresh};
})();
window.floorAlignment.refresh();
