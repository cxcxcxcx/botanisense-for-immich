#!/usr/bin/env node
// Capture README / promo screenshots of a running BotaniSense instance
// with headless Chrome over raw CDP (Node >= 22: global WebSocket, no
// puppeteer/playwright needed).
//
//   node scripts/screenshots.mjs                         # shots from scripts/screenshots.json
//   node scripts/screenshots.mjs --base http://127.0.0.1:8765 --out docs/images
//   node scripts/screenshots.mjs --only browse-clusters
//   node scripts/screenshots.mjs --shot 'tulips=/?cluster_id=2#browse/content'
//
// Each shot in the spec: { name, path, width?, height?, scale?, quality?,
//   localStorage?: { key: value } (seeded before the page loads, e.g.
//   "plantae-legend-dismissed": "1", "botanisense:theme": "dark"),
//   actions?: [{ click: "<css selector>" } | { wait: ms } | { eval: "<js>" }] }
// Output: <out>/<name>.jpg (default out/screenshots/, so you can review
// before copying over docs/images/). Viewport defaults to 1600x1000 —
// the size of the original README images.
//
// The page is captured once the network has been quiet for --settle ms
// and every <img> in the viewport has finished loading.

import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function parseArgs(argv) {
  const a = { base: 'http://127.0.0.1:8765', out: join(ROOT, 'out/screenshots'),
              spec: join(ROOT, 'scripts/screenshots.json'), only: null, shots: [],
              settle: 1500, timeout: 45000,
              chrome: process.env.CHROME || '/usr/bin/google-chrome-stable' };
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i], v = () => argv[++i];
    if (k === '--base') a.base = v().replace(/\/$/, '');
    else if (k === '--out') a.out = resolve(v());
    else if (k === '--spec') a.spec = resolve(v());
    else if (k === '--only') a.only = new Set(v().split(','));
    else if (k === '--shot') { const [name, ...p] = v().split('='); a.shots.push({ name, path: p.join('=') }); }
    else if (k === '--settle') a.settle = Number(v());
    else if (k === '--chrome') a.chrome = v();
    else { console.error(`unknown argument ${k}`); process.exit(2); }
  }
  return a;
}

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function launchChrome(bin) {
  const profile = mkdtempSync(join(ROOT, 'out', '.chrome-shot-'));
  const proc = spawn(bin, [
    '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
    '--hide-scrollbars', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    'about:blank',
  ], { stdio: ['ignore', 'ignore', 'pipe'] });
  const wsUrl = await new Promise((res, rej) => {
    let buf = '';
    const t = setTimeout(() => rej(new Error('Chrome did not report a DevTools URL')), 20000);
    proc.stderr.on('data', d => {
      buf += d;
      const m = buf.match(/DevTools listening on (ws:\/\/\S+)/);
      if (m) { clearTimeout(t); res(m[1]); }
    });
    proc.on('exit', c => rej(new Error(`Chrome exited (${c})`)));
  });
  const exited = new Promise(r => proc.once('exit', r));
  const close = async () => {
    proc.kill('SIGTERM');
    await Promise.race([exited, sleep(5000)]);
    rmSync(profile, { recursive: true, force: true });
  };
  return { wsUrl, close };
}

function cdp(wsUrl) {
  const ws = new WebSocket(wsUrl);
  let id = 0;
  const pending = new Map(), listeners = [];
  ws.onmessage = ev => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { res, rej } = pending.get(m.id); pending.delete(m.id);
      m.error ? rej(new Error(m.error.message)) : res(m.result);
    } else if (m.method) listeners.forEach(f => f(m));
  };
  const ready = new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
  const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
    const msg = { id: ++id, method, params };
    if (sessionId) msg.sessionId = sessionId;
    pending.set(msg.id, { res, rej });
    ws.send(JSON.stringify(msg));
  });
  return { ready, send, on: f => listeners.push(f), close: () => ws.close() };
}

async function shoot(c, shot, opts) {
  const width = shot.width ?? 1600, height = shot.height ?? 1000;
  const { targetId } = await c.send('Target.createTarget', { url: 'about:blank' });
  const { sessionId } = await c.send('Target.attachToTarget', { targetId, flatten: true });
  const s = (m, p) => c.send(m, p, sessionId);
  await s('Page.enable'); await s('Network.enable'); await s('Runtime.enable');
  await s('Emulation.setDeviceMetricsOverride', {
    width, height, deviceScaleFactor: shot.scale ?? 1, mobile: false,
  });

  // Network-quiet tracking for this session.
  const inflight = new Set(); let lastActivity = Date.now();
  c.on(m => {
    if (m.sessionId !== sessionId) return;
    if (m.method === 'Network.requestWillBeSent') { inflight.add(m.params.requestId); lastActivity = Date.now(); }
    if (m.method === 'Network.loadingFinished' || m.method === 'Network.loadingFailed') {
      inflight.delete(m.params.requestId); lastActivity = Date.now();
    }
  });
  const evaluate = async expr => (await s('Runtime.evaluate', {
    expression: expr, awaitPromise: true, returnByValue: true,
  })).result.value;
  const settle = async () => {
    const t0 = Date.now();
    while (Date.now() - t0 < opts.timeout) {
      const imgsDone = await evaluate(`[...document.images].filter(i => {
        const r = i.getBoundingClientRect();
        return r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth && r.width > 0;
      }).every(i => i.complete)`);
      // Long-lived requests (the SSE event stream) never finish; only
      // require quiet, not an empty in-flight set beyond a couple.
      if (imgsDone && inflight.size <= 2 && Date.now() - lastActivity > opts.settle) return;
      await sleep(200);
    }
    console.warn(`  ${shot.name}: page did not settle in ${opts.timeout} ms (${inflight.size} requests open), capturing anyway`);
  };

  if (shot.localStorage) {
    await s('Page.addScriptToEvaluateOnNewDocument', {
      source: `for (const [k, v] of Object.entries(${JSON.stringify(shot.localStorage)})) localStorage.setItem(k, v);`,
    });
  }
  await s('Page.navigate', { url: opts.base + shot.path });
  await settle();
  for (const act of shot.actions ?? []) {
    if (act.click) {
      const ok = await evaluate(`(() => { const el = document.querySelector(${JSON.stringify(act.click)});
        if (!el) return false; el.scrollIntoView({block: 'center'}); el.click(); return true; })()`);
      if (!ok) throw new Error(`${shot.name}: no element matches ${act.click}`);
      await settle();
    } else if (act.wait) await sleep(act.wait);
    else if (act.eval) { await evaluate(act.eval); await settle(); }
  }
  const { data } = await s('Page.captureScreenshot', { format: 'jpeg', quality: shot.quality ?? 85 });
  const file = join(opts.out, `${shot.name}.jpg`);
  writeFileSync(file, Buffer.from(data, 'base64'));
  await c.send('Target.closeTarget', { targetId });
  return file;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  let shots = opts.shots.length ? opts.shots : JSON.parse(readFileSync(opts.spec, 'utf8')).shots;
  if (opts.only) shots = shots.filter(s => opts.only.has(s.name));
  if (!shots.length) { console.error('no shots selected'); process.exit(2); }
  mkdirSync(opts.out, { recursive: true });
  mkdirSync(join(ROOT, 'out'), { recursive: true });
  const health = await fetch(opts.base + '/api/health').catch(e => e);
  if (!(health instanceof Response) || !health.ok) {
    console.error(`${opts.base} is not answering /api/health — start the app first`); process.exit(1);
  }
  const chrome = await launchChrome(opts.chrome);
  const c = cdp(chrome.wsUrl);
  try {
    await c.ready;
    for (const shot of shots) console.log(`${shot.name}: ${await shoot(c, shot, opts)}`);
  } finally { c.close(); await chrome.close(); }
}

main().catch(e => { console.error(e); process.exit(1); });
