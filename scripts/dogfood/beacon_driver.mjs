#!/usr/bin/env node
/**
 * Isolated Beacon Electron driver for the Dogfood Audit Harness.
 *
 * Hard isolation rules:
 * - Launches the built Beacon Electron binary from `--beacon-dir` with an
 *   explicit scratch `--user-data-dir` and `--use-mock-keychain` (never touches
 *   the real Beacon profile or macOS login Keychain).
 * - Connects strictly to the disposable loopback test daemon (`127.0.0.1`).
 * - Captures PNG screenshots, DOM evidence, and every `console.error` /
 *   uncaught exception via CDP (Node 22+ built-in WebSocket + fetch; zero extra deps).
 */
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join, resolve } from 'node:path'
import net from 'node:net'

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function parseArgs(argv) {
  const out = {}
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (!a.startsWith('--')) continue
    const key = a.slice(2)
    const next = argv[i + 1]
    if (!next || next.startsWith('--')) {
      out[key] = true
    } else {
      out[key] = next
      i++
    }
  }
  return out
}

async function freePort() {
  return new Promise((resolvePort, reject) => {
    const srv = net.createServer()
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address()
      const port = typeof addr === 'object' && addr ? addr.port : 0
      srv.close(() => resolvePort(port))
    })
    srv.on('error', reject)
  })
}

function electronBinary(beaconDir) {
  const candidates =
    process.platform === 'darwin'
      ? [join(beaconDir, 'node_modules/electron/dist/Electron.app/Contents/MacOS/Electron')]
      : [join(beaconDir, 'node_modules/electron/dist/electron')]
  for (const c of candidates) {
    if (existsSync(c)) return c
  }
  throw new Error(`Electron binary not found under ${beaconDir}/node_modules/electron/dist`)
}

function assertSafeUserData(dir) {
  const resolved = resolve(dir)
  const home = resolve(homedir())
  if (resolved === '/' || resolved === home) {
    throw new Error(`Refusing unsafe Beacon userData dir: ${resolved}`)
  }
  const realBeacon = resolve(join(home, 'Library/Application Support/beacon-desktop'))
  const realLinux = resolve(join(home, '.config/beacon-desktop'))
  const realProm = resolve(join(home, '.prometheus'))
  for (const forbidden of [realBeacon, realLinux, realProm]) {
    if (resolved === forbidden || resolved.startsWith(forbidden + '/')) {
      throw new Error(`Refusing unsafe Beacon userData dir: ${resolved}`)
    }
  }
  mkdirSync(resolved, { recursive: true })
  return resolved
}

async function waitForJson(url, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url)
      if (res.ok) return await res.json()
    } catch {}
    await sleep(150)
  }
  throw new Error(`Timed out waiting for CDP endpoint ${url}`)
}

class CdpSession {
  constructor(ws) {
    this.ws = ws
    this.nextId = 1
    this.pending = new Map()
    this.consoleErrors = []
    this.pageErrors = []
    const rejectAll = (reason) => {
      for (const { reject } of this.pending.values()) {
        reject(new Error(reason))
      }
      this.pending.clear()
    }
    ws.addEventListener('close', () => rejectAll('CDP WebSocket closed'))
    ws.addEventListener('error', () => rejectAll('CDP WebSocket error'))
    ws.addEventListener('message', (ev) => {
      let msg
      try {
        msg = JSON.parse(String(ev.data))
      } catch {
        return
      }
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id)
        this.pending.delete(msg.id)
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)))
        else resolve(msg.result)
        return
      }
      if (msg.method === 'Runtime.consoleAPICalled' && msg.params?.type === 'error') {
        const text = (msg.params.args || []).map((a) => a.value ?? a.description ?? '').join(' ').trim()
        if (text) this.consoleErrors.push(text)
      }
      if (msg.method === 'Runtime.exceptionThrown') {
        const ex = msg.params?.exceptionDetails
        const text = ex?.exception?.description || ex?.text || 'uncaught exception'
        this.pageErrors.push(text)
      }
    })
  }

  static async connect(wsUrl) {
    const ws = new WebSocket(wsUrl)
    await new Promise((resolveOpen, reject) => {
      ws.addEventListener('open', resolveOpen, { once: true })
      ws.addEventListener('error', (e) => reject(new Error(`CDP WS error: ${e.message || 'failed'}`)), { once: true })
    })
    const sess = new CdpSession(ws)
    await sess.send('Runtime.enable')
    await sess.send('Page.enable')
    return sess
  }

  send(method, params = {}) {
    const id = this.nextId++
    return new Promise((resolveReq, rejectReq) => {
      this.pending.set(id, { resolve: resolveReq, reject: rejectReq })
      this.ws.send(JSON.stringify({ id, method, params }))
    })
  }

  async evaluate(expression) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise: true,
      returnByValue: true
    })
    if (res?.exceptionDetails) {
      throw new Error(res.exceptionDetails.exception?.description || res.exceptionDetails.text || 'evaluate error')
    }
    return res?.result?.value
  }

  async screenshot(path) {
    const res = await this.send('Page.captureScreenshot', { format: 'png' })
    if (res?.data) {
      writeFileSync(path, Buffer.from(res.data, 'base64'))
      return true
    }
    return false
  }

  close() {
    try {
      this.ws.close()
    } catch {}
  }
}

async function waitFor(fn, pred, timeoutMs = 15000, stepMs = 150) {
  const deadline = Date.now() + timeoutMs
  let last
  while (Date.now() < deadline) {
    try {
      last = await fn()
      if (pred(last)) return last
    } catch {}
    await sleep(stepMs)
  }
  return last
}

async function clickBy(cdp, finderExpr) {
  const at = await cdp.evaluate(`(() => {
    const el = (${finderExpr})();
    if (!el) return null;
    el.scrollIntoView({ block: 'center' });
    const r = el.getBoundingClientRect();
    if (r.width === 0 || r.height === 0) return null;
    const x = r.left + r.width / 2;
    const y = r.top + r.height / 2;
    const hit = document.elementFromPoint(x, y);
    return { x, y, hit: !!hit && (hit === el || el.contains(hit)) };
  })()`)
  if (!at?.hit) return false
  for (const type of ['mousePressed', 'mouseReleased']) {
    await cdp.send('Input.dispatchMouseEvent', { type, x: at.x, y: at.y, button: 'left', clickCount: 1 })
  }
  return true
}

const railFinder = (label) =>
  `() => [...document.querySelectorAll('nav[aria-label="Views"] button, nav[aria-label="Views"] a')].find((b) => b.offsetParent && b.innerText.trim() === ${JSON.stringify(label)}) ?? null`

const tabFinder = (label) =>
  `() => {
    const match = (b) => b.offsetParent && b.innerText.trim() === ${JSON.stringify(label)};
    const inLeftNav = [...document.querySelectorAll('nav[aria-label="Configuration sections"] button, nav[aria-label="Coding"] button')].find(match);
    if (inLeftNav) return inLeftNav;
    return [...document.querySelectorAll('button, [role="tab"]')].find((b) => {
      if (!b.offsetParent || b.closest('nav[aria-label="Views"]')) return false;
      const r = b.getBoundingClientRect();
      return r.top > 30 && r.top < 360 && b.innerText.trim() === ${JSON.stringify(label)};
    }) ?? null;
  }`

async function setShowEverything(cdp, want) {
  await cdp.evaluate(`window.dispatchEvent(new Event('beacon:open-settings'))`)
  const boxExpr = `[...document.querySelectorAll('[role="dialog"] label')].find((l) => l.textContent && l.textContent.includes('Show everything'))?.querySelector('input[type="checkbox"]')`
  const ready = await waitFor(() => cdp.evaluate(`Boolean(${boxExpr})`), (v) => v === true, 8000)
  if (!ready) return false
  const current = await cdp.evaluate(`Boolean((${boxExpr}).checked)`)
  if (current !== want) {
    await cdp.evaluate(`(${boxExpr}).click()`)
    await sleep(350)
  }
  // Close settings dialog via Escape or Close button
  await cdp.evaluate(`(() => {
    const btn = [...document.querySelectorAll('[role="dialog"] button')].find((b) => /close|done/i.test(b.innerText || b.getAttribute('aria-label') || ''));
    if (btn) btn.click();
    else window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }));
  })()`)
  await sleep(300)
  return true
}

async function launchBeacon({ beaconDir, userDataDir, restPort, wsPort, token }) {
  const safeUserData = assertSafeUserData(userDataDir)
  const bin = electronBinary(beaconDir)
  const cdpPort = await freePort()

  const secretSubstrings = ['TOKEN', 'SECRET', 'API_KEY', 'APIKEY', 'PASSWORD', 'PASSWD', 'PRIVATE_KEY', 'CREDENTIAL', 'COOKIE', 'AUTH']
  const stripPrefixes = [
    'BEACON_', 'PROMETHEUS_', 'OPENAI_', 'ANTHROPIC_', 'GEMINI_', 'GOOGLE_API', 'OPENROUTER_',
    'XAI_', 'MISTRAL_', 'GROQ_', 'TOGETHER_', 'TELEGRAM_', 'SLACK_', 'DISCORD_', 'ANTIGRAVITY_',
    'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'
  ]
  const env = {}
  for (const [k, v] of Object.entries(process.env)) {
    if (stripPrefixes.some((p) => k.startsWith(p))) continue
    const ku = k.toUpperCase()
    if (secretSubstrings.some((s) => ku.includes(s))) continue
    env[k] = v
  }
  const isoHome = join(safeUserData, 'home')
  const isoTmp = join(safeUserData, 'tmp')
  const isoProm = join(isoHome, '.prometheus')
  for (const d of [
    isoHome,
    isoTmp,
    isoProm,
    join(isoProm, 'pairing'),
    join(isoHome, '.config'),
    join(isoHome, '.local/share'),
    join(isoHome, '.cache'),
    join(isoHome, '.local/state')
  ]) {
    mkdirSync(d, { recursive: true })
  }
  env.HOME = isoHome
  env.TMPDIR = isoTmp
  env.XDG_CONFIG_HOME = join(isoHome, '.config')
  env.XDG_DATA_HOME = join(isoHome, '.local/share')
  env.XDG_CACHE_HOME = join(isoHome, '.cache')
  env.XDG_STATE_HOME = join(isoHome, '.local/state')
  env.PROMETHEUS_CONFIG_DIR = isoProm
  env.PROMETHEUS_DATA_DIR = join(isoProm, 'data')
  env.PROMETHEUS_LOCAL_PAIRING_DIR = join(isoProm, 'pairing')
  env.NO_PROXY = '127.0.0.1,localhost,::1'
  env.no_proxy = '127.0.0.1,localhost,::1'
  env.BEACON_GATEWAY_HOST = '127.0.0.1'
  env.BEACON_GATEWAY_API_PORT = String(restPort)
  env.BEACON_GATEWAY_WS_PORT = String(wsPort)
  env.ELECTRON_DISABLE_SECURITY_WARNINGS = 'true'

  const launchArgs = [
    beaconDir,
    `--remote-debugging-port=${cdpPort}`,
    `--user-data-dir=${safeUserData}`,
    '--use-mock-keychain',
    '--password-store=basic',
    '--no-proxy-server'
  ]
  if (process.platform === 'linux') {
    launchArgs.push('--no-sandbox', '--disable-gpu')
  }

  const stderrLines = []
  const child = spawn(bin, launchArgs, { env, detached: true, stdio: ['ignore', 'pipe', 'pipe'] })
  child.stderr.on('data', (chunk) => {
    const s = chunk.toString('utf8').trim()
    if (s) stderrLines.push(s)
  })

  const killGroup = (sig) => {
    try {
      process.kill(-child.pid, sig)
    } catch {
      try {
        child.kill(sig)
      } catch {}
    }
  }
  const onSignal = () => {
    killGroup('SIGKILL')
    process.exit(143)
  }
  process.once('SIGTERM', onSignal)
  process.once('SIGINT', onSignal)

  const cleanup = async () => {
    process.removeListener('SIGTERM', onSignal)
    process.removeListener('SIGINT', onSignal)
    if (child.exitCode === null) {
      killGroup('SIGTERM')
      await sleep(800)
      if (child.exitCode === null) {
        killGroup('SIGKILL')
      }
    }
  }

  try {
    const targets = await waitFor(
      () => waitForJson(`http://127.0.0.1:${cdpPort}/json/list`, 3000),
      (list) => Array.isArray(list) && list.some((t) => t.type === 'page' && t.webSocketDebuggerUrl),
      25000,
      250
    )
    const pageTarget = Array.isArray(targets)
      ? targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl)
      : null
    if (!pageTarget) {
      throw new Error(`No Electron renderer page target found (stderr: ${stderrLines.slice(-5).join(' | ')})`)
    }
    const cdp = await CdpSession.connect(pageTarget.webSocketDebuggerUrl)

    // Wait for window.beacon preload bridge
    const hasBridge = await waitFor(() => cdp.evaluate('Boolean(window.beacon && window.beacon.setup)'), (v) => v === true, 15000)
    if (!hasBridge) throw new Error('window.beacon preload bridge did not appear')

    // Save connection into scratch mock keychain and wait for live connection
    const saveRes = await cdp.evaluate(
      `window.beacon.setup.save({ address: '127.0.0.1', apiPort: ${Number(restPort)}, wsPort: ${Number(wsPort)}, token: ${JSON.stringify(token)} })`
    )
    const connState = await waitFor(
      () => cdp.evaluate('window.beacon.connection.status()'),
      (s) => s && s.state === 'connected',
      15000,
      200
    )
    return { child, cdp, cleanup, saveRes, connState }
  } catch (err) {
    await cleanup()
    throw err
  }
}

async function runWalkthrough(args) {
  const screenshotsDir = args['screenshots-dir'] ? resolve(args['screenshots-dir']) : null
  if (screenshotsDir) mkdirSync(screenshotsDir, { recursive: true })
  const screenshots = []
  const snap = async (cdp, name) => {
    if (!screenshotsDir) return
    const p = join(screenshotsDir, name)
    if (await cdp.screenshot(p)) screenshots.push(p)
  }

  const { cdp, cleanup, connState } = await launchBeacon({
    beaconDir: resolve(args['beacon-dir']),
    userDataDir: args['user-data-dir'],
    restPort: args['rest-port'],
    wsPort: args['ws-port'],
    token: args.token
  })

  try {
    // 1. Verify Everyday mode hides owner-only views (fresh profile starts in Everyday mode)
    await setShowEverything(cdp, false)
    await sleep(600)
    const everydayRail = await cdp.evaluate(
      `[...document.querySelectorAll('nav[aria-label="Views"] button, nav[aria-label="Views"] a')].filter((b) => b.offsetParent).map((b) => b.innerText.trim())`
    )
    await snap(cdp, '01-everyday-mode.png')
    const everydayHiddenOk =
      Array.isArray(everydayRail) &&
      !everydayRail.includes('Coding') &&
      !everydayRail.includes('Activity') &&
      !everydayRail.includes('Mission')

    // 2. Switch to Full mode and walk every owner view
    const switchedFull = await setShowEverything(cdp, true)
    await sleep(800)
    const fullRail = await cdp.evaluate(
      `[...document.querySelectorAll('nav[aria-label="Views"] button, nav[aria-label="Views"] a')].filter((b) => b.offsetParent).map((b) => b.innerText.trim())`
    )

    const views = [
      { key: 'mission', nav: ['Mission'], shot: '02-mission.png' },
      { key: 'chats', nav: ['Chats'], shot: '03-chats.png' },
      { key: 'coding-run', nav: ['Coding', 'Run'], shot: '04-coding-run.png' },
      { key: 'coding-handoffs', nav: ['Coding', 'Handoffs'], shot: '05-coding-handoffs.png' },
      { key: 'coding-blackboard', nav: ['Coding', 'Blackboard'], shot: '06-coding-blackboard.png' },
      { key: 'activity-status', nav: ['Activity', 'Status'], shot: '07-activity-status.png' },
      { key: 'activity-bots', nav: ['Bots'], fallbackNav: ['Activity', 'Bots'], shot: '08-activity-bots.png' },
      { key: 'workspace-files', nav: ['Workspace', 'Files'], shot: '09-workspace-files.png' },
      { key: 'workspace-checkpoints', nav: ['Workspace', 'Checkpoints'], shot: '10-workspace-checkpoints.png' },
      { key: 'workspace-skills', nav: ['Workspace', 'Skills'], shot: '10b-workspace-skills.png' },
      { key: 'config-grants', nav: ['Config', 'Grants'], shot: '11-config-grants.png' },
      { key: 'config-devices', nav: ['Config', 'Devices'], shot: '12-config-devices.png' },
      { key: 'config-appearance', nav: ['Config', 'Appearance'], shot: '12b-config-appearance.png' }
    ]

    const viewResults = []
    let botsText = ''
    let handoffsText = ''
    let blackboardText = ''
    let checkpointsText = ''

    for (const v of views) {
      let a = await clickBy(cdp, railFinder(v.nav[0]))
      await sleep(500)
      let b = a && v.nav[1] ? await clickBy(cdp, tabFinder(v.nav[1])) : a
      if (!(a && b) && v.fallbackNav) {
        a = await clickBy(cdp, railFinder(v.fallbackNav[0]))
        await sleep(500)
        b = a && v.fallbackNav[1] ? await clickBy(cdp, tabFinder(v.fallbackNav[1])) : a
      }
      await sleep(1400)
      const text = await cdp.evaluate(
        v.key === 'activity-bots'
          ? `document.body.innerText || ''`
          : `(document.querySelector('main') || document.body).innerText || ''`
      )
      const clean = String(text).replace(/\s+/g, ' ').trim()
      await snap(cdp, v.shot)
      if (v.key === 'activity-bots') botsText = clean
      if (v.key === 'coding-handoffs') handoffsText = clean
      if (v.key === 'coding-blackboard') blackboardText = clean
      if (v.key === 'workspace-checkpoints') checkpointsText = clean
      const hasOwnerNote = clean.includes('is for the owner of this Prometheus')
      viewResults.push({
        view: v.key,
        opened: Boolean(a && b),
        hasOwnerNote,
        textLength: clean.length,
        snippet: clean.slice(0, 180)
      })
    }

    // In Blackboard view, load the dogfood mission if repo & mission args were passed
    let blackboardMissionLoaded = false
    if (args['bb-repo'] && args['bb-mission']) {
      await clickBy(cdp, railFinder('Coding'))
      await sleep(400)
      await clickBy(cdp, tabFinder('Blackboard'))
      await sleep(800)
      await cdp.evaluate(`(() => {
        const inputs = [...document.querySelectorAll('input')].filter((i) => i.offsetParent);
        const setVal = (el, val) => {
          const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
          setter.call(el, val);
          el.dispatchEvent(new Event('input', { bubbles: true }));
          el.dispatchEvent(new Event('change', { bubbles: true }));
        };
        const findByLabel = (re) => {
          for (const lbl of document.querySelectorAll('label')) {
            if (re.test(lbl.textContent || '')) {
              const inp = lbl.querySelector('input') || (lbl.htmlFor && document.getElementById(lbl.htmlFor)) || lbl.parentElement?.querySelector('input');
              if (inp) return inp;
            }
          }
          return null;
        };
        const repoEl = findByLabel(/repository/i) || inputs.find((i) => /repo|path/i.test((i.placeholder || '') + ' ' + (i.getAttribute('aria-label') || ''))) || inputs[0];
        const missEl = findByLabel(/mission id/i) || inputs.find((i) => /mission|auth/i.test((i.placeholder || '') + ' ' + (i.getAttribute('aria-label') || ''))) || inputs[1];
        if (repoEl) setVal(repoEl, ${JSON.stringify(args['bb-repo'])});
        if (missEl) setVal(missEl, ${JSON.stringify(args['bb-mission'])});
      })()`)
      await sleep(300)
      await clickBy(
        cdp,
        `() => [...document.querySelectorAll('button')].find((b) => b.offsetParent && /load board|refresh/i.test(b.innerText)) ?? null`
      )
      await sleep(1200)
      blackboardText = String(await cdp.evaluate(`(document.querySelector('main') || document.body).innerText || ''`)).replace(/\s+/g, ' ').trim()
      blackboardMissionLoaded = blackboardText.includes(args['bb-mission'])
      await snap(cdp, '06b-blackboard-overlay-loaded.png')
    }

    const result = {
      ok: true,
      connected: connState?.state === 'connected',
      role: connState?.role ?? null,
      everydayRail,
      everydayHiddenOk,
      switchedFull,
      fullRail,
      views: viewResults,
      botsTextSnippet: botsText.slice(0, 2500),
      handoffsTextSnippet: handoffsText.slice(0, 600),
      blackboardTextSnippet: blackboardText.slice(0, 800),
      blackboardMissionLoaded,
      checkpointsTextSnippet: checkpointsText.slice(0, 300),
      consoleErrors: cdp.consoleErrors,
      pageErrors: cdp.pageErrors,
      screenshots
    }
    cdp.close()
    console.log(JSON.stringify(result))
  } finally {
    await cleanup()
  }
}

async function runApproveCritical(args) {
  const screenshotsDir = args['screenshots-dir'] ? resolve(args['screenshots-dir']) : null
  if (screenshotsDir) mkdirSync(screenshotsDir, { recursive: true })
  const { cdp, cleanup, connState } = await launchBeacon({
    beaconDir: resolve(args['beacon-dir']),
    userDataDir: args['user-data-dir'],
    restPort: args['rest-port'],
    wsPort: args['ws-port'],
    token: args.token
  })
  try {
    const reqId = args['request-id'] || ''
    const cardSelector = reqId
      ? `[data-approval-id="${reqId}"]`
      : '[data-approval-id]'
    const appeared = await waitFor(
      () => cdp.evaluate(`Boolean(document.querySelector(${JSON.stringify(cardSelector)}))`),
      (v) => v === true,
      20000,
      200
    )
    let screenshot = null
    if (appeared && screenshotsDir) {
      const p = join(screenshotsDir, 'scenario2-critical-approval.png')
      if (await cdp.screenshot(p)) screenshot = p
    }
    let clicked = false
    if (appeared) {
      // Wait past Beacon's approval-settle guard before clicking Approve once
      await sleep(2200)
      const findApproveBtn = `() => {
        const cards = [...document.querySelectorAll(${JSON.stringify(cardSelector)})];
        for (const card of cards) {
          const btn = [...card.querySelectorAll('button')].find((b) => b.offsetParent && !b.disabled && /approve once/i.test(b.innerText));
          if (btn) return btn;
        }
        return [...document.querySelectorAll('button')].find((b) => b.offsetParent && !b.disabled && /^approve once$/i.test(b.innerText.trim())) ?? null;
      }`
      clicked = await clickBy(cdp, findApproveBtn)
      await sleep(1000)
      const stillAfterMouse = await cdp.evaluate(
        `[...document.querySelectorAll('button')].some((b) => b.offsetParent && /^approve once$/i.test(b.innerText.trim()))`
      )
      if (stillAfterMouse) {
        // Fallback DOM click if macOS background window dropped the synthetic mouse event
        await cdp.evaluate(`(() => { const b = (${findApproveBtn})(); if (b) b.click(); })()`)
        await sleep(1000)
      }
    }
    const stillVisible = await cdp.evaluate(
      `[...document.querySelectorAll('button')].some((b) => b.offsetParent && /^approve once$/i.test(b.innerText.trim()))`
    )
    const result = {
      ok: Boolean(appeared && clicked && !stillVisible),
      connected: connState?.state === 'connected',
      appeared: Boolean(appeared),
      clicked: Boolean(clicked),
      resolvedInUi: Boolean(appeared && clicked && !stillVisible),
      screenshot,
      consoleErrors: cdp.consoleErrors,
      pageErrors: cdp.pageErrors
    }
    cdp.close()
    console.log(JSON.stringify(result))
  } finally {
    await cleanup()
  }
}

async function runScopedCheck(args) {
  const screenshotsDir = args['screenshots-dir'] ? resolve(args['screenshots-dir']) : null
  if (screenshotsDir) mkdirSync(screenshotsDir, { recursive: true })
  const { cdp, cleanup, connState } = await launchBeacon({
    beaconDir: resolve(args['beacon-dir']),
    userDataDir: args['user-data-dir'],
    restPort: args['rest-port'],
    wsPort: args['ws-port'],
    token: args.token
  })
  try {
    const role = await waitFor(
      async () => (await cdp.evaluate('window.beacon.connection.status()'))?.role ?? null,
      (r) => r === 'limited',
      15000,
      200
    )
    await setShowEverything(cdp, true)
    await sleep(600)
    const checks = []
    for (const [page, tab, fallback] of [
      ['Coding', 'Handoffs', null],
      ['Bots', null, ['Activity', 'Bots']],
      ['Config', 'Grants', null]
    ]) {
      let okNav = await clickBy(cdp, railFinder(page))
      await sleep(400)
      if (okNav && tab) okNav = await clickBy(cdp, tabFinder(tab))
      if (!okNav && fallback) {
        okNav = await clickBy(cdp, railFinder(fallback[0]))
        await sleep(400)
        if (okNav && fallback[1]) okNav = await clickBy(cdp, tabFinder(fallback[1]))
      }
      await sleep(1000)
      const text = String(await cdp.evaluate(`(document.querySelector('main') || document.body).innerText || ''`)).replace(/\s+/g, ' ').trim()
      checks.push({
        screen: tab ? `${page} › ${tab}` : page,
        showsOwnerOnlyNote: text.includes('is for the owner of this Prometheus'),
        hasRaw403: /HTTP 403|operator_only/i.test(text)
      })
    }
    let screenshot = null
    if (screenshotsDir) {
      const p = join(screenshotsDir, '13-scoped-owner-only-note.png')
      if (await cdp.screenshot(p)) screenshot = p
    }
    cdp.close()
    console.log(
      JSON.stringify({
        ok: role === 'limited' && checks.every((c) => c.showsOwnerOnlyNote && !c.hasRaw403),
        connected: connState?.state === 'connected',
        role,
        checks,
        screenshot,
        consoleErrors: cdp.consoleErrors,
        pageErrors: cdp.pageErrors
      })
    )
  } finally {
    await cleanup()
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  if (args.action === 'walkthrough') {
    await runWalkthrough(args)
  } else if (args.action === 'approve-critical') {
    await runApproveCritical(args)
  } else if (args.action === 'scoped-check') {
    await runScopedCheck(args)
  } else {
    throw new Error(`Unknown --action: ${args.action}`)
  }
}

main().catch((err) => {
  console.error(err instanceof Error ? err.stack || err.message : String(err))
  process.exit(1)
})
