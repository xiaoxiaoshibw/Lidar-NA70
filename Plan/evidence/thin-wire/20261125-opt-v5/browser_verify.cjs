const fs = require('fs');
const path = require('path');
const { chromium } = require('../../../../web/frontend/node_modules/playwright');

const EVIDENCE_DIR = 'D:/Code/radar/Plan/evidence/thin-wire/20261125-opt-v5';
const WEB_URL = process.env.WEB_URL || 'http://127.0.0.1:8771/wire/';
const LIVE_URL = process.env.LIVE_URL || 'http://127.0.0.1:8799/';
const CHROME_PATH = 'C:/Program Files/Google/Chrome/Application/chrome.exe';

async function setRangeValue(locator, value) {
  await locator.evaluate((el, v) => {
    const setter = Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value').set;
    setter.call(el, String(v));
    el.dispatchEvent(new Event('input', { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }, value);
}

async function waitForStatusMatch(statusBar, regex, timeoutMs = 45000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const text = await statusBar.innerText();
    if (regex.test(text)) return text;
    await new Promise(r => setTimeout(r, 250));
  }
  const last = await statusBar.innerText();
  throw new Error(`Timeout waiting for ${regex}; last status text:\n${last}`);
}

(async () => {
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: ['--enable-unsafe-swiftshader', '--disable-gpu-sandbox'],
  });

  const report = {
    chrome_path: CHROME_PATH,
    web_url: WEB_URL,
    live_url: LIVE_URL,
    web_wire: { pageerrors: [], console_errors: [], http_errors: [], checks: {} },
    live_udp: { pageerrors: [], console_errors: [], http_errors: [], checks: {} },
  };

  try {
    // 1. Verify WebUI /wire/ with PlaygroundWireReplay (v5 auto-discovery + telemetry)
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    page.on('pageerror', e => report.web_wire.pageerrors.push(String(e)));
    page.on('console', msg => {
      if (msg.type() === 'error') report.web_wire.console_errors.push(msg.text());
    });
    page.on('response', res => {
      if (res.status() >= 400) report.web_wire.http_errors.push(`${res.status()} ${res.url()}`);
    });

    await page.goto(WEB_URL, { waitUntil: 'networkidle', timeout: 60000 });
    const statusBar = page.getByTestId('playground-status-bar');
    await statusBar.waitFor({ state: 'visible', timeout: 30000 });

    const pageIntro = await page.locator('section[aria-label="无先验操场细线统一核心追踪"] .rope-intro').innerText();
    report.web_wire.checks.evidence_banner = pageIntro;
    if (!pageIntro.includes('20261125-opt-v5')) {
      throw new Error(`Expected WebUI to auto-select 20261125-opt-v5, got: ${pageIntro}`);
    }

    const sessionSel = page.getByLabel('无先验录制会话');
    const frameSlider = page.getByLabel('无先验当前帧');

    const tracks = JSON.parse(fs.readFileSync(path.join(EVIDENCE_DIR, 'mode_a_dynamic', 'tracks.json'), 'utf8'));
    const pickMeasuredFrame = (sid, fallback, pred = null) => {
      const sess = (tracks.sessions || []).find(s => Number(s.session) === Number(sid));
      if (!sess || !Array.isArray(sess.track_rows)) return fallback;
      let rows = sess.track_rows.filter(u => u.status === 'MEASURED_CURRENT');
      if (pred) {
        const sub = rows.filter(pred);
        if (sub.length) rows = sub;
      }
      if (!rows.length) return fallback;
      return rows[Math.min(rows.length - 1, Math.floor(rows.length / 2))].frame;
    };

    const s9FarFrame = pickMeasuredFrame(9, 100, u => u.deskew_applied && u.window_policy_reason === 'DESKEW_FAR_SLOW');
    const s9FastFrame = pickMeasuredFrame(9, 360, u => u.deskew_applied && u.window_policy_reason === 'DESKEW_MEDIUM');
    const s2Frame = pickMeasuredFrame(2, 100, u => u.window_policy_reason === 'STATIC_NEAR');
    const s8Frame = pickMeasuredFrame(8, 120, u => u.window_policy_reason === 'STATIC_FAR');

    // Session 9 far-slow (14f DESKEW_FAR_SLOW + v5 sag telemetry + 120 m ground)
    await sessionSel.selectOption('9');
    await setRangeValue(frameSlider, s9FarFrame);
    const s9FarText = await waitForStatusMatch(statusBar, /MEASURED_CURRENT[\s\S]*垂度[\s\S]*去畸变远慢扩窗[\s\S]*可靠上限 120 m[\s\S]*已激活 \(14 帧/);
    await page.waitForTimeout(700);
    await page.screenshot({ path: path.join(EVIDENCE_DIR, 'browser_wire_s9_far14.png'), fullPage: false });
    report.web_wire.checks.s9_far = { frame: s9FarFrame, status_bar: s9FarText };

    // Session 9 fast/medium (10f DESKEW_MEDIUM)
    await setRangeValue(frameSlider, s9FastFrame);
    const s9FastText = await waitForStatusMatch(statusBar, /MEASURED_CURRENT[\s\S]*去畸变中速[\s\S]*已激活 \(10 帧/);
    await page.waitForTimeout(700);
    await page.screenshot({ path: path.join(EVIDENCE_DIR, 'browser_wire_s9_med10.png'), fullPage: false });
    report.web_wire.checks.s9_med = { frame: s9FastFrame, status_bar: s9FastText };

    // Session 1 (holdout empty field, must be NO_TARGET + 未锁定初捕)
    await sessionSel.selectOption('1');
    await setRangeValue(frameSlider, 350);
    const s1Text = await waitForStatusMatch(statusBar, /NO_TARGET[\s\S]*未锁定初捕/);
    await page.waitForTimeout(600);
    await page.screenshot({ path: path.join(EVIDENCE_DIR, 'browser_wire_s1.png'), fullPage: false });
    report.web_wire.checks.s1 = { frame: 350, status_bar: s1Text };

    // Session 2 (31 m near static 5f + ground leveling + live backend core recompute)
    await sessionSel.selectOption('2');
    await setRangeValue(frameSlider, s2Frame);
    await waitForStatusMatch(statusBar, /MEASURED_CURRENT[\s\S]*静止近距/);
    await page.getByLabel('地面配平（仅显示旋转）').check();
    await page.getByRole('button', { name: '后端核心复算当前窗' }).click();
    await page.getByText(/后端即时复算完成/).waitFor({ timeout: 60000 });
    const s2Text = await statusBar.innerText();
    await page.waitForTimeout(700);
    await page.screenshot({ path: path.join(EVIDENCE_DIR, 'browser_wire_s2.png'), fullPage: false });
    report.web_wire.checks.s2 = { frame: s2Frame, ground_leveled: true, recomputed: true, status_bar: s2Text };

    // Session 8 (82 m far static -> 15f 静止远距扩窗 + 120 m reliable ground)
    await page.getByLabel('地面配平（仅显示旋转）').uncheck();
    await sessionSel.selectOption('8');
    await setRangeValue(frameSlider, s8Frame);
    const s8Text = await waitForStatusMatch(statusBar, /MEASURED_CURRENT[\s\S]*15 帧[\s\S]*静止远距扩窗[\s\S]*可靠上限 120 m/);
    await page.waitForTimeout(700);
    await page.screenshot({ path: path.join(EVIDENCE_DIR, 'browser_wire_s8.png'), fullPage: false });
    report.web_wire.checks.s8 = { frame: s8Frame, status_bar: s8Text };

    await page.close();

    // 2. Verify Live UDP 2368 Viewer (with v5 multi-track, sag, ego_motion, E2E P50/P95)
    const livePage = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    livePage.on('pageerror', e => report.live_udp.pageerrors.push(String(e)));
    livePage.on('console', msg => {
      if (msg.type() === 'error') report.live_udp.console_errors.push(msg.text());
    });
    livePage.on('response', res => {
      if (res.status() >= 400) report.live_udp.http_errors.push(`${res.status()} ${res.url()}`);
    });

    await livePage.goto(LIVE_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
    const liveStart = Date.now();
    let liveTrackHeader = '';
    let liveTrackStats = '';
    let liveStats = '';
    while (Date.now() - liveStart < 45000) {
      liveTrackHeader = await livePage.locator('#trackHeader').innerText();
      liveTrackStats = await livePage.locator('#trackStats').innerText();
      liveStats = await livePage.locator('#stats').innerText();
      if (
        /MEASURED_CURRENT|PREDICTED_RECENT/.test(liveTrackHeader) &&
        /已收 [1-9]/.test(liveStats) &&
        /活跃目标：/.test(liveTrackStats) &&
        /E2E P50\/P95：/.test(liveTrackStats) &&
        /去畸变：/.test(liveTrackStats)
      ) {
        break;
      }
      await new Promise(r => setTimeout(r, 300));
    }
    if (!/MEASURED_CURRENT|PREDICTED_RECENT/.test(liveTrackHeader) || !/活跃目标：/.test(liveTrackStats)) {
      throw new Error(`Live UDP viewer check failed. header=${liveTrackHeader}, stats=${liveStats}, track=${liveTrackStats}`);
    }
    await livePage.waitForTimeout(600);
    await livePage.screenshot({ path: path.join(EVIDENCE_DIR, 'browser_live_udp.png'), fullPage: false });
    report.live_udp.checks.active_stream = {
      header: liveTrackHeader,
      stats: liveStats,
      track_stats: liveTrackStats,
    };

    await livePage.locator('#resetBg').click();
    let afterResetHeader = '';
    const resetStart = Date.now();
    while (Date.now() - resetStart < 10000) {
      afterResetHeader = await livePage.locator('#trackHeader').innerText();
      if (/BOOTSTRAP|已重置背景/.test(afterResetHeader)) break;
      await new Promise(r => setTimeout(r, 200));
    }
    report.live_udp.checks.reset_bg = { header_after_reset: afterResetHeader };
    if (!/BOOTSTRAP|已重置背景/.test(afterResetHeader)) {
      throw new Error(`Live UDP resetBg did not transition cleanly: ${afterResetHeader}`);
    }
    await livePage.close();
  } finally {
    await browser.close();
  }

  report.all_passed =
    report.web_wire.pageerrors.length === 0 &&
    report.web_wire.console_errors.length === 0 &&
    report.web_wire.http_errors.length === 0 &&
    report.live_udp.pageerrors.length === 0 &&
    report.live_udp.console_errors.length === 0 &&
    report.live_udp.http_errors.length === 0;

  fs.writeFileSync(
    path.join(EVIDENCE_DIR, 'browser.log'),
    JSON.stringify(report, null, 2),
    'utf8'
  );
  console.log(JSON.stringify({
    all_passed: report.all_passed,
    web_pageerrors: report.web_wire.pageerrors.length,
    web_console_errors: report.web_wire.console_errors.length,
    web_http_errors: report.web_wire.http_errors.length,
    live_pageerrors: report.live_udp.pageerrors.length,
    live_console_errors: report.live_udp.console_errors.length,
    live_http_errors: report.live_udp.http_errors.length,
    live_header: report.live_udp.checks.active_stream?.header,
  }, null, 2));

  if (!report.all_passed) {
    process.exitCode = 1;
  }
})().catch(err => {
  console.error(err);
  process.exitCode = 1;
});
