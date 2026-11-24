const { chromium } = require('D:/Code/radar/web/frontend/node_modules/playwright');

(async () => {
  const browser = await chromium.launch({
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
  });
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  await page.goto('file:///D:/Code/radar/Plan/evidence/thin-wire/20261116-tracking-html/%E5%8D%95%E7%BA%BF%E8%B7%9F%E8%B8%AA%E5%9B%9E%E6%94%BE.html');
  await page.waitForTimeout(1200);
  const state = () => page.evaluate(() => ({
    t: document.getElementById('video').currentTime,
    paused: document.getElementById('video').paused,
    posterHidden: document.getElementById('poster').classList.contains('hidden'),
    range: document.getElementById('range').textContent,
    state: document.getElementById('state').textContent,
    role: document.getElementById('role').textContent,
    frame: document.getElementById('frame').textContent,
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth,
  }));
  console.log('INITIAL', JSON.stringify(await state()));
  await page.screenshot({ path: 'D:/Code/radar/Plan/evidence/thin-wire/20261116-tracking-html/preview-mobile.png', fullPage: true });
  await page.click('#play');
  await page.waitForTimeout(1400);
  console.log('PLAY', JSON.stringify(await state()));
  await page.evaluate(() => { const v = document.getElementById('video'); v.pause(); v.currentTime = 46.3; });
  await page.waitForTimeout(300);
  console.log('END', JSON.stringify(await state()));
  await page.click('#restart');
  await page.waitForTimeout(300);
  console.log('RESTART', JSON.stringify(await state()));
  await page.click('#next');
  await page.waitForTimeout(200);
  console.log('NEXT', JSON.stringify(await state()));
  await page.click('#prev');
  await page.waitForTimeout(200);
  console.log('PREV', JSON.stringify(await state()));
  console.log('ERRORS', JSON.stringify(errors));
  await browser.close();
})();
