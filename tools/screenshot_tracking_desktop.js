const { chromium } = require('D:/Code/radar/web/frontend/node_modules/playwright');

(async () => {
  const browser = await chromium.launch({
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
  });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  await page.goto('file:///D:/Code/radar/Plan/evidence/thin-wire/20261116-tracking-html/%E5%8D%95%E7%BA%BF%E8%B7%9F%E8%B8%AA%E5%9B%9E%E6%94%BE.html');
  await page.waitForTimeout(1200);
  await page.screenshot({ path: 'D:/Code/radar/Plan/evidence/thin-wire/20261116-tracking-html/preview-desktop.png', fullPage: false });
  await browser.close();
})();
