// Actual persisted fixed-station job, read-only browser check.
const { chromium, expect } = require('../web/frontend/node_modules/@playwright/test');
const fs = require('node:fs');
const path = require('node:path');
(async () => {
  const output = path.resolve(process.argv[2]);
  fs.mkdirSync(output, { recursive: true });
  const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=d3d11'] });
  const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.goto('http://127.0.0.1:8766/');
    await page.locator('.file-select').filter({ hasText: '20261111-162048-547700.pcap' }).click();
    await expect(page.getByLabel('选择建图结果')).toBeVisible();
    await page.getByLabel('选择建图结果').selectOption('d93fcb20-5695-44a7-be4e-a8b4797820fb');
    await expect(page.locator('.mapping-card')).toContainText('固定站位多会话');
    await expect(page.getByRole('button', { name: 'ODOMETRY', exact: true })).toBeDisabled();
    await expect(page.getByRole('button', { name: 'MAP', exact: true })).toBeEnabled();
    await page.getByRole('button', { name: 'MAP', exact: true }).click();
    await expect(page.locator('.canvas-meta')).toContainText('固定站位多会话');
    const metadata = await (await page.request.get('http://127.0.0.1:8766/api/mapping/jobs/d93fcb20-5695-44a7-be4e-a8b4797820fb/map')).json();
    await expect.poll(async () => Number((await page.getByTestId('point-count').innerText()).match(/显示 ([\d,]+)/)?.[1]?.replaceAll(',', '') || 0), { timeout: 60000 }).toBe(metadata.voxel_count);
    await expect(page.getByTestId('point-count')).toContainText(`地图分块 ${metadata.chunk_count} / ${metadata.chunk_count}`);
    await page.getByRole('button', { name: '全景', exact: true }).click();
    await page.screenshot({ path: path.join(output, 'station-map-ui.png'), fullPage: true });
    await page.getByRole('button', { name: '俯视', exact: true }).click();
    await expect.poll(async () => Number(await page.getByTestId('camera-state').getAttribute('data-polar'))).toBeLessThan(25);
    await page.screenshot({ path: path.join(output, 'station-map-top.png'), fullPage: true });
    fs.writeFileSync(path.join(output, 'validation.json'), JSON.stringify({ status: errors.length ? 'FAILED' : 'PASSED',
      page_errors: errors, job_id: 'd93fcb20-5695-44a7-be4e-a8b4797820fb', url: page.url(),
      read_only: true, odometry_disabled: true, actual_map_point_count_text: await page.getByTestId('point-count').innerText(),
      mapping_card_text: await page.locator('.mapping-card').innerText() }, null, 2));
    if (errors.length) throw new Error(errors.join('\n'));
  } catch (error) {
    await page.screenshot({ path: path.join(output, 'failure.png'), fullPage: true });
    fs.writeFileSync(path.join(output, 'failure.json'), JSON.stringify({ error: String(error), page_errors: errors }, null, 2));
    throw error;
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
