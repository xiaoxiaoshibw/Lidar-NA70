import { expect, test } from '@playwright/test';

test('Full-scope 2.5D SLAM showcase workbench: fixed/adaptive tracking, IMM forecasts, airborne 200m+ & evidence gallery (SYNTHETIC)', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', err => errors.push(err.message));

  const basePath = process.env.NA70_E2E_BASE_URL?.includes('5173') ? '/wire.html' : '/wire/';
  await page.goto(basePath);

  await expect(page.getByRole('heading', { name: '动态目标与细线全量感知工作台' })).toBeVisible();
  await expect(page.getByTestId('showcase-workbench')).toBeVisible();

  // Wait for default timeline KPI strip & 2.5D SLAM tactical map stage to appear
  await expect(page.getByTestId('showcase-kpi-strip')).toBeVisible({ timeout: 25000 });
  await expect(page.getByTestId('map-25d-stage')).toBeVisible();
  await expect(page.getByTestId('wire-telemetry-card')).toBeVisible();
  await expect(page.getByTestId('showcase-targets-panel')).toBeVisible();

  // Exercise 固定全景 / 可变跟细线 / 可变跟目标 camera modes
  await page.getByRole('button', { name: /可变 · 跟细线/ }).click();
  await expect(page.getByRole('button', { name: /可变 · 跟细线/ })).toHaveClass(/active/);
  await page.getByRole('button', { name: /固定全景/ }).click();
  await expect(page.getByRole('button', { name: /固定全景/ })).toHaveClass(/active/);

  // Switch to synthetic full-feature playground preset (always available without PCAPs)
  await page.getByRole('button', { name: /全要素合成基准/ }).click();
  await expect(page.getByText('IMM-EKF 三模型概率')).toBeVisible({ timeout: 25000 });
  await expect(page.getByText('多步刚体预测')).toBeVisible();

  // Click first dynamic target row to open deep 2.5D/3D target inspector
  const firstTarget = page.locator('.sc-target-row').first();
  await expect(firstTarget).toBeVisible({ timeout: 10000 });
  await firstTarget.click();
  await expect(page.getByTestId('selected-target-detail')).toBeVisible();

  // Switch into adaptive target follow mode
  await firstTarget.getByRole('button', { name: '可变跟踪' }).click();
  await expect(page.getByRole('button', { name: /可变 · 跟目标/ })).toHaveClass(/active/);

  // Toggle presentation mode on & off
  await page.getByRole('button', { name: '演示模式' }).click();
  await expect(page.locator('.sc-root.sc-presentation')).toBeVisible();
  await page.getByRole('button', { name: '退出演示' }).click();
  await expect(page.locator('.sc-root.sc-presentation')).toHaveCount(0);

  // Switch to Tab 2: Airborne 200 m+ obstacle avoidance simulation
  await page.getByRole('tab', { name: /机载 200m\+ 避障仿真/ }).click();
  await expect(page.getByTestId('avoidance-advisory-card')).toBeVisible({ timeout: 20000 });
  await expect(page.getByText('PERCEPTION_ADVISORY_ONLY_NOT_FLIGHT_CERTIFIED').first()).toBeVisible();
  await expect(page.getByText(/P6:\s*COMPENSATED/)).toBeVisible();

  // Switch to Tab 3: Evidence & HD Video Gallery
  await page.getByRole('tab', { name: /全量评测与视频对照/ }).click();
  await expect(page.getByTestId('evidence-gallery')).toBeVisible({ timeout: 15000 });
  await expect(page.getByText('诚实未验收项声明')).toBeVisible();

  expect(errors).toEqual([]);
});
