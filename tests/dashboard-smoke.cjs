const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const benchmark = require('../public/performance.json');

const weekButton = (page, week) => page.locator('#weekPills').getByRole('button', {
  name: new RegExp(`^Week ${week}\\b`),
});

async function checkWeekRequests(page) {
  const routePattern = '**/api/predictions?*';
  const grid = page.locator('#grid');
  for (const [status, message] of [
    [404, 'No predictions for this week yet.'],
    [503, 'Couldn’t load this week. Select it again to retry.'],
  ]) {
    const failWeek = route => new URL(route.request().url()).searchParams.get('week') === '2'
      ? route.fulfill({ status, json: {} }) : route.fallback();
    await page.route(routePattern, failWeek);
    await weekButton(page, 2).click();
    await grid.getByText(message, { exact: true }).waitFor();
    assert(await page.locator('#downloadBtn').isDisabled());
    await page.unroute(routePattern, failWeek);
  }

  let release;
  let start;
  const pending = new Promise(resolve => { start = resolve; });
  const held = new Promise(resolve => { release = resolve; });
  await page.route(routePattern, async route => {
    if (new URL(route.request().url()).searchParams.get('week') !== '2') return route.fallback();
    start();
    await held;
    await route.continue();
  });
  try {
    await weekButton(page, 2).click();
    await pending;
    const week3 = page.waitForResponse(result => result.url().includes('/api/predictions?week=3&'));
    await weekButton(page, 3).click();
    const games = (await (await week3).json()).predictions.length;
    const cards = grid.locator('.card-enter');
    await cards.first().waitFor();
    const firstCard = await cards.first().textContent();
    const late = page.waitForResponse(result => result.url().includes('/api/predictions?week=2&'));
    release();
    await (await late).finished();
    await page.waitForFunction(() => performance.getEntriesByType('resource').some(entry =>
      entry.name.includes('/api/predictions?week=2&') && entry.responseStatus === 200));
    assert.equal(await page.locator('#weekTitle').textContent(), 'Week 3');
    assert.equal(await cards.count(), games);
    assert.equal(await cards.first().textContent(), firstCard);
  } finally {
    release();
    await page.unroute(routePattern);
  }
}

async function testDashboard() {
  const channel = process.env.NFL_BROWSER_CHANNEL;
  const browser = await chromium.launch(channel ? { channel } : {});
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 900 }, timezoneId: 'America/Los_Angeles', locale: 'en-US',
    });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(process.argv[2], { waitUntil: 'domcontentloaded' });

    const probabilities = page.locator('#grid').getByText(/Away \d+% · Home \d+%/);
    await probabilities.first().waitFor();
    await weekButton(page, 1).click();
    await page.waitForFunction(() => document.getElementById('weekTitle').textContent === 'Week 1');
    await probabilities.first().waitFor();

    await page.getByText('Options', { exact: true }).click();
    const refreshed = page.waitForResponse(result => result.url().includes('/api/predictions?week=1&threshold=0.51'));
    await page.locator('#threshold').press('ArrowRight');
    assert((await refreshed).ok());
    await probabilities.first().waitFor();
    assert.equal(await page.locator('#thresholdLabel').textContent(), '0.51');
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.locator('#downloadBtn').click(),
    ]);
    assert.match(download.suggestedFilename(), /week1\.csv$/);
    assert.match(await fs.readFile(await download.path(), 'utf8'), /predicted_win_prob/);
    await page.locator('#sortSelect').selectOption('kickoff');
    const firstGame = await page.locator('#grid img').first().getAttribute('src');
    const response = await page.request.get(new URL('/api/predictions?week=1&threshold=0.51', page.url()).href);
    const { predictions } = await response.json();
    predictions.sort((a, b) => (a.kickoff ?? '').localeCompare(b.kickoff ?? ''));
    assert.equal(firstGame, `/logos/${predictions[0].away_team}.png`);
    assert.match(predictions[0].kickoff, /-04:00$/);
    if (!process.env.NFL_BROWSER_SKIP_MOCKS) await checkWeekRequests(page);

    await page.getByRole('link', { name: 'Model performance' }).click();
    await page.waitForFunction(count => document.querySelectorAll('#comparison tr').length === count,
      Object.keys(benchmark.results).length);
    const season = benchmark.seasons.at(-1);
    const games = benchmark.results.logistic_spread.season[season].games;
    await page.selectOption('#season', String(season));
    assert.equal(await page.locator('#comparison tr td').first().textContent(), String(games));
    await page.selectOption('#model', 'moneyline_no_vig');
    assert.equal(await page.locator('#bins tr').count(), benchmark.results.moneyline_no_vig.reliability.length);
    await page.getByText(/stored picks correct/).waitFor();

    await page.setViewportSize({ width: 390, height: 844 });
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    console.log('Passed dashboard navigation, probabilities, threshold, kickoff and sorting, CSV export, season filter and calibration.');
  } finally {
    await browser.close();
  }
}

testDashboard().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
