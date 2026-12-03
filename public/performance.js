'use strict';

const byId = (id) => document.getElementById(id);
const percent = (n) => `${(n * 100).toFixed(1)}%`;
const decimal = (n) => n == null ? '—' : n.toFixed(3);
const labels = {
  always_home: 'Always pick home',
  historical_win_pct: 'Historical win rate',
  elo: 'Elo',
  spread_favorite: 'Spread favorite',
  moneyline_no_vig: 'Moneyline, margin adjusted',
  logistic_football: 'Football logistic',
  logistic_football_team_stats: 'Football logistic with team stats',
  logistic_spread: 'Spread logistic',
  logistic_combined: 'Combined logistic',
  logistic_combined_tuned: 'Tuned combined logistic',
  production_recipe_replay: 'Dashboard recipe replay',
  random_forest: 'Random forest',
  gradient_boosting: 'Gradient boosting',
  xgboost: 'XGBoost',
  lightgbm: 'LightGBM',
  combined_calibration_raw: 'Calibration reference',
  combined_isotonic: 'Isotonic calibration',
  combined_platt: 'Platt calibration'
};

function addRow(body, label, values) {
  const row = body.insertRow();
  const heading = document.createElement('th');
  heading.scope = 'row';
  heading.textContent = label;
  row.append(heading);
  values.forEach(value => { row.insertCell().textContent = value; });
}

function renderReliability(bins) {
  const body = byId('bins');
  body.replaceChildren();
  bins.forEach(b => addRow(body, `${b.bin * 10}–${(b.bin + 1) * 10}%`,
    [b.games, percent(b.mean_probability), percent(b.observed_home_win_rate)]));

  const canvas = byId('reliability');
  const ctx = canvas.getContext('2d');
  const x = p => 53 + 440 * p;
  const y = p => 307 - 265 * p;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.font = '14px system-ui';
  ctx.fillStyle = '#d4d4d8';
  ctx.fillText('Observed home-win rate', 53, 22);
  ctx.fillText('Mean predicted home-win probability', 160, 346);
  for (let i = 0; i <= 4; i++) {
    const p = i / 4;
    ctx.strokeStyle = '#3f3f46';
    ctx.beginPath();
    ctx.moveTo(x(0), y(p));
    ctx.lineTo(x(1), y(p));
    ctx.stroke();
    ctx.fillText(`${i * 25}%`, 9, y(p) + 4);
    ctx.fillText(`${i * 25}%`, x(p) - 10, 327);
  }
  ctx.strokeStyle = '#a1a1aa';
  ctx.beginPath();
  ctx.moveTo(x(0), y(0));
  ctx.lineTo(x(1), y(1));
  ctx.stroke();
  ctx.fillStyle = '#86efac';
  bins.forEach(b => {
    ctx.beginPath();
    ctx.arc(x(b.mean_probability), y(b.observed_home_win_rate), 5, 0, 2 * Math.PI);
    ctx.fill();
  });
}

async function loadBenchmark() {
  try {
    const response = await fetch('/performance.json');
    if (!response.ok) throw new Error('Benchmark unavailable');
    const data = await response.json();
    const models = Object.keys(data.results);
    const season = byId('season');
    const model = byId('model');
    data.seasons.forEach(year => season.add(new Option(year, year)));
    models.forEach(name => model.add(new Option(labels[name] ?? name, name)));
    model.value = 'logistic_spread';
    const renderComparison = () => {
      const body = byId('comparison');
      body.replaceChildren();
      const stats = name => season.value ? data.results[name].season[season.value] : data.results[name].overall;
      [...models].sort((a, b) => stats(a).log_loss - stats(b).log_loss).forEach(name => {
        const m = stats(name);
        addRow(body, labels[name] ?? name,
          [m.games, percent(m.accuracy), decimal(m.roc_auc), decimal(m.log_loss), decimal(m.brier), decimal(m.ece)]);
      });
    };
    season.addEventListener('change', renderComparison);
    model.addEventListener('change', () => renderReliability(data.results[model.value].reliability));
    renderComparison();
    renderReliability(data.results[model.value].reliability);
    byId('status').textContent = `${data.seasons[0]}–${data.seasons.at(-1)} · Retrospective development benchmark`;
    byId('results').hidden = false;
  } catch {
    byId('status').textContent = 'Historical results are currently unavailable.';
  }
}

async function loadArchive() {
  try {
    const response = await fetch('/api/weeks');
    if (!response.ok) throw new Error('Dashboard record unavailable');
    const data = await response.json();
    const record = data.records.overall;
    byId('archive').textContent = record.graded
      ? `${data.season} · ${record.correct} of ${record.graded} stored picks correct (${percent(record.accuracy)}).`
        + (data.results_through ? ` Results through ${data.results_through}.` : '')
        + ' Older CSVs may lack a generation timestamp.'
      : 'There are no graded dashboard picks yet.';
  } catch {
    byId('archive').textContent = 'The dashboard record is currently unavailable.';
  }
}

loadBenchmark();
loadArchive();
