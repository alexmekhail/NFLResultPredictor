'use strict';

const byId = (id) => document.getElementById(id);
const percent = (n) => `${(n * 100).toFixed(1)}%`;
const decimal = (n) => n == null ? '—' : n.toFixed(3);
const shadowReport = 'https://raw.githubusercontent.com/alexmekhail/NFLResultPredictor/nfl-forecast-archive/report.json';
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
    models.filter(name => data.results[name].reliability.length)
      .forEach(name => model.add(new Option(labels[name] ?? name, name)));
    model.value = 'logistic_spread';
    const renderComparison = () => {
      const body = byId('comparison');
      body.replaceChildren();
      const stats = name => season.value ? data.results[name].season[season.value] : data.results[name].overall;
      [...models].sort((a, b) => (stats(a).log_loss ?? Infinity) - (stats(b).log_loss ?? Infinity)).forEach(name => {
        const m = stats(name);
        addRow(body, labels[name] ?? name, scoreCells(m));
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

function scoreCells(m) {
  return [m.games, percent(m.accuracy), decimal(m.roc_auc), decimal(m.log_loss),
    decimal(m.brier), decimal(m.ece)];
}

async function loadShadowReport() {
  const status = byId('shadowStatus');
  try {
    const response = await fetch(shadowReport, { signal: AbortSignal.timeout(8000) });
    if (response.status === 404) {
      status.textContent = 'No prospective comparison has been published yet.';
      return;
    }
    if (!response.ok) throw new Error('Shadow archive unavailable');
    const data = await response.json();
    if (data.schema !== 1 || data.season !== 2026) throw new Error('Unexpected archive schema');
    const matched = data.coverage.matched_games;
    const asOf = new Date(data.as_of_utc);
    status.textContent = matched
      ? `Archive updated ${asOf.toLocaleString()}.`
      : `No completed games with matched forecasts as of ${asOf.toLocaleString()}.`;
    const coverage = byId('shadowCoverage');
    const capture = data.latest_capture_coverage;
    const weeks = Object.keys(data.matched_by_week).length;
    coverage.textContent = `${matched} matched games across ${weeks} weeks · ${data.coverage.decisive_games_in_schedule} decisive results in the season schedule.`;
    if (capture.scheduled_games) {
      const missing = capture.missing_posted_spread ?? 0;
      const timing = capture.missing_comparable_champion_timing ?? 0;
      const official = capture.missing_official_pick ?? 0;
      coverage.textContent += ` Latest capture: ${capture.scheduled_games} scheduled, ${missing} without a posted spread, ${timing} without comparable champion timing, ${official} without an official pick.`;
    }
    coverage.hidden = false;
    byId('shadowRevisionLink').hidden = false;
    if (matched) {
      const names = { champion: 'Official 2026 champion', challenger: 'Experimental challenger' };
      for (const side of Object.keys(names)) {
        const scores = data.scores[side];
        addRow(byId('shadowComparison'), names[side], scoreCells(scores));
        addRow(byId('shadowConfidenceRows'), names[side], scores.confidence_counts);
        scores.reliability.forEach(bin => {
          addRow(byId('shadowBins'), `${names[side]} · ${bin.bin * 10}–${(bin.bin + 1) * 10}%`,
            [bin.games, percent(bin.mean_probability), percent(bin.observed_home_win_rate)]);
        });
      }
      const versions = byId('shadowVersions');
      versions.textContent = `Challenger: ${data.model_version}. Champion artifact IDs: ${data.scores.champion.versions.map(id => id.slice(0, 12)).join(', ')}.`;
      versions.hidden = false;
      byId('shadowScores').hidden = false;
      byId('shadowCalibration').hidden = false;
      byId('shadowConfidence').hidden = false;
    }
    const upcoming = data.upcoming.filter(game => Date.parse(game.kickoff_utc) > Date.now());
    upcoming.forEach(game => {
      addRow(byId('shadowGames'), `${game.away_team} at ${game.home_team}`,
        [game.week, new Date(game.kickoff_utc).toLocaleString(),
          new Date(game.published_at_utc).toLocaleString(),
          percent(1 - game.home_win_probability), percent(game.home_win_probability)]);
    });
    byId('shadowUpcoming').hidden = !upcoming.length;
  } catch {
    status.textContent = 'The shadow forecast archive is currently unavailable.';
  }
}

async function loadArchiveLinks() {
  try {
    const response = await fetch('/api/weeks?archives=1');
    if (!response.ok) throw new Error('Season archives unavailable');
    const data = await response.json();
    data.seasons.forEach(year => {
      const item = document.createElement('li');
      const link = document.createElement('a');
      link.href = `/?season=${encodeURIComponent(year)}`;
      link.textContent = `${year} official predictions`;
      item.append(link);
      byId('archiveSeasons').append(item);
    });
  } catch {
    byId('archiveSeasons').hidden = true;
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
loadArchiveLinks();
loadShadowReport();
