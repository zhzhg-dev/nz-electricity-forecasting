const test = require('node:test');
const assert = require('node:assert/strict');
const {readState, viewURL, describeDay, sampleDays, stamp, signalRows, signalCSV} = require('../showcase/replay.js');
const {days} = require('../showcase/archive.json');
const replay = require('../showcase/replay.json');
const base = 'https://example.org/nz-electricity-forecasting/';
const stateFor = url => readState(url, days, replay.thresholds);

test('gap and signal round-trip alongside the forecast and warning state', () => {
  for (const signal of ['bias100','noise50','noise100','oracle']) {
    for (const {gap_hours} of replay.nowcast) {
      const current = stateFor(new URL(base+'?slot=4&threshold=10&signal='+signal+'&gap='+gap_hours));
      const link = viewURL(new URL(base),current,'signal');
      assert.equal(link.hash,'#signal');
      assert.deepEqual(stateFor(link),current);
      assert.equal(current.gap || 9,gap_hours);
      assert.equal(current.scenario || 'noise50',signal);
    }
  }
  assert.deepEqual(stateFor(new URL(base+'?signal=constructor&gap=7')),stateFor(new URL(base)));
});

test('six public scenario rows share one reference; bias reverses each change', () => {
  const noisy = signalRows(replay.nowcast,'noise50'), biased = signalRows(replay.nowcast,'bias100');
  assert.equal(noisy.length,6);
  assert.ok(noisy.every((r,i)=>r.delta<0 && biased[i].delta>0 && r.p50_mae_mw===biased[i].p50_mae_mw));
  assert.throws(()=>signalRows(replay.nowcast,'constructor'));
  for (const scenario of ['noise50','noise100','bias100','oracle']) {
    const lines = signalCSV(replay.nowcast,scenario).trim().split('\r\n');
    assert.equal(lines.length,7);
    assert.equal(lines[0].includes('noise50_low_mw'),scenario==='noise50');
    assert.ok(lines[0].includes(scenario+'_mae_mw'));
    lines.slice(1).forEach((line,i)=>{
      const fields = line.split(',').map(Number);
      assert.ok(fields.every(Number.isFinite));
      assert.equal(fields[0],replay.nowcast[i].gap_hours);
      assert.ok(Math.abs(fields.at(-1)-(fields[5]-fields[4]))<1e-6);
    });
  }
});

test('all 16,008 half-hours round-trip without dropping the project path', () => {
  let count = 0;
  for (const [day, rows] of Object.entries(days)) {
    rows.forEach((_, slot) => {
      const state = {day,slot,compare:slot%2===0,threshold:slot%3===0?'20':'10'};
      const url = viewURL(new URL(base+'?unrelated=1'), state, 'forecast');
      assert.equal(url.pathname, '/nz-electricity-forecasting/');
      assert.equal(url.hash, '#forecast');
      assert.ok(!url.searchParams.has('unrelated'));
      assert.deepEqual(stateFor(url), state);
      count++;
    });
  }
  assert.equal(count, 16008);
});

test('bad or incomplete links fall back to a valid day, peak and 20% rule', () => {
  assert.deepEqual(stateFor(new URL(base+'?day=constructor&slot=-5&threshold=0')),
    {day:'2026-07-01',slot:null,compare:true,threshold:'20'});
  for (const invalid of ['nan','-1','46','4.5','']) {
    assert.equal(stateFor(new URL(base+'?day=2026-09-27&slot='+invalid)).slot,null);
  }
});

test('fallback examples agree with full days and the two 02:00 readings are distinct', () => {
  const examples = sampleDays(replay.days);
  for (const [date,rows] of Object.entries(examples)) assert.deepEqual(rows,days[date]);
  const june = examples['2026-06-03'];
  const {peak,modelError,baseError} = describeDay(june);
  assert.equal(peak,36);
  assert.equal(modelError.toFixed(1),'41.3');
  assert.equal(baseError.toFixed(1),'50.9');
  assert.equal(stamp(days['2026-04-05'][4]),'02:00 NZDT');
  assert.equal(stamp(days['2026-04-05'][6]),'02:00 NZST');
});
