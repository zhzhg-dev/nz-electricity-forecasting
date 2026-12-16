const test = require('node:test');
const assert = require('node:assert/strict');
const {readState, viewURL, describeDay, sampleDays, stamp} = require('../showcase/replay.js');
const {days} = require('../showcase/archive.json');
const replay = require('../showcase/replay.json');
const base = 'https://example.org/nz-electricity-forecasting/';
const stateFor = url => readState(url, days, replay.thresholds);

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
