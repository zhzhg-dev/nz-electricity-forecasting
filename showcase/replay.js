'use strict';

const $ = id => document.getElementById(id);
const number = (n, precision = 0) => n.toLocaleString('en-NZ', {
  maximumFractionDigits: precision, minimumFractionDigits: precision
});
const mw = value => number(value, Number.isInteger(value) ? 0 : 1) + '\u00a0MW';
const roundedMW = n => Math.round(n*10)/10;
const localDay = new Intl.DateTimeFormat('en-NZ', {
  day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC'
});
const dateLabel = day => localDay.format(new Date(day + 'T00:00Z'));
const time = m => String(Math.floor(m / 60)).padStart(2, '0') + (m % 60 ? ':30' : ':00');
const stamp = row => time(row[0]) + (row[1] === 13 ? ' NZDT' : ' NZST');
const defaultDay = '2026-07-01';
const colours = ['#185ace', '#bf581b', '#657c91'];
const scenarios = ['noise50', 'noise100', 'bias100', 'oracle'];
const delayHours = [4, 6, 9, 12, 15, 18];

function readState(url, days, thresholds) {
  const p = url.searchParams;
  const day = Object.hasOwn(days, p.get('day')) ? p.get('day') : defaultDay;
  const slot = p.get('slot');
  const threshold = p.get('threshold');
  const scenario = p.get('signal'), gap = Number(p.get('gap'));
  return {
    ...(scenarios.includes(scenario) && scenario !== 'noise50' ? {scenario} : {}),
    ...(delayHours.includes(gap) && gap !== 9 ? {gap} : {}),
    day,
    slot: /^\d{1,2}$/.test(slot) && Number(slot) < days[day].length ? Number(slot) : null,
    compare: p.get('baseline') !== '0',
    threshold: Object.hasOwn(thresholds, threshold) ? threshold : '20'
  };
}

function viewURL(url, state, anchor) {
  url.search = '';
  if (state.day !== defaultDay) url.searchParams.set('day', state.day);
  if (state.slot !== null) url.searchParams.set('slot', state.slot);
  if (!state.compare) url.searchParams.set('baseline', '0');
  if (state.threshold !== '20') url.searchParams.set('threshold', state.threshold);
  if (state.scenario && state.scenario !== 'noise50') url.searchParams.set('signal',state.scenario);
  if (state.gap && state.gap !== 9) url.searchParams.set('gap',String(state.gap));
  if (anchor) url.hash = anchor;
  return url;
}

// The three winter examples are independently available if the larger archive fails.
function sampleDays(days) {
  return Object.fromEntries(days.map(d => [d.date, d.actual.map((mw, i) =>
    [i * 30, 12, mw, d.nhits[i], d.seasonal[i], d.risk[i], Number(d.starts.includes(i))]
  )]));
}

function describeDay(rows) {
  const peak = rows.reduce((best, row, i) => row[2] > rows[best][2] ? i : best, 0);
  const mae = column => rows.reduce((total,r) => total + Math.abs(r[2]-r[column]), 0) / rows.length;
  const change = rows[0][1] !== rows.at(-1)[1];
  const period = rows.length < 46 ? 'Partial day from ' + stamp(rows[0]) :
    change ? 'Clock change: ' + rows.length + ' half-hours' : '48 half-hours';
  return { peak, short: period, modelError: mae(3), baseError: mae(4) };
}

// SVG paths use one step per UTC interval. Local labels skip or repeat at DST changes.
function plotDay(graph, rows, compare, bounds) {
  const {width, height} = bounds;
  const compact = width < 490;
  const left = compact ? 41 : 50, right = width-(compact ? 17 : 22);
  const top = 16, bottom = height-29;
  const step = compact ? 400 : 250;
  const values = rows.flatMap(r => r.slice(2, 5));
  const min = Math.floor((Math.min(...values)-15)/step)*step;
  const max = Math.ceil((Math.max(...values)+15)/step)*step;
  const x = i => left+(right-left)*i/(rows.length-1);
  const y = value => bottom-(value-min)/(max-min)*(bottom-top);
  const fragment = document.createDocumentFragment();
  function tag(name, attrs, parent = fragment) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', name);
    for (const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
    parent.append(el);
    return el;
  }
  for (let n = min; n <= max; n += step) {
    tag('line',{x1:left,x2:right,y1:y(n),y2:y(n),stroke:'#dfe7ef','stroke-dasharray':'4 4'});
    tag('text',{x:left-9,y:y(n)+4,'text-anchor':'end'}).textContent = number(n);
  }
  const stride = width < 310 ? 480 : compact ? 360 : width < 650 ? 240 : 180;
  const last = rows.length-1;
  rows.forEach(([minutes],i) => {
    if (!i || i === last || (!(minutes%stride) && x(i)-left>41 && right-x(i)>41)) {
      tag('text',{x:x(i),y:bottom+22,'text-anchor':'middle'}).textContent = time(minutes);
    }
  });
  const shade = tag('linearGradient',{id:'fill',x1:0,y1:0,x2:0,y2:1},tag('defs',{}));
  for (const [offset,opacity] of [['0%',.12],['100%',.01]]) {
    tag('stop',{offset,'stop-color':colours[0],'stop-opacity':opacity},shade);
  }
  const columns = compare ? [0,1,2] : [0,1];
  for (const c of columns) {
    const d = 'M' + rows.map((r,i)=>x(i)+','+y(r[c+2])).join(' L');
    if (!c) tag('path',{d:d+' V'+bottom+' H'+left+'Z',fill:'url(#fill)'});
    tag('path',{d,stroke:colours[c],fill:'none','stroke-linejoin':'round',
      'stroke-width':(c ? 2.15 : 2.85)*(compact ? .8 : 1),
      'stroke-dasharray':['none','7 4','2 4'][c]});
  }
  const marker = tag('g',{});
  tag('line',{x1:0,x2:0,y1:top,y2:bottom,stroke:'#7b94ac','stroke-dasharray':'4 3'},marker);
  const dots = columns.map(c=>tag('circle',{cx:0,r:4.6,stroke:'white','stroke-width':2,fill:colours[c]},marker));
  graph.replaceChildren(fragment);
  return {
    slot: px => Math.max(0,Math.min(last, Math.round((px-left)/(right-left)*last))),
    mark(i) {
      marker.setAttribute('transform','translate('+x(i)+' 0)');
      dots.forEach((dot,c)=>dot.setAttribute('cy', y(rows[i][c+2])));
    }
  };
}

function warningReport(replay, value) {
  const june = replay.days.find(d => d.date === '2026-06-03');
  const risk = june.risk[june.starts[0]];
  const hit = risk*100 >= Number(value);
  const result = replay.thresholds[value];
  $('decision').classList.toggle('hit', hit);
  $('decision').textContent = '3 June, 18:00 — ' + (hit ? 'peak detected' : 'peak missed');
  $('caught').textContent = result.caught + ' of ' + result.total;
  $('missed').textContent = result.missed;
  $('false').textContent = result.false;
  const extra = result.caught - replay.thresholds[20].caught;
  const alarms = result.false - replay.thresholds[20].false;
  $('comparison').textContent = !extra ? 'January–November 2026, dynamic blend. Try 10% to catch the June peak.'
    : 'Compared with 20%: ' + Math.abs(extra) + (extra>0?' more':' fewer') + ' peak starts detected and '
       + Math.abs(alarms) + (alarms>0?' more':' fewer') + ' false alarms.';
}

function signalRows(rows, scenario) {
  if (!scenarios.includes(scenario)) throw Error('Unknown signal');
  return rows.map(r => {
    const adjusted = r[scenario+'_mae_mw'];
    return {...r, adjusted, delta:adjusted-r.p50_mae_mw};
  });
}

function signalCSV(rows, scenario) {
  const columns = ['gap_hours','n','seasonal_mae_mw','prior_mae_mw','p50_mae_mw',scenario+'_mae_mw'];
  if (scenario === 'noise50') columns.push('noise50_low_mw','noise50_high_mw');
  const lines = signalRows(rows,scenario).map(r =>
    [...columns.map(k=>r[k]), r.delta.toFixed(6)].join(','));
  return [[...columns, 'simulated_change_mw'].join(','),...lines,''].join('\r\n');
}

function signalView(rows, portable, change, getState) {
  // An older cached replay file must not take down the rest of the page.
  if (!rows || rows.length !== delayHours.length) return () => {};
  const gaps = $('gaps'), choice = $('scenario');
  $('signal-setup').hidden = $('signal-chart').hidden = false;
  $('share-signal').hidden = portable;
  rows.forEach(r => {
    const button = document.createElement('button');
    button.type = 'button';
    const label = document.createElement('span'), track = document.createElement('span');
    label.textContent = r.gap_hours+' h';
    track.className = 'track';
    button.append(label,track,document.createElement('b'));
    button.addEventListener('click',()=>change({gap:r.gap_hours}));
    gaps.append(button);
  });
  choice.addEventListener('change',()=>change({scenario:choice.value}));
  $('signal-csv').addEventListener('click',()=>{
    const key = choice.value;
    const url = URL.createObjectURL(new Blob([signalCSV(rows,key)],{type:'text/csv;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'uni-simulated-'+key+'.csv';
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  });
  $('share-signal').addEventListener('click',async()=>{
    const link = viewURL(new URL(location.href),getState(),'signal').href;
    try {
      await navigator.clipboard.writeText(link);
      $('signal-notice').textContent = 'Scenario link copied.';
    } catch {
      const field = $('signal-url');
      field.value = link;
      field.hidden = false;
      field.focus();
      field.select();
      $('signal-notice').textContent = 'Copy the selected link below.';
    }
  });

  return function render(state) {
    const key = state.scenario || 'noise50', gap = state.gap || 9;
    choice.value = key;
    $('signal-url').hidden = true;
    $('signal-notice').textContent = '';
    const items = signalRows(rows,key);
    const selected = items.find(r=>r.gap_hours===gap);
    const amount = v=>number(Math.abs(v),2);
    const signed = v=>(v<0?'−':'+')+amount(v);
    items.forEach((r,i)=>{
      const b = gaps.children[i];
      b.setAttribute('aria-pressed',String(r.gap_hours===gap));
      b.setAttribute('aria-label',r.gap_hours+' hour gap: '+amount(r.delta)+' MW '+
        (r.delta < 0 ? 'less' : 'more') + ' error');
      b.classList.toggle('increase',r.delta>0);
      b.style.setProperty('--extent',Math.min(50,Math.abs(r.delta)*50/3)+'%');
      b.lastChild.textContent = signed(r.delta);
    });
    const r = selected;
    $('signal-context').textContent = 'A simulation on '+number(r.n)+
      ' shared half-hours, January–November 2026. The signal is derived from final demand, not live grid measurements.';
    $('signal-effect').textContent = 'At '+gap+' hours of delay, mean absolute error '+
      (r.delta<0?'falls':'rises')+' from '+amount(r.p50_mae_mw)+' to '+amount(r.adjusted)+' MW.';
    const bounds = key==='noise50' ?
      'The 95% interval for the six-hour change is '+signed(r.noise50_low_mw)+' to '+signed(r.noise50_high_mw)+
      ' MW, resampling seven-day blocks. ' : '';
    $('signal-prior').textContent = bounds+'For the current half-hour alone, the model’s error was '+
      amount(r.prior_mae_mw)+' MW vs '+amount(r.seasonal_mae_mw)+' MW for a four-week median.';
  };
}

function mount(replay, days, limited, portable) {
  const calendar = Object.keys(days).sort();
  const dates = $('day'), cursor = $('cursor'), graph = $('graph'), compare = $('compare');
  const controls = document.querySelectorAll('input[name="threshold"]');
  const examples = document.querySelectorAll('button[data-date]');
  let state = readState(new URL(location.href),days,replay.thresholds);
  let rows, stats, chart, bounds, shown;
  let messageTimer;

  function sync() {
    $('copy-manually').hidden = true;
    $('notice').textContent = '';
    if (portable) return;
    const url = viewURL(new URL(location.href),state);
    // Respect restricted embeds; the chart still works without history writes.
    if (url.href !== location.href) {
      try { history.replaceState(null,'',url); } catch { /* Local preview */ }
    }
  }
  function inspect(i) {
    if (i === shown) return;
    shown = i;
    cursor.value = String(i);
    chart?.mark(i);
    const r = rows[i], error = roundedMW(roundedMW(r[3])-r[2]);
    const target = stamp(r);
    $('clock').textContent = target;
    $('actual').textContent = mw(r[2]);
    $('prediction').textContent = mw(roundedMW(r[3]));
    $('seasonal').textContent = mw(roundedMW(r[4]));
    const miss = error === 0 ? 'within 0.1 MW' : mw(Math.abs(error)) + (error<0?' below':' above') + ' actual';
    $('difference').textContent = 'N-HiTS: ' + miss + '.';
    const description = [target, 'Actual '+mw(r[2]), 'N-HiTS '+mw(roundedMW(r[3])), miss];
    if (state.compare) description.push('Seasonal '+mw(roundedMW(r[4])));
    const probability = r[5]*100;
    const alarm = r[5] >= Number(state.threshold)/100;
    let percent = number(probability,1)+'%';
    if (probability>0 && probability<0.1) percent = '<0.1%';
    if (probability<100 && probability>99.9) percent = '>99.9%';
    if (!alarm && percent===state.threshold+'.0%') percent = '<'+state.threshold+'%';
    $('risk').textContent = 'High-load risk: '+percent;
    $('warning-status').textContent = (alarm ? 'Warning' : 'No warning')+' at '+state.threshold+'%';
    description.push($('risk').textContent,$('warning-status').textContent);
    cursor.setAttribute('aria-valuetext',description.join(', '));
  }
  function draw() {
    if (!bounds || !bounds.width) return;
    chart = plotDay(graph, rows, state.compare, bounds);
    chart.mark(shown);
  }
  function renderTable() {
    $('day-title').textContent = dateLabel(state.day)+' — half-hourly demand (MW)';
    $('readings').textContent = 'View all '+rows.length+' readings';
    $('rows').replaceChildren(...rows.map(r => {
      const tr = document.createElement('tr');
      for (const value of [stamp(r), number(r[2]), number(roundedMW(r[3]),1), number(roundedMW(r[4]),1)]) {
        const cell = document.createElement(tr.children.length?'td':'th');
        cell.textContent = value;
        tr.append(cell);
      }
      return tr;
    }));
    $('rows').closest('.table-wrap').scrollTop = 0;
  }
  function applyDay() {
    rows = days[state.day];
    dates.value = state.day;
    $('date-error').textContent = '';
    $('prev').disabled = state.day===calendar[0];
    $('next').disabled = state.day===calendar.at(-1);
    examples.forEach(b=>b.setAttribute('aria-pressed', String(b.dataset.date===state.day)));
    stats = describeDay(rows);
    compare.checked = state.compare;
    $('seasonal-row').hidden = !state.compare;
    cursor.max = rows.length-1;
    $('day-caption').textContent = 'Mean absolute error: '+number(stats.modelError,1)+' MW for N-HiTS'
      +(state.compare ? ' vs '+number(stats.baseError,1)+' MW for seasonal.' : '.');
    $('window-note').textContent = dateLabel(state.day) + ' · ' + stats.short;
    renderTable();
    chart = null;
    shown = null;
    inspect(state.slot ?? stats.peak);
    draw();
  }
  function changeDay(day) {
    state.day = day;
    state.slot = null;
    applyDay();
    sync();
  }
  function commit(i) {
    state.slot = i;
    inspect(i ?? stats.peak);
    sync();
  }
  function step(offset) {
    const day = calendar[calendar.indexOf(state.day)+offset];
    if (day) changeDay(day);
  }
  dates.min = calendar[0];
  dates.max = calendar.at(-1);
  dates.addEventListener('change',()=>{
    if (Object.hasOwn(days,dates.value)) changeDay(dates.value);
    else {
      dates.value = state.day;
      $('date-error').textContent = limited ? 'Choose one of the three example dates below.'
        : 'Choose a day from 1 January to 30 November 2026.';
    }
  });
  $('prev').addEventListener('click',()=>step(-1));
  $('next').addEventListener('click',()=>step(1));
  examples.forEach(b=>b.addEventListener('click',()=>changeDay(b.dataset.date)));
  $('peak').addEventListener('click',()=>commit(null));
  compare.addEventListener('change',()=>{
    state.compare = compare.checked;
    applyDay();
    sync();
  });
  // Hover previews a reading. Click, tap or use the keyboard to keep it in the URL.
  let dragging = null;
  function hover(event) {
    if (!chart || (event.pointerType !== 'mouse' && dragging === null)) return;
    inspect(chart.slot(event.offsetX));
  }
  cursor.addEventListener('pointerdown',e=>{
    if (e.button!==0 || !e.isPrimary) return;
    e.preventDefault();
    cursor.focus({preventScroll:true});
    dragging = e.pointerId;
    cursor.setPointerCapture(e.pointerId);
    hover(e);
  });
  cursor.addEventListener('pointermove',hover);
  cursor.addEventListener('pointerup',e=>{
    if (e.pointerId !== dragging) return;
    hover(e);
    dragging = null;
    commit(shown);
  });
  cursor.addEventListener('pointercancel',()=>{dragging=null; inspect(state.slot ?? stats.peak);});
  cursor.addEventListener('pointerleave',()=>{if(dragging===null) inspect(state.slot ?? stats.peak);});
  cursor.addEventListener('input',()=>{if(dragging===null) commit(Number(cursor.value));});
  cursor.addEventListener('keydown',e=>{if(e.key==='Escape') commit(null);});
  controls.forEach(c=>c.addEventListener('change',()=>{
    state.threshold = c.value;
    warningReport(replay,c.value);
    shown = null;
    inspect(state.slot ?? stats.peak);
    sync();
  }));
  $('june').addEventListener('click',()=>{
    changeDay('2026-06-03');
    commit(stats.peak);
  });
  $('share').hidden = portable;
  $('share').addEventListener('click', async ()=>{
    const url = viewURL(new URL(location.href),state,'forecast');
    clearTimeout(messageTimer);
    try {
      await navigator.clipboard.writeText(url.href);
      $('notice').textContent = 'Replay link copied.';
      messageTimer = setTimeout(()=>{$('notice').textContent='';},2500);
    } catch {
      const field = $('copy-manually');
      field.value = url.href;
      field.hidden = false;
      $('notice').textContent = 'Select and copy the link below.';
      field.focus();
      field.select();
    }
  });
  const showSignal = signalView(replay.nowcast,portable, patch=>{
    Object.assign(state,patch);
    showSignal(state);
    sync();
  },()=>state);
  function restore() {
    state = readState(new URL(location.href),days,replay.thresholds);
    showSignal(state);
    controls.forEach(c=>{c.checked = c.value===state.threshold;});
    warningReport(replay,state.threshold);
    applyDay();
  }
  if (!portable) window.addEventListener('popstate',restore);
  restore();
  new ResizeObserver(([entry])=>{
    bounds = entry.contentRect;
    draw();
  }).observe(graph);
}

async function request(path) {
  const response = await fetch(path);
  if (!response.ok) throw Error('Replay unavailable');
  return response.json();
}

async function init() {
  const initialHash = location.hash;
  try {
    const offline = $('offline-data');
    const embedded = offline ? JSON.parse(offline.textContent) : null;
    const [replay,archive] = embedded ? [embedded.replay,embedded.archive] :
      await Promise.all([request('replay.json'), request('archive.json').catch(()=>null)]);
    const limited = !archive?.days?.[defaultDay];
    const days = limited ? sampleDays(replay.days) : archive.days;
    document.querySelectorAll('[data-interactive]').forEach(el=>{el.hidden=false;});
    if (limited) {
      $('limited').hidden = false;
      $('limited').textContent = 'Only three winter examples loaded. Refresh to try the full archive again.';
    }
    mount(replay,days,limited,Boolean(offline) || location.protocol === 'file:');
    $('load').hidden = true;
    // The browser may have followed the fragment before the replay above
    // it expanded. Re-align once, never on a change of scenario or date.
    if (['#results','#warnings','#signal','#method'].includes(initialHash)) {
      requestAnimationFrame(()=>{
        if (location.hash === initialHash) {
          $(initialHash.slice(1))?.scrollIntoView({behavior:'instant'});
        }
      });
    }
  } catch {
    document.querySelectorAll('[data-interactive]').forEach(el=>{el.hidden=true;});
    $('load').firstChild.textContent = 'Replay unavailable. Reload the page or download the ';
  }
}
if (typeof document !== 'undefined') init();
else module.exports = {readState, viewURL, describeDay, sampleDays, stamp, signalRows, signalCSV};
