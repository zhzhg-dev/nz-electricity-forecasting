'use strict';

const $ = id => document.getElementById(id);
const number = n => n.toLocaleString('en-NZ', { maximumFractionDigits: 0 });
const clock = i => String(Math.floor(i / 2)).padStart(2, '0') + (i % 2 ? ':30' : ':00');
const dateLabel = date => new Intl.DateTimeFormat('en-GB', {
  day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC'
}).format(new Date(date + 'T00:00:00Z'));

function loadChart({days}) {
  const graph = $('graph'), cursor = $('cursor'), dates = $('day'), baseline = $('compare');
  const ns = 'http://www.w3.org/2000/svg';
  function tag(name, attributes, parent = graph) {
    const el = document.createElementNS(ns, name);
    for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
    parent.append(el);
    return el;
  }

  let day, left, right, bottom, x, y, marker, width;
  const colours = { actual: '#185ace', nhits: '#ca601f', seasonal: '#566880' };

  function inspect() {
    const i = Number(cursor.value);
    const point = x(i);
    marker.replaceChildren();
    tag('line', {x1:point,x2:point,y1:12,y2:bottom,stroke:'#8096ac','stroke-dasharray':'4 4'},marker);
    const tip = $('tip');
    const time = clock(i) + ' NZST';
    const labels = {actual:'Actual',nhits:'N-HiTS', seasonal:'Seasonal'};
    const title = document.createElement('strong');
    title.textContent = time;
    tip.replaceChildren(title);
    const descriptions = [time];
    for (const name of Object.keys(labels)) {
      if (name === 'seasonal' && !baseline.checked) continue;
      tag('circle',{cx:point,cy:y(day[name][i]),r:4.6,stroke:'white','stroke-width':2,fill:colours[name]},marker);
      const row = document.createElement('div');
      const value = document.createElement('b');
      value.textContent = number(day[name][i]) + ' MW';
      row.append(labels[name], value);
      tip.append(row);
      descriptions.push(labels[name] + ' ' + value.textContent);
    }
    const error = number(Math.abs(day.nhits[i] - day.actual[i])) + ' MW';
    const err = document.createElement('div');
    err.append('N-HiTS error', error);
    tip.append(err);
    descriptions.push('Absolute error ' + error);
    cursor.setAttribute('aria-valuetext', descriptions.join(', '));
    tip.hidden = false;
    const w = tip.offsetWidth;
    const pos = point + w + 14 <= width ? point + 14 : point - w - 14;
    tip.style.left = Math.max(0, pos) + 'px';
  }
  function closeTip() {
    $('tip').hidden = true;
    marker?.replaceChildren();
  }

  function draw() {
    closeTip();
    graph.replaceChildren();
    width = graph.clientWidth;
    if (!width) return;
    const compact = width < 510;
    left = compact ? 42 : 53;
    right = width - (compact ? 17 : 22);
    bottom = graph.clientHeight - 29;
    const series = baseline.checked ? ['actual','nhits','seasonal'] : ['actual','nhits'];
    const values = series.flatMap(name => day[name]);
    const step = compact ? 400 : 250;
    const min = Math.floor((Math.min(...values)-20) / step) * step;
    const max = Math.ceil((Math.max(...values)+20) / step) * step;
    x = i => left + (right-left) * i / 47;
    y = n => bottom - (n-min) / (max-min) * (bottom-15);
    for (let n = min; n <= max; n += step) {
      tag('line',{x1:left,x2:right,y1:y(n),y2:y(n),stroke:'#dfe7ef','stroke-dasharray':n===min?'none':'4 4'});
      tag('text',{x:left-10,y:y(n)+4,'text-anchor':'end'}).textContent = number(n);
    }
    const ticks = compact ? [0,12,24,36,47] : [0,6,12,18,24,30,36,42,47];
    for (const i of ticks) {
      tag('text',{x:x(i),y:bottom+23,'text-anchor':'middle'}).textContent = clock(i);
    }
    const shade = tag('linearGradient',{id:'fill',x1:0,y1:0,x2:0,y2:1},tag('defs',{}));
    tag('stop',{offset:'0%','stop-color':colours.actual,'stop-opacity':.118},shade);
    tag('stop',{offset:'100%','stop-color':colours.actual,'stop-opacity':.012},shade);
    for (const name of series) {
      const d = 'M' + day[name].map((mw,i) => x(i) + ',' + y(mw)).join(' L');
      if (name === 'actual') tag('path',{d:d+' V'+bottom+' H'+left+'Z',fill:'url(#fill)'});
      tag('path',{d,stroke:colours[name],fill:'none','stroke-linejoin':'round',
        'stroke-width':(name==='actual'?2.9:2.35)*(compact ? .8 : 1),
        'stroke-dasharray':name==='actual'?'none':name==='nhits'?'7 4':'2 4'});
    }
    marker = tag('g',{});
    if (document.activeElement === cursor && cursor.matches(':focus-visible')) inspect();
  }

  function choose(index) {
    dates.selectedIndex = (index + days.length) % days.length;
    day = days[dates.selectedIndex];
    const peak = Math.max(...day.actual), at = day.actual.indexOf(peak);
    $('day-caption').textContent = 'Peak demand: ' + number(peak) + ' MW at ' + clock(at) + '.';
    $('day-title').textContent = dateLabel(day.date) + ' — all readings in MW';
    cursor.value = at;
    cursor.setAttribute('aria-valuetext', clock(at) + ' NZST, ' + number(peak) + ' MW');
    $('rows').replaceChildren(...day.actual.map((mw,i) => {
      const tr = document.createElement('tr');
      for (const value of [clock(i), number(mw), number(day.nhits[i]), number(day.seasonal[i])]) {
        const td = document.createElement(tr.children.length?'td':'th');
        td.textContent = value;
        tr.append(td);
      }
      return tr;
    }));
    draw();
  }
  days.forEach(d => dates.add(new Option(dateLabel(d.date),d.date)));
  dates.addEventListener('change',()=>choose(dates.selectedIndex));
  $('prev').addEventListener('click',()=>choose(dates.selectedIndex-1));
  $('next').addEventListener('click',()=>choose(dates.selectedIndex+1));
  baseline.addEventListener('change',draw);
  function pointAt(e) {
    const px = e.clientX - graph.getBoundingClientRect().left;
    cursor.value = Math.round((px-left)/(right-left)*47);
    inspect();
  }
  cursor.addEventListener('pointerdown',pointAt);
  cursor.addEventListener('pointermove',pointAt);
  cursor.addEventListener('pointerleave',e=>{if (e.pointerType!=='touch') closeTip();});
  cursor.addEventListener('pointercancel',closeTip);
  cursor.addEventListener('input',inspect);
  cursor.addEventListener('focus',inspect);
  cursor.addEventListener('blur',closeTip);
  cursor.addEventListener('keydown',e=>{if (e.key==='Escape') closeTip();});
  document.addEventListener('pointerdown',e=>{if(e.target!==cursor) closeTip();});
  choose(1);
  new ResizeObserver(draw).observe(graph);
}

function loadWarnings({days,thresholds}) {
  const controls = document.querySelectorAll('input[name="threshold"]');
  const june = days.find(d => d.date === '2026-06-03');
  const risk = june.risk[june.starts[0]];
  function update(value) {
    const result = thresholds[value];
    const hit = risk*100 >= Number(value);
    $('decision').classList.toggle('hit',hit);
    $('decision').textContent = '3 June, 18:00 — ' + (hit ? 'peak detected' : 'peak missed');
    $('caught').textContent = result.caught + ' of ' + result.total;
    $('missed').textContent = result.missed;
    $('false').textContent = result.false;
    const extra = result.caught - thresholds[20].caught;
    const alarms = result.false - thresholds[20].false;
    $('comparison').textContent = !extra ? 'January–November 2026, dynamic blend. Try 10% to catch the June peak.'
      : 'Compared with 20%: ' + Math.abs(extra) + (extra>0?' more':' fewer') + ' peak starts detected and '
         + Math.abs(alarms) + (alarms>0?' more':' fewer') + ' false alarms.';
  }
  controls.forEach(control=>{
    control.addEventListener('change',()=>update(control.value));
    if (control.checked) update(control.value);
  });
}

async function init() {
  try {
    const response = await fetch('replay.json');
    if (!response.ok) throw Error('Replay unavailable');
    const data = await response.json();
    document.querySelectorAll('[data-interactive]').forEach(el=>{el.hidden=false;});
    loadChart(data);
    loadWarnings(data);
    $('load').hidden = true;
  } catch {
    document.querySelectorAll('[data-interactive]').forEach(el=>{el.hidden=true;});
    $('load').firstChild.textContent = 'Could not load the interactive replay. Reload the page or download the ';
  }
}
init();
