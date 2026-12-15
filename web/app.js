'use strict';
const $ = (id) => document.getElementById(id);
const icons = {
  book: 'M12 6Q7 3 2 5V19Q7 17 12 20Q17 17 22 19V5Q17 3 12 6V20',
  download: 'M12 3V15M7 10L12 15L17 10M4 15V20H20V15',
  sliders: 'M3 6H9M13 6H21M3 17H14M18 17H21M9 4H13V8H9ZM14 15H18V19H14Z',
  reset: 'M4 10A8 8 0 1 1 5 17M4 4V10H10',
  upload: 'M12 16V3M7 8L12 3L17 8M4 15V20H20V15',
  play: 'M6 4L19 12L6 20Z',
};
for (const el of document.querySelectorAll('[data-icon]')) {
  el.innerHTML =
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' +
    icons[el.dataset.icon] +
    '"/></svg>';
}
const fmt = (n, d = 0) =>
  n.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const limits = { hbm: 'HBM 带宽', compute: '计算吞吐', local: '节点内通信', network: '跨节点通信' };
const issues = {
  batch: '批量不可均分',
  experts: '专家无法切分',
  heads: 'Q 头无法切分',
  kv: 'KV 头无法切分',
  memory: '显存不足',
};
const colors = ['#495df1', '#0eb39d', '#f29b42'];
const numeric = ['batch', 'context', 'local_gbps', 'node_gbps', 'reserve_gib', 'gpus_per_node'];
const counts = [1, 2, 4, 8, 16, 32, 64];
let defaults,
  custom,
  count,
  report,
  selected = '',
  requestId = 0,
  timer;
const model = () => ($('model').value === 'preset' ? defaults.model : custom);
const choose = () => report.rows.find((row) => row.name === selected) || report.rows[0];

function fail(message) {
  $('error').textContent = message;
  $('error').hidden = !message;
}
async function json(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw Error(data.error || '无法计算');
  return data;
}
function configureCount(n, local) {
  count = n;
  $('counts').replaceChildren(
    ...counts.map((k) => {
      const b = document.createElement('button');
      b.textContent = k;
      b.type = 'button';
      b.className = n === k ? 'active' : '';
      b.setAttribute('aria-pressed', String(n === k));
      b.onclick = () => {
        configureCount(k, Math.min(k, 8));
        selected = '';
        calculate();
      };
      return b;
    }),
  );
  $('gpus_per_node').replaceChildren(
    ...counts
      .filter((k) => k <= Math.min(n, 8))
      .map((k) => new Option(k + ' 卡 / 节点  ·  ' + n / k + ' 节点', k, false, k === local)),
  );
}
function reset() {
  selected = '';
  $('model').value = 'preset';
  $('gpu').value = defaults.run.gpu;
  configureCount(defaults.run.gpus, defaults.run.gpus_per_node);
  for (const key of numeric) $(key).value = defaults.run[key];
  calculate();
}
async function calculate() {
  clearTimeout(timer);
  const id = ++requestId;
  $('export').disabled = true;
  try {
    const run = { gpu: $('gpu').value, gpus: count };
    for (const key of numeric) {
      if (!$(key).checkValidity())
        throw Error('请检查输入范围。批量和上下文长度须为正整数，带宽须大于 0。');
      run[key] = Number($(key).value);
    }
    const data = await json('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run, model: model() }),
    });
    if (id !== requestId) return;
    report = data;
    const m = data.model;
    $('modelinfo').textContent =
      m.num_hidden_layers + ' 层  ·  ' + m.num_experts + ' 专家  ·  Top-' + m.num_experts_per_tok;
    $('batchslider').value = Math.round(Math.log2(run.batch));
    if (!report.rows.some((r) => r.name === selected)) selected = '';
    $('plan').replaceChildren(
      new Option('自动选择 · 最高上限', ''),
      ...report.rows.map((r) => new Option(r.name, r.name)),
    );
    fail('');
    render();
    $('export').disabled = false;
  } catch (e) {
    if (id !== requestId) return;
    report = null;
    fail('配置未生效 · ' + e.message);
    for (const el of document.querySelectorAll('#results > section, .plots')) el.hidden = true;
  }
}
const mesh =
  '<svg class="mesh" viewBox="0 0 420 160" preserveAspectRatio="none" aria-hidden="true">' +
  Array.from(
    { length: 30 },
    (_, i) =>
      '<path fill="none" stroke="#aabaff" opacity="' +
      (0.09 + i * 0.006) +
      '" stroke-width=".85" d="M0 ' +
      (158 + i * 3) +
      ' C150 ' +
      (175 - i * 5) +
      ' 255 ' +
      (-100 + i * 6) +
      ' 430 ' +
      (40 + i * 2) +
      '"/>',
  ).join('') +
  '</svg>';
function render() {
  if (!report) return;
  for (const el of document.querySelectorAll('#results > section, .plots')) el.hidden = false;
  $('plan').value = selected;
  const r = choose(),
    run = report.run;
  const mode = selected ? '手动选择' : r.issue ? '无可行策略' : '当前最高上限';
  const title = '<div class="title">' + r.name + '<span class="chip">' + mode + '</span></div>';
  if (!r.issue) {
    const stats = [
      ['集群吞吐上限', fmt(r.tokens_s), 'tok/s'],
      ['单卡平均上限', fmt(r.tokens_s / run.gpus), 'tok/s'],
      ['单步时间下界', fmt(r.step_ms, 3), 'ms'],
      ['每卡显存占用', fmt(r.used_gib, 2), 'GiB'],
    ];
    $('metrics').innerHTML =
      mesh +
      title +
      '<div class="stats">' +
      stats
        .map(
          ([n, v, u]) =>
            '<div><small>' + n + '</small><strong>' + v + '</strong><span>' + u + '</span></div>',
        )
        .join('') +
      '</div>';
    $('bars').innerHTML =
      Object.entries(r.times_ms)
        .map(
          ([key, t]) =>
            '<div class="bar ' +
            (key === r.bottleneck ? 'top' : '') +
            '"><div class="label"><span>' +
            limits[key] +
            '</span><b>' +
            (t > 0 && t < 0.001 ? '&lt;0.001' : fmt(t, 3)) +
            '</b></div><div class="track"><span style="width:' +
            (100 * t) / r.step_ms +
            '%"></span></div></div>',
        )
        .join('') +
      '<div class="note">主要限制为 <b>' +
      limits[r.bottleneck] +
      '</b>。按理想重叠取最长资源时间，各项不累加。</div>';
    const gib = (n) => fmt(n / 2 ** 30, 3) + ' GiB',
      mib = (n) => fmt(n / 2 ** 20, 2) + ' MiB';
    const fields = [
      ['每层触达专家 / 副本', fmt(r.active_experts, 2) + ' / ' + report.model.num_experts],
      ['Attention 本地序列数', r.local_batch],
      ['常驻主要权重', gib(r.weights_bytes)],
      ['KV 容量（含新 token）', gib(r.kv_capacity_bytes)],
      ['每步专家权重读取', gib(r.expert_read_bytes)],
      ['其他投影与输出权重读取', gib(r.projection_read_bytes)],
      ['已有 KV 读取', gib(r.kv_read_bytes)],
      ['主要计算量', fmt((r.expert_flops + r.other_flops) / 1e9, 2) + ' GFLOP'],
      ['AllReduce 发送量', mib(r.ring_bytes)],
      ['EP 节点内 / 跨节点发送量', mib(r.local_ep_bytes) + ' / ' + mib(r.remote_ep_bytes)],
    ];
    $('breakdown').innerHTML =
      '<h2>每卡资源明细</h2><div class="grid">' +
      fields
        .map(([k, v]) => '<div class="label"><span>' + k + '</span><b>' + v + '</b></div>')
        .join('') +
      '</div><div class="note">含预留 ' +
      run.reserve_gib +
      ' GiB，标称容量 ' +
      fmt(r.capacity_gib, 2) +
      ' GiB。' +
      run.gpu +
      ' · ' +
      report.hardware.hbm_gbps +
      ' GB/s HBM · ' +
      report.hardware.bf16_tflops +
      ' TFLOP/s BF16</div>';
  } else {
    const reason =
      issues[r.issue] +
      (r.issue === 'memory'
        ? ' · 每卡需 ' +
          fmt(r.used_gib, 2) +
          ' GiB，可用 ' +
          fmt(r.capacity_gib, 2) +
          ' GiB。请减少批量或上下文，或切分权重。'
        : ' · 请调整全局批量或并行分组。');
    $('metrics').innerHTML = mesh + title + '<p class="empty">' + reason + '</p>';
    $('bars').textContent = '当前策略不满足约束，无法估算瓶颈。';
    $('breakdown').hidden = true;
  }
  $('num').textContent =
    report.rows.filter((x) => !x.issue).length + ' / ' + report.rows.length + ' 可行';
  $('rows').innerHTML = report.rows
    .map((row, i) => {
      const vals = row.issue
        ? ['—', '—', row.used_gib ? fmt(row.used_gib, 2) : '—']
        : [fmt(row.tokens_s), fmt(row.step_ms, 3), fmt(row.used_gib, 2)];
      return (
        '<tr data-index="' +
        i +
        '" class="' +
        (r === row ? 'chosen' : '') +
        '"><td><button>' +
        row.name +
        '</button></td>' +
        vals.map((v) => '<td>' + v + '</td>').join('') +
        '<td><span class="status ' +
        (row.issue ? 'invalid' : '') +
        '">' +
        (row.issue ? issues[row.issue] : limits[row.bottleneck]) +
        '</span></td></tr>'
      );
    })
    .join('');
  plot();
}
function plot() {
  if (!report) return;
  const r = choose(),
    bs = report.batches,
    box = $('chart');
  const valid = report.rows.filter((row) => !row.issue);
  const single = (key) => valid.find((row) => row[key] === report.run.gpus);
  const series = Array.from(
    new Set([r, single('tp'), single('ep'), single('dp'), ...valid].filter(Boolean)),
  ).slice(0, 3);
  box.onpointermove = box.onpointerleave = box.onclick = null;
  $('legend').innerHTML = series
    .map((s, i) => '<span><b style="background:' + colors[i] + '"></b>' + s.name + '</span>')
    .join('');
  const w = box.clientWidth,
    h = box.clientHeight;
  if (!w) return;
  const last = Math.max(
    ...series.map((s) => s.curve.findLastIndex((v) => v !== null)),
    bs.indexOf(report.run.batch),
    1,
  );
  const xs = bs.slice(0, last + 1);
  const peak = Math.max(...series.flatMap((s) => s.curve));
  if (!peak) {
    box.textContent = '当前采样范围没有可行批量。';
    return;
  }
  const unit = 10 ** Math.floor(Math.log10(peak / 4));
  const step = (Math.ceil((peak / 4 / unit) * 2) * unit) / 2;
  const left = 42,
    top = 10,
    bottom = h - 25,
    right = w - 16;
  const x = (b) => left + (Math.log2(b) / Math.log2(xs[last])) * (right - left);
  const y = (v) => bottom - (v / (4 * step)) * (bottom - top);
  const txt = (X, Y, value, anchor = 'middle') =>
    '<text fill="#75829a" font-size="11" x="' +
    X +
    '" y="' +
    Y +
    '" text-anchor="' +
    anchor +
    '">' +
    value +
    '</text>';
  let svg =
    '<svg width="100%" height="100%" role="img" aria-label="不同并行策略的批量与吞吐上限"><defs><linearGradient id="area" x2="0" y2="1"><stop stop-color="#5d73ff" stop-opacity=".19"/><stop offset="1" stop-color="#5d73ff" stop-opacity=".01"/></linearGradient></defs>';
  for (let j = 0; j <= 4; j++) {
    const v = step * j;
    svg +=
      '<path stroke="#e7ebf3" stroke-dasharray="4 3" d="M' +
      left +
      ' ' +
      y(v) +
      'H' +
      right +
      '"/>' +
      txt(left - 8, y(v) + 4, v >= 1000 ? +(v / 1000).toFixed(2) + 'k' : v, 'end');
  }
  let prev = -100;
  for (const b of xs) {
    if (
      (Number.isInteger(Math.log2(b)) && x(b) - prev > 35 && right - x(b) > 32) ||
      b === xs[last]
    ) {
      svg += txt(x(b), h - 4, b);
      prev = x(b);
    }
  }
  const bx = x(report.run.batch);
  svg +=
    '<path d="M' + bx + ' ' + top + 'V' + bottom + '" stroke="#8695dc" stroke-dasharray="3 4"/>';
  for (let i = series.length - 1; i >= 0; i--) {
    const line = series[i],
      pts = xs.flatMap((b, j) => (line.curve[j] === null ? [] : [[x(b), y(line.curve[j])]]));
    if (!pts.length) continue;
    const path = 'M' + pts.map((pt) => pt.join(' ')).join('L');
    if (!i) svg += '<path d="' + path + 'V' + bottom + 'H' + pts[0][0] + 'Z" fill="url(#area)"/>';
    svg +=
      '<path d="' +
      path +
      '" stroke-width="' +
      (i ? 2 : 2.8) +
      '" fill="none" stroke-linejoin="round" stroke="' +
      colors[i] +
      '"/>';
    for (const [cx, cy] of pts)
      svg +=
        '<circle cx="' +
        cx +
        '" cy="' +
        cy +
        '" r="' +
        (cx === bx ? 4.8 : 2.8) +
        '" fill="' +
        colors[i] +
        '" stroke="white" stroke-width="1.2"/>';
  }
  box.innerHTML = svg + '</svg><div hidden class="tip"></div>';
  const tip = box.lastChild;
  function closest(e) {
    const pos = e.clientX - box.getBoundingClientRect().left;
    return xs.reduce((best, b) => (Math.abs(x(b) - pos) < Math.abs(x(best) - pos) ? b : best));
  }
  box.onpointermove = (e) => {
    const b = closest(e);
    tip.hidden = false;
    tip.innerHTML =
      '<b>Batch ' +
      b +
      ' · tok/s</b>' +
      series
        .map(
          (s) =>
            '<div>' +
            s.name +
            '　' +
            (s.curve[bs.indexOf(b)] ? fmt(s.curve[bs.indexOf(b)]) : '—') +
            '</div>',
        )
        .join('');
    tip.style.left = Math.max(0, Math.min(x(b) + 8, w - tip.offsetWidth)) + 'px';
    tip.style.top = '0';
  };
  box.onpointerleave = () => (tip.hidden = true);
  box.onclick = (e) => {
    $('batch').value = closest(e);
    calculate();
  };
}
$('help').onclick = () => $('method').showModal();
$('close').onclick = () => $('method').close();
$('export').onclick = () => {
  if (!report) return;
  const url = URL.createObjectURL(
    new Blob([JSON.stringify({ ...report, selected: choose().name, config: model() }, null, 2)], {
      type: 'application/json',
    }),
  );
  const a = document.createElement('a');
  a.href = url;
  a.download = 'moe-decode-b' + report.run.batch + '.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$('rows').onclick = (e) => {
  const tr = e.target.closest('tr');
  if (report && tr) {
    selected = report.rows[tr.dataset.index].name;
    render();
  }
};
$('upload').onclick = () => $('file').click();
$('file').onchange = async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  e.target.value = '';
  try {
    if (f.size > 250000) throw Error('最大文件为 250 KB');
    const candidate = JSON.parse(await f.text());
    await json('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: candidate, run: { ...defaults.run, context: 1 } }),
    });
    custom = candidate;
    $('model').options[1] = new Option(f.name, 'custom', false, true);
    $('model').value = 'custom';
    $('context').value = Math.min(+$('context').value, custom.max_position_embeddings - 1);
    calculate();
  } catch (err) {
    fail('导入失败，原配置保留 · ' + err.message);
  }
};
$('plan').onchange = () => {
  selected = $('plan').value;
  render();
};
$('controls').onsubmit = (e) => {
  e.preventDefault();
  calculate();
};
$('reset').onclick = reset;
$('batchslider').oninput = () => {
  $('batch').value = 2 ** Number($('batchslider').value);
  calculate();
};
for (const key of [...numeric, 'gpu', 'model']) {
  if ($(key).type === 'number') {
    $(key).oninput = () => {
      ++requestId;
      clearTimeout(timer);
      $('export').disabled = true;
      timer = setTimeout(calculate, 350);
    };
  } else {
    $(key).addEventListener('change', () => {
      if (key === 'gpus_per_node') selected = '';
      calculate();
    });
  }
}
new ResizeObserver(plot).observe($('chart'));
json('/api/defaults')
  .then((data) => {
    defaults = data;
    for (const [gpu, v] of Object.entries(data.hardware))
      $('gpu').add(new Option(gpu + '  ·  ' + v.memory_gb + ' GB', gpu));
    reset();
  })
  .catch((e) => fail(e.message));
