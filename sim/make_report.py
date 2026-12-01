"""Build a self-contained interactive HTML report (results/report.html).

Reads metrics.csv / load_sweep.csv and renders inline SVG charts with
crosshair tooltips, a metrics table, and the negative-control event trace.
No external assets; light/dark follows the viewer's color scheme.
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(HERE, "..", "results"))

POLICIES = ("retain", "offload", "recompute", "overwrite")
P_LABEL = {"retain": "retain (keep on S)",
           "offload": "offload (S→host→H)",
           "recompute": "recompute (re-run stem)",
           "overwrite": "overwrite (negative control)"}
P_COLOR = {"retain": "#2a78d6", "offload": "#eb6834",
           "recompute": "#1baf7a", "overwrite": "#e34948"}


def load(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def build():
    metrics = load("metrics.csv")
    sweep = load("load_sweep.csv")
    details = json.load(open(os.path.join(RES, "details.json")))

    payload = {"metrics": metrics, "sweep": sweep,
               "policies": POLICIES, "labels": P_LABEL, "colors": P_COLOR}
    trace = details["stress"]["overwrite"]["events"][:24]

    html = TEMPLATE.replace("__DATA__", json.dumps(payload))
    trace_html = "\n".join(
        f"<tr><td class='num'>{t:g}</td><td>{m}</td></tr>" for t, m in trace)
    html = html.replace("__TRACE__", trace_html)

    table_rows = []
    for r in metrics:
        verdict = ("fail" if int(r["incorrect_requests"]) else "pass")
        table_rows.append(
            "<tr>" + "".join(f"<td>{r[k]}</td>" for k in (
                "scenario", "policy", "correct_requests", "p50_latency",
                "p95_latency", "p99_latency", "max_latency",
                "touched_peak_bytes", "host_peak_bytes",
                "retransmissions", "mailbox_overwrites",
                "backpressure_events", "recomputed_stem_ticks",
                "memory_leak_bytes"))
            + f"<td class='{verdict}'>{verdict.upper()}</td></tr>")
    html = html.replace("__TABLE__", "\n".join(table_rows))

    out = os.path.join(RES, "report.html")
    with open(out, "w") as f:
        f.write(html)
    print("wrote", out)


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Split-inference activation placement — simulation report</title>
<style>
.viz-root {
  color-scheme: light;
  --surface: #fcfcfb; --page: #f9f9f7;
  --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,.10);
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --surface: #1a1a19; --page: #0d0d0d;
    --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,.10);
  }
}
body { margin:0; background:var(--page); color:var(--ink);
  font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
.wrap { max-width:1080px; margin:0 auto; padding:32px 28px 64px; }
h1 { font-size:24px; margin:0 0 4px; }
h2 { font-size:18px; margin:36px 0 10px; }
p, li { color:var(--ink-2); }
.sub { color:var(--muted); margin:0 0 24px; }
.card { background:var(--surface); border:1px solid var(--border);
  border-radius:10px; padding:18px 20px; margin:16px 0; }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
@media (max-width:860px){ .grid2{grid-template-columns:1fr} }
.legend { display:flex; gap:18px; flex-wrap:wrap; margin:6px 0 2px; }
.legend span { display:inline-flex; align-items:center; gap:7px;
  color:var(--ink-2); font-size:13px; }
.dot { width:11px; height:11px; border-radius:3px; display:inline-block; }
svg { width:100%; height:auto; display:block; }
.axis { stroke:var(--axis); stroke-width:1; }
.gridline { stroke:var(--grid); stroke-width:1; }
.ax-label { fill:var(--muted); font-size:12px; }
.title { fill:var(--ink); font-size:14px; font-weight:600; }
.series-label { font-size:12px; font-weight:600; }
table { border-collapse:collapse; width:100%; font-size:12.5px; }
th, td { padding:6px 8px; border-bottom:1px solid var(--grid);
  text-align:right; color:var(--ink-2); white-space:nowrap; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {
  text-align:left; }
th { color:var(--muted); font-weight:600; }
td.pass { color:#006300; font-weight:700; }
td.fail { color:#d03b3b; font-weight:700; }
.num { font-variant-numeric:tabular-nums; }
#tip { position:fixed; pointer-events:none; opacity:0; background:var(--surface);
  border:1px solid var(--border); border-radius:8px; padding:8px 11px;
  font-size:12.5px; box-shadow:0 6px 22px rgba(0,0,0,.18); z-index:10;
  transition:opacity .08s; max-width:260px; }
#tip b { color:var(--ink); }
#tip .row { display:flex; align-items:center; gap:7px; color:var(--ink-2); }
.pill { display:inline-block; padding:1px 8px; border-radius:999px;
  font-size:11.5px; font-weight:700; }
.pill.bad { background:rgba(227,73,72,.14); color:#d03b3b; }
.pill.good { background:rgba(27,175,122,.14); color:#006300; }
code { background:var(--grid); padding:1px 5px; border-radius:4px; }
</style>
</head>
<body class="viz-root"><div class="wrap">

<h1>Split inference: stem + two request-selected heads</h1>
<p class="sub">Discrete-event simulation across three local devices (stem S,
heads H0/H1) with a shared bus and host memory · 80 Poisson requests,
50/50 head selection · tiny MLP reference outputs used for correctness</p>

<div class="card">
<b>Setup.</b>
<p>Each request runs a shared stem, then one of two heads chosen per request.
Three correct activation policies are compared — <b>retain</b> (activation
pinned on S until its head is free), <b>offload</b> (copy S→host, later
host→head; the S slot is freed only on transfer ACK), and <b>recompute</b>
(discard the activation; the head re-runs the stem from the small input,
paying a resident stem-weight copy) — against an <b>overwrite</b> negative
control that reuses one mailbox slot, so an in-flight version can be clobbered
by the next batch. Stress combines head FIFO queueing, a 30-tick S
capacity-reduction window (2.2× slower, 40% activation capacity), and 15% ACK
loss with RTO retransmission; request 18 has its first ACK forced lost.</p>
</div>

<div class="grid2">
  <div class="card"><div id="c1"></div></div>
  <div class="card"><div id="c2"></div></div>
</div>
<div class="grid2">
  <div class="card"><div id="c3"></div></div>
  <div class="card"><div id="c4"></div></div>
</div>

<h2>All metrics</h2>
<div class="card" style="overflow-x:auto">
<table>
<thead><tr>
<th>scenario</th><th>policy</th><th>correct</th><th>p50</th><th>p95</th>
<th>p99</th><th>max</th><th>touched peak (B)</th><th>host peak (B)</th>
<th>retx</th><th>overwrites</th><th>backpressure</th><th>re-stem ticks</th><th>leak (B)</th>
<th>verdict</th></tr></thead>
<tbody>__TABLE__</tbody>
</table>
</div>

<h2>Negative-control event trace (stress, overwrite policy)</h2>
<div class="card" style="overflow-x:auto">
<p><span class="pill bad">FAIL</span> request 18: mailbox clobbered before
delivery, its ACK is then lost, the RTO retransmits the wrong bytes, and the
golden-output check reports <code>max_abs_err ≈ 0.75</code>. The three correct
policies keep in-flight versions immutable and all pass with zero leak.</p>
<table><thead><tr><th>t</th><th>event</th></tr></thead>
<tbody>__TRACE__</tbody></table>
</div>

<h2>Findings</h2>
<div class="card"><ul>
<li><b>Retain</b> has the smallest touched memory and the best tail among
policies that use the stem device, but a busy S (degraded window) delays every
pinned activation: the activation cap is hit and the stem queue back-pressures
(4 blocking episodes), so its p99 grows steeply with load.</li>
<li><b>Offload</b> trades two bus hops and host staging for freeing S early;
ACK loss pins the S buffer until RTO, which keeps the activation region full
longer and produces the most backpressure (8 episodes), the worst p99 and the
highest retransmission count.</li>
<li><b>Recompute</b> never touches S or the S→host path, so S degradation and
S-side ACK loss cannot affect it: its p99 stays flat (~7 ticks) across the load
sweep. The price is a resident stem-weight copy on <i>each</i> head and extra
head compute, giving the largest touched memory.</li>
<li>All three correct policies reproduce the tiny-model golden output for every
request; the overwrite control is the only one that fails, confirming the
checker distinguishes safe buffer management from in-flight corruption.</li>
</ul></div>

</div>
<div id="tip"></div>

<script>
const D = __DATA__;
const tip = document.getElementById('tip');
const W=500, H=300, M={l:52,r:16,t:38,b:46};

function svgEl(tag, attrs){ const e=document.createElementNS('http://www.w3.org/2000/svg',tag);
  for(const k in attrs) e.setAttribute(k,attrs[k]); return e; }
function showTip(html, x, y){ tip.innerHTML=html; tip.style.opacity=1;
  tip.style.left=Math.min(x+14, innerWidth-280)+'px';
  tip.style.top=Math.min(y+14, innerHeight-120)+'px'; }
function hideTip(){ tip.style.opacity=0; }

function axes(svg, x0,x1,y0,y1, xLabel,yLabel,title, xTicks,yTicks, fmt){
  svg.appendChild(svgEl('text',{x:M.l+(W-M.l-M.r)/2,y:22,'text-anchor':'middle',class:'title'})).textContent=title;
  const pw=W-M.l-M.r, ph=H-M.t-M.b;
  yTicks.forEach(v=>{ const y=M.t+ph-(v-y0)/(y1-y0)*ph;
    svg.appendChild(svgEl('line',{x1:M.l,x2:W-M.r,y1:y,y2:y,class:'gridline'}));
    const t=svgEl('text',{x:M.l-7,y:y+4,'text-anchor':'end',class:'ax-label'});
    t.textContent=fmt?fmt(v):v; svg.appendChild(t); });
  xTicks.forEach(v=>{ const x=M.l+(v-x0)/(x1-x0)*pw;
    const t=svgEl('text',{x,y:H-M.b+18,'text-anchor':'middle',class:'ax-label'});
    t.textContent=v; svg.appendChild(t); });
  svg.appendChild(svgEl('line',{x1:M.l,y1:M.t,x2:M.l,y2:H-M.b,class:'axis'}));
  svg.appendChild(svgEl('line',{x1:M.l,y1:H-M.b,x2:W-M.r,y2:H-M.b,class:'axis'}));
  const xl=svgEl('text',{x:M.l+pw/2,y:H-6,'text-anchor':'middle',class:'ax-label'});
  xl.textContent=xLabel; svg.appendChild(xl);
  const yl=svgEl('text',{x:14,y:M.t+ph/2,'text-anchor':'middle',class:'ax-label',
    transform:`rotate(-90 14 ${M.t+ph/2})`}); yl.textContent=yLabel; svg.appendChild(yl);
}
function legend(svg, items){ const g=svgEl('g',{}); let x=M.l;
  items.forEach(([c,l])=>{ const r=svgEl('rect',{x,y:M.t-14,width:11,height:11,rx:3,fill:c});
    const t=svgEl('text',{x:x+15,y:M.t-4,class:'ax-label'}); t.textContent=l;
    g.appendChild(r); g.appendChild(t); x+=15+ l.length*7.2+18; });
  svg.appendChild(g); }

// ---- chart 1: grouped bars, p99 baseline vs stress
function chart1(){
  const svg=svgEl('svg',{viewBox:`0 0 ${W} ${H}`}); const root=document.getElementById('c1');
  const pol=D.policies.filter(p=>p!=='overwrite');
  const rows=pol.map(p=>{ const b=D.metrics.find(r=>r.scenario==='baseline'&&r.policy===p);
    const s=D.metrics.find(r=>r.scenario==='stress'&&r.policy===p);
    return {p, base:+b.p99_latency, stress:+s.p99_latency}; });
  const y1=20, max=Math.max(...rows.flatMap(r=>[r.base,r.stress]))*1.15;
  axes(svg,0,1,0,max,'scenario','p99 latency (ticks)','p99: baseline vs stress',
    [0,1],[0,5,10,15,20]);
  const pw=W-M.l-M.r, ph=H-M.t-M.b, groupW=pw/2, bw=26;
  const groups=[['base',0],['stress',1]];
  groups.forEach(([key,gi])=>{
    pol.forEach((p,pi)=>{ const v=rows[pi][key];
      const x=M.l+gi*groupW+groupW/2+(pi-1)*(bw+4)-bw/2;
      const h=v/max*ph, y=H-M.b-h;
      const r=svgEl('rect',{x,y,width:bw,height:h,rx:4,fill:D.colors[p]});
      r.addEventListener('mousemove',e=>showTip(
        `<div class="row"><span class="dot" style="background:${D.colors[p]}"></span>
         <b>${D.labels[p]}</b></div>${key}: ${v} ticks`, e.clientX,e.clientY));
      r.addEventListener('mouseleave',hideTip); svg.appendChild(r);
      const t=svgEl('text',{x:x+bw/2,y:y-4,'text-anchor':'middle',class:'ax-label'});
      t.textContent=v; svg.appendChild(t); });
    const t=svgEl('text',{x:M.l+gi*groupW+groupW/2,y:H-M.b+34,'text-anchor':'middle',class:'ax-label'});
    t.textContent=key; svg.appendChild(t); });
  legend(svg,pol.map(p=>[D.colors[p],D.labels[p]])); root.appendChild(svg);
}

// ---- chart 2: touched peak bars (stress), with correctness colouring
function chart2(){
  const svg=svgEl('svg',{viewBox:`0 0 ${W} ${H}`}); const root=document.getElementById('c2');
  const rows=D.metrics.filter(r=>r.scenario==='stress');
  const max=Math.max(...rows.map(r=>+r.touched_peak_bytes))*1.12;
  axes(svg,0,3,0,max,'policy','touched-peak (bytes)','Peak memory touched (stress)',
    [0,1,2,3],[0,5000,10000,15000],v=>v/1000+'k');
  const pw=W-M.l-M.r, ph=H-M.t-M.b, slot=pw/4, bw=46;
  rows.forEach((r,i)=>{ const v=+r.touched_peak_bytes, p=r.policy;
    const x=M.l+i*slot+slot/2-bw/2, h=v/max*ph, y=H-M.b-h;
    const rect=svgEl('rect',{x,y,width:bw,height:h,rx:4,fill:D.colors[p]});
    rect.addEventListener('mousemove',e=>showTip(
      `<div class="row"><span class="dot" style="background:${D.colors[p]}"></span>
       <b>${D.labels[p]}</b></div>touched peak ${v} B<br>host peak ${r.host_peak_bytes} B<br>
       correct ${r.correct_requests}/${r.requests}`,e.clientX,e.clientY));
    rect.addEventListener('mouseleave',hideTip); svg.appendChild(rect);
    const t=svgEl('text',{x:x+bw/2,y:y-4,'text-anchor':'middle',class:'ax-label'});
    t.textContent=v; svg.appendChild(t);
    const l=svgEl('text',{x:x+bw/2,y:H-M.b+16,'text-anchor':'middle',class:'ax-label'});
    l.textContent=p; svg.appendChild(l); });
  root.appendChild(svg);
}

// ---- generic line chart from sweep data
function lineChart(elId, yKey, yLabel, title, fmt){
  const svg=svgEl('svg',{viewBox:`0 0 ${W} ${H}`}); const root=document.getElementById(elId);
  const rates=[...new Set(D.sweep.map(r=>+r.arrival_rate))].sort((a,b)=>a-b);
  const pol=D.policies.filter(p=>p!=='overwrite');
  const allV=D.sweep.filter(r=>pol.includes(r.policy)).map(r=>+r[yKey]);
  const y0=Math.min(...allV)*0.92, y1=Math.max(...allV)*1.08;
  axes(svg,rates[0],rates[rates.length-1],y0,y1,'arrival rate (req/tick)',
    yLabel,title,rates,
    Array.from({length:5},(_,i)=>y0+(y1-y0)*i/4),fmt);
  const pw=W-M.l-M.r, ph=H-M.t-M.b;
  const X=v=>M.l+(v-rates[0])/(rates[rates.length-1]-rates[0])*pw;
  const Y=v=>M.t+ph-(v-y0)/(y1-y0)*ph;
  const cross=svgEl('line',{y1:M.t,y2:H-M.b,stroke:'var(--axis)','stroke-dasharray':'3 3',opacity:0});
  svg.appendChild(cross);
  pol.forEach(p=>{ const pts=rates.map(rt=>{ const r=D.sweep.find(x=>x.policy===p&&+x.arrival_rate===rt);
      return [X(rt),Y(+r[yKey]),+r[yKey],rt]; });
    svg.appendChild(svgEl('polyline',{points:pts.map(q=>q[0]+','+q[1]).join(' '),
      fill:'none',stroke:D.colors[p],'stroke-width':2.2}));
    pts.forEach(q=>{ const c=svgEl('circle',{cx:q[0],cy:q[1],r:5.5,fill:D.colors[p],
      stroke:'var(--surface)','stroke-width':2});
      c.addEventListener('mousemove',e=>{ cross.setAttribute('x1',q[0]);cross.setAttribute('x2',q[0]);
        cross.setAttribute('opacity',1);
        showTip(`<div class="row"><span class="dot" style="background:${D.colors[p]}"></span>
          <b>${D.labels[p]}</b></div>rate ${q[3]}<br>${yLabel}: ${q[2]}`,e.clientX,e.clientY); });
      c.addEventListener('mouseleave',()=>{cross.setAttribute('opacity',0);hideTip();});
      svg.appendChild(c); });
    const last=pts[pts.length-1];
    const t=svgEl('text',{x:last[0]-6,y:last[1]-8,'text-anchor':'end',class:'series-label',
      fill:D.colors[p]}); t.textContent=p; svg.appendChild(t); });
  root.appendChild(svg);
}

chart1(); chart2();
lineChart('c3','p99_latency','p99 latency (ticks)','p99 latency vs offered load (stress)');
lineChart('c4','touched_peak_bytes','touched-peak (bytes)','Peak touched memory vs load',v=>(v/1000).toFixed(1)+'k');
</script>
</body></html>"""


if __name__ == "__main__":
    build()
