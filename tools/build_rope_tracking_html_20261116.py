"""Build the single-file HTML tracking replay around the v4 10 Hz MP4."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKS = ROOT / "Plan/evidence/thin-wire/20261116-single-line-marks-v1/marks.json"
OUT = ROOT / "Plan/evidence/thin-wire/20261116-tracking-html/单线跟踪回放.html"

payload = json.loads(MARKS.read_text(encoding="utf8"))
run = next(s for s in payload["sessions"] if s["session"].endswith("跑动"))
compact = []
for rec in run["records"]:
    track = rec["tracks"][0] if rec.get("tracks") else None
    if track is None:
        compact.append({"f": rec["frame"], "d": None, "s": "BOOTSTRAP",
                        "r": "NONE", "a": 0.0, "l": None})
    else:
        compact.append({"f": rec["frame"], "d": round(float(track["nearest_distance_m"]), 1),
                        "s": track["state"], "r": track["evidence_role"],
                        "a": round(float(rec.get("age_s", 0.0)), 2),
                        "l": round(float(track.get("span_m", 0.0)), 2)})
data = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))

html = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>单线跟踪回放 · 20261116</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%230d1516'/%3E%3Cpath d='M5 23L27 9' stroke='%2367dfb2' stroke-width='3'/%3E%3Ccircle cx='5' cy='23' r='3' fill='%23f0b35b'/%3E%3C/svg%3E">
<style>
:root{
  --bg:#0b1417; --panel:#111d1f; --panel-2:#162528; --line:#29413d;
  --ink:#e7efea; --muted:#8fa6a0; --dim:#607a73;
  --mint:#67dfb2; --amber:#f0b35b; --red:#e27766;
  --mono:"Cascadia Mono","Consolas","Microsoft YaHei",monospace;
  --sans:"Microsoft YaHei","Noto Sans SC",sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans)}
body{min-height:100vh;background-image:
  linear-gradient(rgba(35,58,55,.18) 1px,transparent 1px),
  linear-gradient(90deg,rgba(35,58,55,.18) 1px,transparent 1px);
  background-size:48px 48px,48px 48px;background-position:center top}
a{color:var(--mint)}
.wrap{width:min(1180px,calc(100% - 32px));margin:0 auto;padding:22px 0 34px}
.top{display:flex;align-items:flex-end;justify-content:space-between;gap:18px;
  border-bottom:1px solid var(--line);padding-bottom:16px}
.brand{display:flex;align-items:center;gap:12px;min-width:0}
.brand b{font-family:var(--mono);font-size:12px;letter-spacing:.12em;color:var(--mint);
  border:1px solid var(--line);padding:5px 7px;font-weight:600}
.brand h1{font-size:clamp(22px,3vw,38px);line-height:1.05;margin:0;letter-spacing:-.03em}
.brand p{margin:0;color:var(--muted);font-size:12px;line-height:1.5}
.meta{font-family:var(--mono);font-size:11px;color:var(--muted);text-align:right;
  line-height:1.7;white-space:nowrap}
.layout{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(260px,.75fr);
  gap:22px;padding-top:22px;align-items:start}
.stage{min-width:0}
.right-rail{min-width:0;display:flex;flex-direction:column}
.video-frame{position:relative;background:var(--panel);border:1px solid var(--line);
  box-shadow:0 18px 45px rgba(0,0,0,.32);overflow:hidden}
.video-frame:after{content:"";position:absolute;inset:0;pointer-events:none;
  background:linear-gradient(180deg,rgba(8,17,18,.18),transparent 22%,transparent 76%,rgba(8,17,18,.32))}
video{display:block;width:100%;aspect-ratio:984/672;background:#0b1417;object-fit:contain}
.video-poster{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;background:#0b1417;z-index:1}
.video-poster.hidden{display:none}
.poster-caption{position:absolute;right:14px;top:12px;z-index:2;font-family:var(--mono);font-size:10px;
  color:var(--muted);background:rgba(9,20,21,.78);border:1px solid var(--line);padding:6px 8px}
.poster-caption.hidden{display:none}
.click-hint{position:absolute;left:14px;bottom:12px;z-index:2;display:flex;gap:8px;align-items:center;
  font-size:12px;color:#d8e7df;background:rgba(9,20,21,.78);border:1px solid var(--line);
  padding:8px 10px;cursor:pointer}
.click-hint svg{width:15px;height:15px;flex:0 0 auto}
.click-hint.hidden{display:none}
.transport{display:flex;align-items:center;gap:8px;flex-wrap:wrap;
  border:1px solid var(--line);border-top:0;background:var(--panel);padding:10px}
.btn{min-width:40px;height:40px;display:inline-flex;align-items:center;justify-content:center;
  background:var(--panel-2);border:1px solid var(--line);color:var(--ink);font-family:var(--mono);
  font-size:11px;cursor:pointer;transition:background .15s,border-color .15s,color .15s}
.btn:hover{border-color:#4c6d65;background:#1a2d2e}
.btn:focus-visible{outline:2px solid var(--mint);outline-offset:2px}
.btn.active{color:var(--mint);border-color:var(--mint);background:#132b26}
.btn.play{width:46px;color:var(--mint)}
.btn svg{width:16px;height:16px}
.speed{display:flex;gap:4px;margin-left:4px}
.speed .btn{height:32px;min-width:42px}
.scrub-wrap{display:flex;align-items:center;gap:8px;flex:1;min-width:160px}
.scrub{width:100%;accent-color:var(--mint);height:26px}
.clock{font-family:var(--mono);font-size:11px;color:var(--muted);white-space:nowrap}
.telemetry{border:1px solid var(--line);background:var(--panel);padding:16px 16px 14px;
  min-width:0;position:relative}
.telemetry:before{content:"";position:absolute;left:0;top:0;width:3px;height:100%;
  background:linear-gradient(var(--mint),var(--amber));opacity:.6}
.eyebrow{font-family:var(--mono);font-size:10px;letter-spacing:.12em;color:var(--dim);margin-bottom:16px}
.big-range{display:flex;align-items:baseline;gap:8px;line-height:.9}
.big-range span{font-family:var(--mono);font-size:clamp(44px,6.5vw,72px);letter-spacing:-.08em;
  color:var(--ink);font-variant-numeric:tabular-nums}
.big-range small{font-family:var(--mono);font-size:12px;color:var(--muted)}
.state{margin-top:14px;min-height:26px;font-family:var(--mono);font-size:12px;color:var(--mint);
  letter-spacing:.06em;border-top:1px solid var(--line);padding-top:10px}
.role{display:flex;align-items:center;gap:8px;margin-top:8px;font-family:var(--mono);
  font-size:11px;color:var(--muted)}
.dot{width:8px;height:8px;background:var(--mint);box-shadow:0 0 0 4px rgba(103,223,178,.09)}
.dot.pred{background:var(--amber);box-shadow:0 0 0 4px rgba(240,179,91,.09)}
.dot.off{background:var(--dim);box-shadow:none}
.readouts{display:grid;grid-template-columns:1fr 1fr;gap:0;margin:16px 0 14px;
  border-top:1px solid var(--line);border-left:1px solid var(--line)}
.readouts div{padding:9px 10px;border-right:1px solid var(--line);border-bottom:1px solid var(--line)}
.readouts dt{font-size:10px;color:var(--dim);margin-bottom:4px}
.readouts dd{margin:0;font-family:var(--mono);font-size:13px;color:var(--ink);font-variant-numeric:tabular-nums}
.scale-wrap{position:relative;height:154px;margin:8px 4px 0 30px;border-left:1px solid var(--line)}
.scale-label{position:absolute;right:calc(100% + 8px);font-family:var(--mono);font-size:10px;
  color:var(--dim);transform:translateY(-50%);white-space:nowrap}
.scale-line{position:absolute;left:0;top:0;bottom:0;width:1px;background:var(--line)}
.scale-fill{position:absolute;left:0;bottom:0;width:1px;background:var(--mint);opacity:.45}
.marker{position:absolute;left:-5px;width:11px;height:11px;border:1px solid var(--mint);
  background:var(--panel);transform:translateY(50%);transition:bottom .08s linear,background .15s}
.marker.pred{border-color:var(--amber)}
.scale-note{font-family:var(--mono);font-size:10px;color:var(--dim);margin-top:8px;
  display:flex;justify-content:space-between}
.side-note{border:1px solid var(--line);border-top:0;background:var(--panel);padding:14px 16px}
.side-note .eyebrow{margin-bottom:10px}
.side-note p{font-size:12px;line-height:1.7;color:var(--muted);margin:0 0 12px}
.legend{display:flex;flex-direction:column;gap:8px;border-top:1px solid var(--line);padding-top:10px}
.legend-row{display:flex;align-items:center;gap:8px;font-family:var(--mono);font-size:10px;color:var(--muted)}
.legend-swatch{width:9px;height:9px;border:1px solid var(--mint)}
.legend-swatch.pred{border-color:var(--amber)}
.notes{margin-top:28px;border-top:1px solid var(--line);padding-top:18px}
.notes-head{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin-bottom:14px}
.notes-head h2{font-size:17px;margin:0;font-weight:600;letter-spacing:-.02em}
.notes-head span{font-family:var(--mono);font-size:10px;color:var(--dim)}
.notes-grid{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid var(--line)}
.note{padding:14px 16px 2px 0;border-right:1px solid var(--line);min-width:0}
.note:last-child{border-right:0;padding-right:0}
.note-num{font-family:var(--mono);font-size:10px;color:var(--amber);margin-bottom:9px}
.note h3{font-size:16px;margin:0 0 6px;font-weight:600}
.note p{font-size:12px;line-height:1.65;color:var(--muted);margin:0}
.foot{display:flex;justify-content:space-between;gap:16px;border-top:1px solid var(--line);
  margin-top:24px;padding-top:14px;font-family:var(--mono);font-size:10px;color:var(--dim);
  line-height:1.6}
@media (max-width:860px){
  .wrap{width:min(calc(100% - 24px),720px);padding-top:16px}
  .top{align-items:flex-start;flex-direction:column;gap:10px}
  .meta{text-align:left;white-space:normal}
  .layout{grid-template-columns:1fr;gap:14px;padding-top:16px}
  .telemetry{order:0}
  .side-note{order:1}
  .notes-grid{grid-template-columns:1fr}
  .note{border-right:0;border-bottom:1px solid var(--line);padding:14px 0}
  .foot{flex-direction:column}
}
@media (max-width:480px){
  .transport{padding:8px}
  .scrub-wrap{order:3;flex-basis:100%}
  .big-range span{font-size:54px}
}
@media (prefers-reduced-motion:reduce){
  *{scroll-behavior:auto!important}
  .marker{transition:none}
}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="brand">
      <b>NA70</b>
      <div>
        <h1>单线跟踪回放</h1>
        <p>20261116 · 第 9 段跑动 · v4 因果跟踪 · 10 Hz 标记平滑</p>
      </div>
    </div>
    <div class="meta">SOURCE: v4 tracks + single-line marks<br>VIDEO: 984 × 672 / 10 fps / 46.4 s<br>BOX: 0.12 m half-width</div>
  </header>

  <main class="layout">
    <section class="stage" aria-label="跟踪视频">
      <div class="video-frame">
        <video id="video" src="assets/tracking.mp4" muted loop playsinline preload="metadata"></video>
        <img class="video-poster" id="poster" src="assets/poster.png" alt="跟踪框预览：25 秒，64.9 米">
        <span class="poster-caption" id="posterCaption">封面预览 · 25.0 s / 64.9 m</span>
        <div class="click-hint" id="hint" role="button" tabindex="0" aria-label="播放跟踪回放">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M8 5l11 7-11 7z"/></svg>
          <span>点击播放 10 Hz 回放</span>
        </div>
      </div>
      <div class="transport">
        <button class="btn play" id="play" aria-label="播放">
          <svg id="playIcon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M8 5l11 7-11 7z"/></svg>
        </button>
        <div class="speed" aria-label="播放速度">
          <button class="btn" data-speed="0.5">0.5×</button>
          <button class="btn active" data-speed="1">1×</button>
          <button class="btn" data-speed="2">2×</button>
        </div>
        <button class="btn" id="prev" aria-label="上一帧">−1</button>
        <button class="btn" id="next" aria-label="下一帧">+1</button>
        <button class="btn" id="restart" aria-label="回到开始">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6"><path d="M4 5v5h5M5.5 9.5A7 7 0 1 1 5 15"/></svg>
        </button>
        <div class="scrub-wrap">
          <input class="scrub" id="scrub" type="range" min="0" max="463" value="0" step="1" aria-label="回放进度">
          <span class="clock" id="clock">00.0 / 46.4 s</span>
        </div>
      </div>
    </section>

    <div class="right-rail">
      <aside class="telemetry" aria-label="当前跟踪读数">
      <div class="eyebrow">CURRENT TRACK / L1</div>
      <div class="big-range"><span id="range">—</span><small>m</small></div>
      <div class="state" id="state">WAIT LOCK</div>
      <div class="role"><span class="dot off" id="dot"></span><span id="role">NONE</span></div>
      <dl class="readouts">
        <div><dt>帧</dt><dd id="frame">000 / 463</dd></div>
        <div><dt>证据</dt><dd id="evidence">—</dd></div>
        <div><dt>框长</dt><dd id="span">—</dd></div>
        <div><dt>预测年龄</dt><dd id="age">—</dd></div>
      </dl>
      <div class="scale-wrap" aria-label="距离刻度">
        <span class="scale-label" style="bottom:100%">85 m</span>
        <span class="scale-label" style="bottom:60%">63 m</span>
        <span class="scale-label" style="bottom:20%">41 m</span>
        <span class="scale-label" style="bottom:0%">30 m</span>
        <div class="scale-line"></div>
        <div class="scale-fill" id="scaleFill"></div>
        <div class="marker" id="marker"></div>
      </div>
      <div class="scale-note"><span>远</span><span>近</span></div>
      </aside>
      <div class="side-note">
        <div class="eyebrow">READING THE REPLAY</div>
        <p>首屏停在 25.0 s 的代表帧；按播放继续，按「回到开始」从第 0 帧看起。点云只显示固定 ROI 内、扣掉静态背景后的回波。</p>
        <div class="legend">
          <div class="legend-row"><span class="legend-swatch"></span>绿框：0.5 s 实测当前更新</div>
          <div class="legend-row"><span class="legend-swatch pred"></span>橙框：相邻更新插值 / 保持</div>
          <div class="legend-row"><span class="legend-swatch" style="border-color:var(--dim)"></span>框：3D OBB 在 BEV 的投影</div>
        </div>
      </div>
    </div>
  </main>

  <section class="notes">
    <div class="notes-head">
      <h2>这次回放看什么</h2>
      <span>DEVELOPMENT_DIAGNOSTIC / NO POINT LABELS</span>
    </div>
    <div class="notes-grid">
      <article class="note">
        <div class="note-num">01 / ZERO FALSE LOCK</div>
        <h3>第 1 段不误锁</h3>
        <p>无绳背景 120 个更新全部不出框。视频里的每个框都来自第 9 段有绳回放，不拿无绳段做正例。</p>
      </article>
      <article class="note">
        <div class="note-num">02 / REACQUIRE</div>
        <h3>丢线后回原距离</h3>
        <p>5 次重捕落在 79.3 / 75.1 / 68.8 / 63.2 / 54.7 m，没有跳到 20–30 m 的近处结构。</p>
      </article>
      <article class="note">
        <div class="note-num">03 / 10 HZ</div>
        <h3>0.5 s 检测铺成逐帧</h3>
        <p>449 / 464 帧有标记；绿色是 0.5 s 当前更新，橙色是相邻更新插值或保持。最大相邻跳变 0.57 m。</p>
      </article>
    </div>
  </section>

  <footer class="foot">
    <span>数据: radar_capture_data/20261116 · 第 9 段 · 464 帧 · 固定机位</span>
    <span>边界: 无逐点真值；真实 200 m / 运动平台仍 NOT_EVALUATED</span>
  </footer>
</div>

<script>
const MARKS = __MARKS__;
const total = MARKS.length - 1;
const START_FRAME = 250;
const video = document.getElementById('video');
const playBtn = document.getElementById('play');
const playIcon = document.getElementById('playIcon');
const hint = document.getElementById('hint');
const poster = document.getElementById('poster');
const posterCaption = document.getElementById('posterCaption');
const scrub = document.getElementById('scrub');
const clock = document.getElementById('clock');
const rangeEl = document.getElementById('range');
const stateEl = document.getElementById('state');
const roleEl = document.getElementById('role');
const dot = document.getElementById('dot');
const frameEl = document.getElementById('frame');
const evidenceEl = document.getElementById('evidence');
const spanEl = document.getElementById('span');
const ageEl = document.getElementById('age');
const marker = document.getElementById('marker');
const scaleFill = document.getElementById('scaleFill');

const ICON_PLAY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M8 5l11 7-11 7z"/></svg>';
const ICON_PAUSE = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><path d="M8 5v14M16 5v14"/></svg>';

function hidePoster(){
  poster.classList.add('hidden');
  posterCaption.classList.add('hidden');
}
function pad(n){return String(n).padStart(3,'0');}
function fmt(v, digits=1){return v == null ? '—' : Number(v).toFixed(digits);}

function setFrame(i){
  i = Math.max(0, Math.min(total, Number(i) || 0));
  const m = MARKS[i];
  frameEl.textContent = pad(m.f) + ' / ' + pad(total);
  const live = m.d != null;
  rangeEl.textContent = live ? fmt(m.d, 1) : '—';
  stateEl.textContent = m.s || 'BOOTSTRAP';
  if (!live){
    roleEl.textContent = '等待锁定 / 无当前框';
    evidenceEl.textContent = '—';
    rangeEl.style.color = 'var(--muted)';
    stateEl.style.color = 'var(--muted)';
    dot.className = 'dot off';
  } else {
    const measured = m.r === 'MEASURED_CURRENT';
    roleEl.textContent = measured ? '实测当前更新' : '插值 / 保持（预测）';
    evidenceEl.textContent = measured ? 'MEASURED' : 'PREDICTED';
    rangeEl.style.color = 'var(--ink)';
    stateEl.style.color = m.s === 'LOST' ? 'var(--red)' : (measured ? 'var(--mint)' : 'var(--amber)');
    dot.className = 'dot' + (measured ? '' : ' pred');
  }
  spanEl.textContent = live ? fmt(m.l, 2) + ' m' : '—';
  ageEl.textContent = live ? fmt(m.a, 2) + ' s' : '—';
  const markerPos = live ? Math.max(0, Math.min(100, (m.d - 30) / 55 * 100)) : 0;
  marker.style.bottom = markerPos + '%';
  marker.classList.toggle('pred', live && m.r !== 'MEASURED_CURRENT');
  scaleFill.style.height = markerPos + '%';
  if (document.activeElement !== scrub) scrub.value = m.f;
}

function syncFromVideo(){
  const i = Math.min(total, Math.round(video.currentTime * 10));
  setFrame(i);
  clock.textContent = video.currentTime.toFixed(1).padStart(4,'0') + ' / ' + (video.duration ? video.duration.toFixed(1) : '46.3') + ' s';
}

function togglePlay(){
  hidePoster();
  if (video.paused) video.play().catch(()=>{});
  else video.pause();
}

playBtn.addEventListener('click', togglePlay);
video.addEventListener('click', togglePlay);
hint.addEventListener('click', togglePlay);
hint.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') togglePlay(); });
video.addEventListener('play', () => {
  playIcon.innerHTML = ICON_PAUSE;
  playBtn.setAttribute('aria-label','暂停');
  hint.classList.add('hidden');
});
video.addEventListener('pause', () => {
  playIcon.innerHTML = ICON_PLAY;
  playBtn.setAttribute('aria-label','播放');
});
video.addEventListener('timeupdate', syncFromVideo);
video.addEventListener('loadedmetadata', () => {
  scrub.max = Math.floor((video.duration || 46.4) * 10);
  video.currentTime = START_FRAME / 10;
  setFrame(START_FRAME);
  clock.textContent = (START_FRAME / 10).toFixed(1).padStart(4,'0') + ' / ' + video.duration.toFixed(1) + ' s';
});
scrub.addEventListener('input', () => {
  hidePoster();
  video.currentTime = Number(scrub.value) / 10;
  setFrame(Number(scrub.value));
  clock.textContent = (Number(scrub.value) / 10).toFixed(1).padStart(4,'0') + ' / ' + video.duration.toFixed(1) + ' s';
});
document.getElementById('prev').addEventListener('click', () => {
  hidePoster();
  video.pause(); const i = Math.min(total, Math.round(video.currentTime * 10) - 1);
  video.currentTime = i / 10; setFrame(i);
});
document.getElementById('next').addEventListener('click', () => {
  hidePoster();
  video.pause(); const i = Math.min(total, Math.round(video.currentTime * 10) + 1);
  video.currentTime = i / 10; setFrame(i);
});
document.getElementById('restart').addEventListener('click', () => {
  hidePoster();
  video.currentTime = 0; setFrame(0); video.play().catch(()=>{});
});
document.querySelectorAll('[data-speed]').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-speed]').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    video.playbackRate = Number(btn.dataset.speed);
  });
});
document.addEventListener('keydown', e => {
  if (e.code === 'Space' && !['INPUT','TEXTAREA','BUTTON'].includes(document.activeElement.tagName)) {
    e.preventDefault(); togglePlay();
  }
});
setFrame(START_FRAME);
</script>
</body>
</html>
"""

html = html.replace("__MARKS__", data)
OUT.write_text(html, encoding="utf8")
print("wrote", OUT, len(html), "chars", len(compact), "marks")
