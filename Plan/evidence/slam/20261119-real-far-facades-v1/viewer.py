"""Standalone Plotly view of measured B-map points and reviewed candidate regions."""

from html import escape
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


COLORS = ("#56e3c4", "#ffc378", "#dda9ff", "#ff8e9e")
RETURN_PATCH_COLOR = "#8dbdff"
PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NA70 真实点云 / 高层立面候选</title>
<style>
  :root { color-scheme: dark; font: 15px/1.5 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; }
  * { box-sizing: border-box; }
  body { margin: 0; color: #ebf4f6; background: #0c1721; }
  main { max-width: 1540px; margin: auto; padding: clamp(16px, 3.1vw, 43px); }
  h1, h2, h3, p { margin: 0; }
  h1 { font-size: clamp(25px, 3.7vw, 43px); line-height: 1.2; margin: 6px 0 8px; letter-spacing: -.035em; }
  header p, .note { color: #aabaC7; }
  .meta { color: #8dd9c9; font-size: 12px; font-weight: 680; letter-spacing: .06em; }
  .workspace { display: grid; grid-template-columns: minmax(0, 1fr) 294px; gap: 15px; align-items: start; margin-top: 22px; }
  .plot { display: flex; flex-direction: column; height: max(560px, 64vh); min-width: 0; background: #08141e; border: 1px solid #2a4050; border-radius: 12px; overflow: hidden; }
  .plot-body { flex: 1; min-height: 0; }
  .controls { display: flex; gap: 6px; padding: 12px 12px 0; }
  .controls button { font: inherit; font-size: 12px; color: #e6f2f4; background: #183040; border: 1px solid #3c6171; border-radius: 5px; padding: 4px 10px; cursor: pointer; }
  .controls button:hover { background: #25515e; }
  .controls button:focus-visible { outline: 2px solid #8dd9c9; outline-offset: 2px; }
  .plotly-notifier { display: none; }
  aside { min-width: 0; display: grid; gap: 9px; }
  h2 { font-size: 15px; padding: 1px 2px; }
  .result { background: #12222f; border: 1px solid #2a4050; border-radius: 9px; padding: 9px 12px; }
  .result h3 { color: var(--series-color); font-size: 14px; line-height: 1.35; }
  .result dl { display: grid; grid-template-columns: 1fr auto; gap: 2px 6px; margin: 5px 0; font-size: 12px; }
  .result dt { color: #aabdc9; }
  .result dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
  .result p, .note { font-size: 12px; }
  .result p { color: #aabdc9; }
  .note { margin-top: 4px; }
  @media (max-width: 980px) {
    .workspace { grid-template-columns: minmax(0, 1fr) 246px; }
  }
  @media (max-width: 735px) {
    .workspace { grid-template-columns: minmax(0, 1fr); gap: 12px; }
    .plot { height: max(420px, 56vh); }
    aside { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    aside h2, .note { grid-column: 1 / -1; }
  }
  @media (max-width: 440px) {
    aside { grid-template-columns: minmax(0, 1fr); }
  }
</style>
</head>
<body>
<main>
  <header>
    <p class="meta">NA70 · 2026-11-11 固定站位记录</p>
    <h1>真实点云 / 高层立面候选</h1>
    <p>灰蓝色为操场及周边实测回波，彩色标出用于复核的远处回波区域。</p>
  </header>
  <div class="workspace">
    <section class="plot" aria-label="操场和远处回波的三维点云">
      <nav class="controls" aria-label="视角预设">
        <button type="button" data-camera="overview">全场斜视</button>
        <button type="button" data-camera="elevation">立面侧视</button>
        <button type="button" data-camera="top">俯视</button>
      </nav>
      <div class="plot-body">__PLOT__</div>
    </section>
    <aside aria-label="选区统计">
      <h2>选区统计</h2>
      __STATS__
      <p class="note">距离为固定旋转中心至回波的三维斜距。区间为第 5 至 95 百分位，括号内为中位数。Z 为调平地图坐标，场地地面约 Z = −2.3 m。F 组可能属于同一建筑或受拼接误差影响，建筑数量需要现场复核。</p>
      <p class="note">拖动旋转，滚轮缩放。点击图例切换图层，双击图例单独查看该层。页面显示实测点的抽样。</p>
    </aside>
  </div>
</main>
</body>
</html>
"""


def _interval(quantiles):
    low, median, high = quantiles
    return f"{low:.1f}–{high:.1f}（{median:.1f}）m"


def _card(region, label, color, return_patch):
    support_label = "贡献停留段" if return_patch else "支持高位结构的停留段"
    dwells = "、".join(str(int(dwell)) for dwell in region["support_dwells"])
    distance = _interval(region["range_m_q05_q50_q95"])
    elevation = _interval(region["z_m_q05_q50_q95"])
    return f"""<article class="result" style="--series-color:{color}">
  <h3>{escape(label)}</h3>
  <dl>
    <dt>斜距</dt><dd>{distance}</dd>
    <dt>Z</dt><dd>{elevation}</dd>
    <dt>保留点数</dt><dd>{int(region["count"]):,}</dd>
  </dl>
  <p>{support_label} · {dwells or '—'}</p>
</article>"""


def write_viewer(path, background_xyz, regions):
    """Write an offline interactive HTML viewer of sampled measured points."""
    background = np.asarray(background_xyz, dtype=np.float32)
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=background[:, 0], y=background[:, 1], z=background[:, 2],
        mode="markers", name="场地实测点", marker=dict(
            color="#829aad", size=1.5, opacity=.39
        ), hoverinfo="skip",
    ))
    cards = []
    for index, region in enumerate(regions):
        xyz = np.asarray(region["xyz"], dtype=np.float32)
        if not len(xyz):
            continue
        return_patch = region.get("kind") == "return_patch"
        color = RETURN_PATCH_COLOR if return_patch else COLORS[index % len(COLORS)]
        group = str(region["id"])
        label = f"{group} · {region.get('label', '高层立面候选')}"
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2],
            mode="markers", name=group, legendgroup=group,
            marker=dict(color=color, size=2.35, opacity=.92),
            hovertemplate=(
                escape(label) + "<br>X %{x:.1f} m<br>Y %{y:.1f} m"
                "<br>Z %{z:.1f} m<extra></extra>"
            ),
        ))
        x, y = np.median(xyz[:, :2], axis=0)
        top = float(region["z_m_q05_q50_q95"][-1])
        fig.add_trace(go.Scatter3d(
            x=[float(x)], y=[float(y)], z=[top + 5 + (index % 3) * 4],
            mode="text", text=[group], showlegend=False, legendgroup=group,
            textfont=dict(color=color, size=15, family="Segoe UI, sans-serif"),
            hoverinfo="skip",
        ))
        cards.append(_card(region, label, color, return_patch))

    def camera(x, y, z):
        return dict(
            eye=dict(x=x, y=y, z=z),
            up=dict(x=0, y=0, z=1),
            projection=dict(type="orthographic"),
        )

    overview = camera(-1.47, 1.14, 1.3)
    elevation = camera(-1.01, .91, .17)
    top = camera(0, -.001, 2.5)
    axis = dict(
        showbackground=True, backgroundcolor="#0c1d29", gridcolor="#31505f",
        zerolinecolor="#5c7785", color="#b5cad6", showspikes=False,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#08141e",
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", color="#dceaf0"),
        margin=dict(l=0, r=0, t=40, b=28),
        legend=dict(
            orientation="h", x=.015, y=.99, xanchor="left", yanchor="bottom",
            bgcolor="rgba(8,20,30,.72)", font=dict(size=11), groupclick="togglegroup",
        ),
        scene=dict(
            aspectmode="data", camera=overview, dragmode="orbit",
            xaxis=dict(axis, title="X (m)"), yaxis=dict(axis, title="Y (m)"),
            zaxis=dict(axis, title="Z (m)"),
        ),
    )
    cameras = json.dumps(dict(overview=overview, elevation=elevation, top=top))
    presets = f"""
      const cameras = {cameras};
      for (const button of document.querySelectorAll('button[data-camera]')) {{
        button.addEventListener('click', () => {{
          Plotly.relayout('{{plot_id}}', {{'scene.camera': cameras[button.dataset.camera]}});
        }});
      }}
    """
    plot = fig.to_html(
        full_html=False, include_plotlyjs=True, div_id="cloud", post_script=presets,
        config=dict(displayModeBar=False, responsive=True, scrollZoom=True),
    )
    Path(path).write_text(
        PAGE.replace("__PLOT__", plot).replace("__STATS__", "\n".join(cards)),
        encoding="utf-8",
    )
