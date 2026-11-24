"""Offline 3D viewer for locally supported facade meshes and real holdout points."""

from html import escape
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go


COLORS = ("#45d8b5", "#f0b466", "#c79bf1", "#83b5ff")
PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NA70 真实回波支撑的局部立面</title>
<style>
  :root { color-scheme: dark; font: 15px/1.5 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; }
  * { box-sizing: border-box; }
  body { margin: 0; color: #ebf4f6; background: #0c1721; }
  main { max-width: 1520px; margin: auto; padding: clamp(16px, 3.1vw, 44px); }
  h1, h2, h3, p { margin: 0; }
  h1 { font-size: clamp(24px, 3.6vw, 43px); line-height: 1.2; margin: 6px 0 8px; letter-spacing: -.035em; }
  header p, .note { color: #aabac7; }
  .meta { color: #8dd9c9; font-size: 12px; font-weight: 680; letter-spacing: .06em; }
  .layout { display: grid; grid-template-columns: minmax(0, 1fr) 302px; align-items: start; gap: 15px; margin-top: 22px; }
  .plot { display: flex; flex-direction: column; min-width: 0; height: max(560px, 65vh); background: #08141e; border: 1px solid #2a4050; border-radius: 12px; overflow: hidden; }
  .plot-body { flex: 1; min-height: 0; }
  .controls { display: flex; flex-wrap: wrap; gap: 6px; padding: 12px 12px 0; }
  .controls button { font: inherit; font-size: 12px; color: #e6f2f4; background: #183040; border: 1px solid #3c6171; border-radius: 5px; padding: 4px 10px; cursor: pointer; }
  .controls button:hover { background: #25515e; }
  .controls button:focus-visible { outline: 2px solid #8dd9c9; outline-offset: 2px; }
  .plotly-notifier { display: none; }
  aside { min-width: 0; display: grid; gap: 9px; }
  h2 { font-size: 15px; padding: 1px 2px; }
  article { background: #12222f; border: 1px solid #2a4050; border-radius: 9px; padding: 9px 12px; }
  article h3 { color: var(--series-color); font-size: 14px; line-height: 1.35; }
  article dl { display: grid; grid-template-columns: 1fr auto; gap: 2px 6px; margin: 5px 0 0; font-size: 12px; }
  article dt { color: #aabdc9; }
  article dd { margin: 0; text-align: right; font-variant-numeric: tabular-nums; }
  .note { font-size: 12px; }
  @media (max-width: 960px) { .layout { grid-template-columns: minmax(0, 1fr) 254px; } }
  @media (max-width: 735px) {
    .layout { grid-template-columns: minmax(0, 1fr); gap: 12px; }
    .plot { height: max(390px, 56vh); }
    aside { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    aside h2, .note { grid-column: 1 / -1; }
  }
  @media (max-width: 440px) { aside { grid-template-columns: minmax(0, 1fr); } }
</style>
</head>
<body>
<main>
  <header>
    <p class="meta">NA70 · 2026-11-11 固定站位实录</p>
    <h1>真实回波支撑的局部立面</h1>
    <p>彩色网面只覆盖有观测支撑的区域。点击图例可叠加白色留出回波。</p>
  </header>
  <div class="layout">
    <section class="plot" aria-label="局部立面模型和真实点云">
      <nav class="controls" aria-label="视角预设">
        <button type="button" data-view="focus">局部近看</button>
        <button type="button" data-view="overview">全场斜视</button>
        <button type="button" data-view="top">局部俯视</button>
        __PATCH_VIEWS__
      </nav>
      <div class="plot-body">__PLOT__</div>
    </section>
    <aside aria-label="局部立面证据">
      <h2>立面证据</h2>
      __STATS__
      <p class="note">同一停留段的偶数帧用于拟合，奇数帧用于核验网格支撑。表中残差为通过距离门限的奇数帧回波至拟合平面的距离。斜距自固定旋转中心起算。</p>
      <p class="note">场地点云和支撑网格内的奇数帧点为显示抽样。缺测区域保留空白，立面归属有待现场复核。</p>
    </aside>
  </div>
</main>
</body>
</html>
"""


def _card(patch, label, color):
    distance = patch["range_m_q05_q50_q95"][1]
    area = patch.get("supported_area_m2")
    area_row = (
        f"<dt>网面面积</dt><dd>{area:,.1f} m²</dd>" if area is not None else ""
    )
    return f"""<article style="--series-color:{color}">
  <h3>{escape(label)}</h3>
  <dl>
    <dt>斜距中位数</dt><dd>{distance:.1f} m</dd>
    <dt>停留段</dt><dd>{escape(str(patch["dwell"]))}</dd>
    <dt>拟合点 / 留出点</dt><dd>{int(patch["train_count"]):,} / {int(patch["test_count"]):,}</dd>
    <dt>留出残差 P50 / P95</dt><dd>{patch["test_residual_q50_m"]:.2f} / {patch["test_residual_q95_m"]:.2f} m</dd>
    {area_row}
  </dl>
</article>"""


def _camera(x, y, z):
    return dict(
        eye=dict(x=x, y=y, z=z),
        up=dict(x=0, y=0, z=1),
        projection=dict(type="orthographic"),
    )


def _axis_ranges(xyz, padding):
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    margin = np.maximum((high - low) * .15, padding)
    return [
        [float(start), float(end)]
        for start, end in zip(low - margin, high + margin)
    ]


def _patch_view(vertices):
    center = vertices[:, :2].mean(axis=0)
    _, _, axes = np.linalg.svd(vertices[:, :2] - center, full_matrices=False)
    normal = axes[-1]
    if normal @ center > 0:
        normal = -normal
    x, y = (1.9 * normal).tolist()
    return dict(camera=_camera(x, y, .36), ranges=_axis_ranges(vertices, 2))


def write_viewer(path, background_xyz, patches):
    """Write a standalone viewer with fitted meshes and sampled measured points."""
    background = np.asarray(background_xyz, dtype=np.float32)
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=background[:, 0], y=background[:, 1], z=background[:, 2],
        mode="markers", name="实测场地", marker=dict(
            color="#7292a6", size=1.25, opacity=.25,
        ), hoverinfo="skip",
    ))
    cards = []
    model_vertices = []
    holdout_points = []
    patch_views = {}
    patch_buttons = []
    for index, patch in enumerate(patches):
        vertices = np.asarray(patch["vertices"], dtype=np.float32)
        triangles = np.asarray(patch["triangles"], dtype=np.int32)
        if len(vertices) == 0 or len(triangles) == 0:
            continue
        color = COLORS[index % len(COLORS)]
        group = str(patch["id"])
        label = patch.get("label", group)
        caption = group if label == group else f"{group} · {label}"
        view_key = f"patch-{index}"
        patch_views[view_key] = _patch_view(vertices)
        patch_buttons.append(f'<button type="button" data-view="{view_key}">{escape(group)}</button>')
        model_vertices.append(vertices)
        holdout_points.append(np.asarray(patch["test_xyz"], dtype=np.float32).reshape(-1, 3))
        fig.add_trace(go.Mesh3d(
            x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
            i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
            name=group, legendgroup=group, color=color, opacity=.88,
            flatshading=True, lighting=dict(ambient=.90, diffuse=.10),
            hoverinfo="skip", showlegend=True,
        ))
        cards.append(_card(patch, caption, color))

    model = np.concatenate(model_vertices) if model_vertices else background
    if holdout_points:
        holdout = np.concatenate(holdout_points)
        fig.add_trace(go.Scatter3d(
            x=holdout[:, 0], y=holdout[:, 1], z=holdout[:, 2],
            mode="markers", name="留出回波", marker=dict(
                color="#eff7ff", size=1.3, opacity=.52,
            ), hoverinfo="skip", visible="legendonly",
        ))

    local_view = _axis_ranges(model, np.array([3, 3, 2], dtype=np.float32))
    full_view = _axis_ranges(np.vstack((background, model)), 2)
    camera = _camera(-1.46, 1.12, .75)
    axis = dict(
        showbackground=True, backgroundcolor="#0c1d29", gridcolor="#2f4b59",
        zerolinecolor="#577482", color="#b5cad6", showspikes=False,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#08141e",
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", color="#dceaf0"),
        margin=dict(l=0, r=0, t=44, b=25),
        legend=dict(
            orientation="h", x=.015, y=.99, xanchor="left", yanchor="bottom",
            bgcolor="rgba(8,20,30,.72)", font=dict(size=11), groupclick="togglegroup",
        ),
        scene=dict(
            aspectmode="data", camera=camera, dragmode="orbit",
            xaxis=dict(axis, title="X (m)", range=local_view[0]),
            yaxis=dict(axis, title="Y (m)", range=local_view[1]),
            zaxis=dict(axis, title="Z (m)", range=local_view[2]),
        ),
    )
    views = dict(
        focus=dict(camera=camera, ranges=local_view),
        overview=dict(camera=_camera(-1.47, 1.14, 1.3), ranges=full_view),
        top=dict(camera=_camera(0, -.001, 2.5), ranges=local_view),
    )
    views.update(patch_views)
    presets = f"""
      const views = {json.dumps(views)};
      for (const button of document.querySelectorAll('button[data-view]')) {{
        button.addEventListener('click', () => {{
          const view = views[button.dataset.view];
          const [x, y, z] = view.ranges;
          Plotly.relayout('{{plot_id}}', {{
            'scene.xaxis.range': x, 'scene.yaxis.range': y,
            'scene.zaxis.range': z, 'scene.camera': view.camera
          }});
        }});
      }}
    """
    plot = fig.to_html(
        full_html=False, include_plotlyjs=True, div_id="cloud", post_script=presets,
        config=dict(displayModeBar=False, responsive=True, scrollZoom=True),
    )
    Path(path).write_text(
        PAGE.replace("__PLOT__", plot)
        .replace("__STATS__", "\n".join(cards))
        .replace("__PATCH_VIEWS__", "\n".join(patch_buttons)),
        encoding="utf-8",
    )
