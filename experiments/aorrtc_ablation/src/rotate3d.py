"""Given code: a small 3-D viewer for the notebook. It draws on a plain HTML canvas, so it needs no WebGL."""

import json
import uuid

from IPython.display import HTML

PAGE = """
<div style="background:#fff;width:860px;font-family:sans-serif;border-radius:4px">
  <canvas id="ID" width="1720" height="1180" style="width:860px;height:590px;cursor:grab;touch-action:none"></canvas>
</div>
<script>
(() => {
  const D = DATA, cv = document.getElementById("ID"), g = cv.getContext("2d"), W = 860, H = 590;
  const [lo, hi, size] = [D.lo, D.hi, D.size];
  let yaw, pitch, zoom, drag = null;
  const home = () => { [yaw, pitch, zoom] = D.view; draw(); };
  const unit = p => p.map((v, i) => ((v - lo[i]) / (hi[i] - lo[i]) - 0.5) * size[i]);
  function project(p) {  // turn around the vertical axis, then tilt; the last value is the depth
    const [x, y, z] = unit(p), a = Math.cos(yaw), b = Math.sin(yaw), c = Math.cos(pitch), s = Math.sin(pitch);
    const u = a * x - b * y, v = b * x + a * y, k = 330 * zoom;
    return [W / 2 + k * u, H / 2 + 15 - k * (z * c + v * s), v * c - z * s];
  }
  function path(points, close) {
    g.beginPath();
    points.forEach((p, i) => { const q = project(p); i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]); });
    if (close) g.closePath();
  }
  function text(s, p, dx, dy, font, color) {
    const q = project(p); g.font = font; g.fillStyle = color; g.textAlign = "center"; g.fillText(s, q[0] + dx, q[1] + dy);
  }
  function draw() {
    g.setTransform(2, 0, 0, 2, 0, 0); g.fillStyle = "#fff"; g.fillRect(0, 0, W, H);
    const [x0, y0, z0] = lo, [x1, y1, z1] = hi;
    g.strokeStyle = "#e3e6ea"; g.lineWidth = 1;
    for (const t of D.ticks[0]) { path([[t, y0, z0], [t, y1, z0]]); g.stroke(); }
    for (const t of D.ticks[1]) { path([[x0, t, z0], [x1, t, z0]]); g.stroke(); }
    // Axis labels sit on the floor edges nearest to the viewer, the vertical axis on the leftmost corner.
    const near = (a, b) => project(a)[2] < project(b)[2] ? a : b;
    const ey = near([0, y0, z0], [0, y1, z0])[1], ex = near([x0, 0, z0], [x1, 0, z0])[0];
    const corners = [[x0, y0], [x0, y1], [x1, y0], [x1, y1]].sort((a, b) => project([...a, z0])[0] - project([...b, z0])[0]);
    const [cx, cy] = corners[0], small = "11px sans-serif", big = "13px sans-serif", ink = "#555";
    // An axis seen almost end-on gets no numbers: they would overlap.
    const long = (a, b) => { const p = project(a), q = project(b); return Math.hypot(p[0] - q[0], p[1] - q[1]) > 90; };
    const showX = long([x0, ey, z0], [x1, ey, z0]), showY = long([ex, y0, z0], [ex, y1, z0]), showZ = long([cx, cy, z0], [cx, cy, z1]);
    if (showX) for (const t of D.ticks[0]) text(t, [t, ey, z0], 0, 16, small, ink);
    if (showY) for (const t of D.ticks[1]) if (t !== ey) text(t, [ex, t, z0], 0, 16, small, ink);
    g.strokeStyle = "#999"; path([[cx, cy, z0], [cx, cy, z1]]); g.stroke();
    if (showZ) for (const t of D.ticks[2]) text(t, [cx, cy, t], -14, 4, small, ink);
    if (showX) text(D.names[0], [(x0 + x1) / 2, ey, z0], 0, 34, big, "#222");
    if (showY) text(D.names[1], [ex, (y0 + y1) / 2, z0], 0, 34, big, "#222");
    if (showZ) text(D.names[2], [cx, cy, z1], 20, -10, big, "#222");
    const items = [];  // painter's algorithm: far things first
    for (const s of D.shapes) {
      const depth = s.points.reduce((a, p) => a + project(p)[2], 0) / s.points.length;
      items.push([s.floor ? 1e9 : depth, s]);
    }
    items.sort((a, b) => b[0] - a[0]);
    for (const [, s] of items) {
      g.globalAlpha = s.alpha ?? 1;
      if (s.kind === "dot") {
        const q = project(s.points[0]); g.beginPath(); g.arc(q[0], q[1], s.size, 0, 7); g.fillStyle = s.color; g.fill();
      } else {
        path(s.points, s.kind === "area");
        if (s.kind === "area") { g.fillStyle = s.color; g.fill(); }
        if (s.kind === "line" || s.edge) { g.strokeStyle = s.edge ?? s.color; g.lineWidth = s.width ?? 1; g.stroke(); }
      }
      g.globalAlpha = 1;
    }
    for (const l of D.labels) {  // white outline, so a label stays readable on top of the tree
      const q = project(l.point); g.font = "bold 14px sans-serif"; g.textAlign = "center";
      g.strokeStyle = "#fff"; g.lineWidth = 4; g.strokeText(l.text, q[0], q[1] + l.dy);
      text(l.text, l.point, 0, l.dy, "bold 14px sans-serif", "#111");
    }
    g.textAlign = "left"; g.font = "bold 15px sans-serif"; g.fillStyle = "#222"; g.fillText(D.title, 16, 26);
    g.font = "11px sans-serif"; g.fillStyle = "#777"; g.fillText("drag: rotate    wheel: zoom    double click: reset", 16, 44);
    D.legend.forEach(([name, color], i) => {
      g.fillStyle = color; g.fillRect(W - 215, 18 + 20 * i, 18, 8);
      g.fillStyle = "#333"; g.font = "12px sans-serif"; g.fillText(name, W - 190, 26 + 20 * i);
    });
  }
  cv.onpointerdown = e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); cv.style.cursor = "grabbing"; };
  cv.onpointerup = () => { drag = null; cv.style.cursor = "grab"; };
  cv.onpointermove = e => {
    if (!drag) return;
    yaw += (e.clientX - drag[0]) * 0.008;
    pitch = Math.max(0, Math.min(Math.PI / 2, pitch + (e.clientY - drag[1]) * 0.008));
    drag = [e.clientX, e.clientY]; draw();
  };
  cv.onwheel = e => { e.preventDefault(); zoom = Math.max(0.4, Math.min(6, zoom * Math.exp(-e.deltaY * 0.001))); draw(); };
  cv.ondblclick = home;
  home();
})();
</script>
"""


def view(shapes, lo, hi, ticks, names, title, labels=(), legend=(), size=(1.3, 1.0, 0.9), view=(0.6, 0.45, 1.0)):
    """
    Builds a 3-D figure that can be rotated with the mouse.

    Args:
        shapes (list): Dicts with `kind` ("line", "area" or "dot"), `points` (list of [x, y, z]) and `color`.
            Optional keys: `width`, `size`, `alpha`, `edge` (outline colour) and `floor` (draw below everything else).
        lo (list): Lower ends of the three axes.
        hi (list): Upper ends of the three axes.
        ticks (list): Three lists of tick values.
        names (list): Names of the three axes.
        title (str): Title of the figure.
        labels (list, optional): Dicts with `text`, `point` and `dy` (offset in pixels). Defaults to ().
        legend (list, optional): Pairs (name, colour). Defaults to ().
        size (tuple, optional): Relative lengths of the axes. Defaults to (1.3, 1.0, 0.9).
        view (tuple, optional): First turn and tilt in radians, and the zoom. Defaults to (0.6, 0.45, 1.0).

    Returns:
        IPython.display.HTML: The figure.
    """
    data = {"shapes": shapes, "lo": lo, "hi": hi, "ticks": ticks, "names": names, "title": title,
            "labels": list(labels), "legend": list(legend), "size": size, "view": view}
    return HTML(PAGE.replace("DATA", json.dumps(data)).replace("ID", "v" + uuid.uuid4().hex))
