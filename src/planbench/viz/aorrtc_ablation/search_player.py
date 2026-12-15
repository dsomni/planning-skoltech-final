"""Given code: records one `aorrtc` run on the `discs` map and replays it step by step in the notebook."""

import json
import uuid

import numpy as np
from IPython.display import HTML

from . import aorrtc as A

STEPS = ["draw a useful state and a cost (L15, L16)", "choose a parent (L17)", "step towards the state (L18, L19)",
         "look for a cheaper parent (L27-L32)", "let the other tree connect (L21)", "new best path, lower c_max (L5-L8)"]


class _SpaceSpy:
    """Passes everything on to the real space, and reports samples and collision checks."""

    def __init__(self, space, recorder):
        self._space, self._recorder = space, recorder

    def __getattr__(self, name):
        return getattr(self._space, name)

    def sample(self, rng):
        x = self._space.sample(rng)
        self._recorder.samples.append(x)
        return x

    def is_motion_valid(self, a, b):
        ok = self._space.is_motion_valid(a, b)
        self._recorder.on_motion(a, b, ok)
        return ok


class _Recorder:
    """Wraps the functions of `aorrtc.py` while one run is recorded. The functions themselves are not changed."""

    NAMES = ("nearest", "extend", "connect", "rrt_connect")

    def __init__(self, task, budget):
        self.task, self.space, self.budget = task, task.space, budget
        self.frames, self.searches, self.solutions, self.samples = [], [], [], []
        self.inside, self.count, self.grow, self.blocked, self.refused = None, [1, 1], 0, None, False
        self.real = {name: getattr(A, name) for name in self.NAMES}

    def __enter__(self):
        for name in self.NAMES:
            setattr(A, name, getattr(self, name))
        return self

    def __exit__(self, *_):
        for name, function in self.real.items():
            setattr(A, name, function)

    def side(self, tree):
        return 0 if np.array_equal(tree.root, self.task.start) else 1

    def frame(self, step, text, marks=(), path=None, old=None):
        self.frames.append({"k": step, "t": text, "s": len(self.searches) - 1, "n": list(self.count), "w": self.budget.work, "g": self.grow,
                            "m": [[m[0], *np.round(np.concatenate([np.ravel(p) for p in m[1:]]), 3).tolist()] for m in marks],
                            "p": None if path is None else np.round(path, 3).tolist(), "o": None if old is None else np.round(old, 3).tolist()})

    # The wrappers: each one calls the real function and adds frames.
    def rrt_connect(self, space, start, goal, c_max, rng, budget, opts):
        self.searches.append({"c": None if np.isinf(c_max) else float(c_max)})
        self.count, self.grow, self.c_max = [1, 1], 0, c_max
        bound = "any path is accepted" if np.isinf(c_max) else f"only paths cheaper than c_max = {c_max:.3f} count, so only the ellipse is useful"
        self.frame(-1, f"Search {len(self.searches)} starts with two new trees: {bound}.")
        self.samples = []
        result = self.real["rrt_connect"](space, start, goal, c_max, rng, budget, opts)
        for key, tree in (("a", result.start_tree), ("b", result.goal_tree)):
            self.searches[-1][key] = {"x": np.round(tree.states, 3).tolist(), "p": list(tree.parent)}
        if result.path is not None:
            self.raw = result.path
            self.frame(5, f"The trees meet. The path costs {self.length(result.path):.3f}.", path=result.path)
        return result

    def simplify(self, path):
        short = self.real_simplify(path)
        self.frame(5, f"Shortcutting lowers the cost from {self.length(path):.3f} to {self.length(short):.3f}. This is the next c_max.", path=short, old=path)
        return short

    def length(self, path):
        return sum(self.space.distance(a, b) for a, b in zip(path[:-1], path[1:]))

    def nearest(self, space, tree, x, c=np.inf, alpha=1.0):
        if self.inside:
            i = self.real["nearest"](space, tree, x, c, alpha)
            self.refused = i is None
            return i
        self.grow = self.side(tree)
        name, rejected = ("start", "goal")[self.grow], self.samples[:-1]
        text = f"The {name} tree grows. Draw a state x"
        text += f" ({len(rejected)} outside the ellipse rejected)" if rejected else ""
        if np.isinf(c):
            text += ". There is no bound on the cost yet."
        else:
            g = space.distance(tree.root, x)
            h = space.distance(self.task.goal if self.grow == 0 else self.task.start, x)
            text += f" and a cost c_rand = {c:.2f}, between {g:.2f} and {self.c_max - h:.2f}."
        marks = [("r", p) for p in rejected[-150:]] + [("x", x)]
        self.frame(0, text, marks)
        self.samples = []
        i = self.real["nearest"](space, tree, x, c, alpha)
        if i is None:
            self.frame(1, "No vertex can reach x for less than c_rand. Skip this round and swap the trees.", [("x", x)])
        else:
            cost = tree.costs[i] + space.distance(tree.states[i], x)
            how = "It is the nearest vertex" if np.isinf(c) else f"Through it, x costs {cost:.2f} < {c:.2f}"
            self.frame(1, f"Choose the parent. {how}.", [("d", tree.states[i], x), ("v", tree.states[i]), ("x", x)])
        self.x_rand = x
        return i

    def on_motion(self, a, b, ok):
        if self.inside:
            self.blocked = None if ok else (a, b)
        elif not ok:
            self.frame(2, "The step hits an obstacle. Skip this round and swap the trees.", [("x", self.x_rand), ("b", a, b)])

    def extend(self, space, tree, i_near, x_new, rng, opts):
        before, near = self.inside, tree.states[i_near].copy()
        cost = tree.costs[i_near] + space.distance(near, x_new)
        if before is None:
            self.frame(2, f"The step is free. The new vertex would cost {cost:.2f}.", [("x", self.x_rand), ("l", near, x_new), ("v", x_new)])
        self.inside = "extend"
        i = self.real["extend"](space, tree, i_near, x_new, rng, opts)
        self.inside = before
        self.count[self.side(tree)] = len(tree)
        if before is None:
            parent, new = tree.states[tree.parent[i]], tree.costs[i]
            if tree.parent[i] != i_near:
                self.frame(3, f"A cheaper parent is found: the cost drops from {cost:.2f} to {new:.2f}.", [("d", near, x_new), ("l", parent, x_new), ("v", x_new)])
            elif opts.resample:
                self.frame(3, f"No cheaper parent is found. The cost stays {new:.2f}.", [("l", parent, x_new), ("v", x_new)])
        else:
            self.frame(4, f"The {('start', 'goal')[self.side(tree)]} tree walks towards the new vertex.", [("v", self.target), ("l", tree.states[tree.parent[i]], x_new)])
            self.blocked, self.refused = None, False  # forget the tests made while looking for a cheaper parent
        return i

    def connect(self, space, tree, x, c_left, rng, budget, opts):
        self.inside, self.target, self.blocked, self.refused = "connect", x, None, False
        i = self.real["connect"](space, tree, x, c_left, rng, budget, opts)
        self.inside = None
        if i is None:
            marks = [("v", x)]
            if self.refused:
                text = f"The {('start', 'goal')[self.side(tree)]} tree cannot reach it with the {c_left:.2f} that is left"
            elif self.blocked:
                text, marks = "The other tree is stopped by an obstacle", [*marks, ("b", *self.blocked)]
            else:
                text = "The other tree stops"
            self.frame(4, text + ". Swap the trees.", marks)
        return i


def record(task, seed, max_work, opts, make_simplify, make_budget):
    """
    Runs `aorrtc` once and records every step.

    Args:
        task (Task): The `discs` problem.
        seed (int): Seed of the run.
        max_work (int): Work budget.
        opts (Options): Options of the planner.
        make_simplify (callable): `helpers.make_simplify`.
        make_budget (callable): `helpers.Budget`.

    Returns:
        tuple: (data, solutions)
            data (dict): Searches, frames and improvements, ready for the player.
            solutions (list): What `aorrtc` returned.
    """
    rng, budget = np.random.default_rng(seed), make_budget(max_work=max_work)
    with _Recorder(task, budget) as rec:
        rec.real_simplify = make_simplify(task, rng)
        solutions = A.aorrtc(_SpaceSpy(task.space, rec), task.start, task.goal, rng, budget, opts, rec.simplify)
        best = f"The best path costs {solutions[-1].cost:.3f}." if solutions else "No path was found."
        rec.frame(-1, f"The budget of {max_work} is used up. {best}", path=solutions[-1].path if solutions else None)
    ends = [i for i, f in enumerate(rec.frames) if f["k"] == 5 and (i + 1 == len(rec.frames) or rec.frames[i + 1]["k"] != 5)]
    data = {"frames": rec.frames, "searches": rec.searches, "steps": STEPS, "work": max_work,
            "best": [[i, s.work, round(float(s.cost), 4)] for i, s in zip(ends, solutions)]}
    return data, solutions


PAGE = """
<div id="ID" style="background:#fff;color:#222;width:960px;font-family:sans-serif;border-radius:4px;padding-bottom:8px">
  <canvas width="1920" height="1060" style="width:960px;height:530px;display:block"></canvas>
  <div style="display:flex;gap:6px;align-items:center;padding:4px 14px;font-size:13px">
    <button data-b="play" style="width:64px">Play</button>
    <button data-b="back" title="one step back">&#9664;</button><button data-b="next" title="one step forward">&#9654;</button>
    <button data-b="prevs">previous search</button><button data-b="nexts">next search</button>
    <input type="range" min="0" value="0" style="flex:1">
    <label>speed <select><option value="1">1 step/s</option><option value="3" selected>3 steps/s</option><option value="10">10 steps/s</option>
      <option value="40">40 steps/s</option><option value="150">150 steps/s</option></select></label>
  </div>
</div>
<script>
(() => {
  const D = DATA, root = document.getElementById("ID"), cv = root.querySelector("canvas"), g = cv.getContext("2d");
  const slider = root.querySelector("input"), speed = root.querySelector("select"), B = n => root.querySelector(`[data-b=${n}]`);
  const F = D.frames, U = 75, X = x => 14 + (x - D.lo[0]) * U, Y = y => 40 + (D.hi[1] - y) * U, MW = (D.hi[0] - D.lo[0]) * U, MH = (D.hi[1] - D.lo[1]) * U;
  const C = {start: "#2ca02c", goal: "#d62728", path: "#1f77b4", cand: "#ff7f0e", ink: "#222", soft: "#777"};
  let i = 0, timer = null, carry = 0, last = 0;
  for (const b of root.querySelectorAll("button,select")) b.style.cssText += ";background:#f3f4f6;color:#222;border:1px solid #bbb;border-radius:4px;padding:3px 7px;font-size:13px";
  slider.max = F.length - 1;
  const line = (p, q, color, width, dash = []) => { g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.beginPath(); g.moveTo(X(p[0]), Y(p[1])); g.lineTo(X(q[0]), Y(q[1])); g.stroke(); g.setLineDash([]); };
  const dot = (p, r, color, ring) => { g.beginPath(); g.arc(X(p[0]), Y(p[1]), r, 0, 7); g.fillStyle = color; g.fill(); if (ring) { g.strokeStyle = ring; g.lineWidth = 2; g.stroke(); } };
  const cross = (p, r, color) => { const x = X(p[0]), y = Y(p[1]); g.strokeStyle = color; g.lineWidth = 3; g.beginPath(); g.moveTo(x - r, y - r); g.lineTo(x + r, y + r); g.moveTo(x - r, y + r); g.lineTo(x + r, y - r); g.stroke(); };
  const poly = (P, color, width) => { g.strokeStyle = color; g.lineWidth = width; g.lineJoin = "round"; g.beginPath(); P.forEach((p, k) => k ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))); g.stroke(); };
  const text = (s, x, y, font, color, align = "left") => { g.font = font + " sans-serif"; g.fillStyle = color; g.textAlign = align; g.fillText(s, x, y); };
  function tree(t, n, color) {
    g.strokeStyle = color; g.lineWidth = 1.3; g.beginPath();
    for (let k = 1; k < n; k++) { const p = t.x[t.p[k]], q = t.x[k]; g.moveTo(X(p[0]), Y(p[1])); g.lineTo(X(q[0]), Y(q[1])); }
    g.stroke();
    for (let k = 1; k < n; k++) dot(t.x[k], 2.2, color);
  }
  function draw() {
    const f = F[i], S = D.searches[f.s], growing = f.g ? C.goal : C.start;
    g.setTransform(2, 0, 0, 2, 0, 0); g.fillStyle = "#fff"; g.fillRect(0, 0, 960, 530);
    text(`Search ${f.s + 1}`, 14, 26, "bold 16px", C.ink);
    text(S.c === null ? "no bound yet (c_max = \\u221e)" : `c_max = ${S.c.toFixed(3)}`, 110, 26, "14px", C.ink);
    // the map
    g.save(); g.beginPath(); g.rect(X(D.lo[0]), Y(D.hi[1]), MW, MH); g.clip();
    g.fillStyle = S.c === null ? "#efefef" : "#dcdcdc"; g.fillRect(X(D.lo[0]), Y(D.hi[1]), MW, MH);
    if (S.c !== null) {  // the informed set is lighter than the rest of the map
      const [a, b] = [D.start, D.goal], d = Math.hypot(b[0] - a[0], b[1] - a[1]);
      g.beginPath(); g.ellipse(X((a[0] + b[0]) / 2), Y((a[1] + b[1]) / 2), S.c / 2 * U, Math.sqrt(Math.max(0, S.c * S.c - d * d)) / 2 * U, -Math.atan2(b[1] - a[1], b[0] - a[0]), 0, 7);
      g.fillStyle = "#fafafa"; g.fill(); g.strokeStyle = "#333"; g.lineWidth = 1.2; g.setLineDash([6, 4]); g.stroke(); g.setLineDash([]);
    }
    for (const [x, y, r] of D.discs) { g.beginPath(); g.arc(X(x), Y(y), r * U, 0, 7); g.fillStyle = "#555"; g.fill(); }
    g.globalAlpha = f.p ? 0.35 : 1; tree(S.a, f.n[0], C.start); tree(S.b, f.n[1], C.goal); g.globalAlpha = 1;
    if (f.o) poly(f.o, "#999", 2);
    if (f.p) { poly(f.p, C.path, 4); f.p.forEach(p => dot(p, 4, C.path)); }
    for (const [m, ...v] of f.m) {
      const p = v.slice(0, 2), q = v.slice(2);
      if (m === "r") cross(p, 2.5, "#b9a27f");
      if (m === "x") { dot(p, 6, C.cand, "#fff"); text("x", X(p[0]) + 10, Y(p[1]) - 8, "bold 14px", "#b35400"); }
      if (m === "v") dot(p, 6, growing, "#111");
      if (m === "d") line(p, q, C.cand, 2, [6, 4]);
      if (m === "l") line(p, q, "#111", 3.5);
      if (m === "b") { line(p, q, "#111", 2, [4, 3]); cross(q, 6, "#111"); }
    }
    dot(D.start, 9, C.start, "#fff"); dot(D.goal, 9, C.goal, "#fff");
    g.restore();
    // caption
    text(f.t, 14, 516, "15px", C.ink);
    // the steps of one round
    const L = 632;
    text("One round", L, 54, "bold 14px", C.ink);
    D.steps.forEach((s, k) => {
      const y = 78 + 24 * k;
      if (k === f.k) { g.fillStyle = "#ffe8cc"; g.fillRect(L - 6, y - 16, 322, 22); }
      text(`${k + 1}. ${s}`, L, y, (k === f.k ? "bold " : "") + "12.5px", k === f.k ? C.ink : C.soft);
    });
    [["start tree", C.start], ["goal tree", C.goal], ["state x", C.cand], ["path", C.path]].forEach(([n, c], k) => {
      g.fillStyle = c; g.fillRect(L + 80 * k, 231, 12, 9); text(n, L + 17 + 80 * k, 240, "12px", "#333");
    });
    text("growing now: " + (f.g ? "goal tree" : "start tree"), 14 + MW, 26, "13px", growing, "right");
    // best cost against work
    const x0 = L + 40, y0 = 455, w = 262, h = 150, best = D.best, first_cost = best.length ? best[0][2] : D.low + 1, lo = D.low;
    const gap = [0.05, 0.1, 0.2, 0.5, 1, 2, 5].find(v => (first_cost - lo) / v <= 5) ?? 10, top = lo + gap * Math.ceil((first_cost - lo) / gap + 0.05);
    const px = v => x0 + w * v / D.work, py = c => y0 - h * (c - lo) / (top - lo);
    text("Best cost so far", L, 285, "bold 14px", C.ink);
    g.strokeStyle = "#999"; g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y0 - h); g.lineTo(x0, y0); g.lineTo(x0 + w, y0); g.stroke();
    for (let c = lo; c < top + gap / 2; c += gap) {  // round values, so that no axis label looks like the cost of a path
      text(c.toFixed(gap < 0.1 ? 2 : 1), x0 - 6, py(c) + 4, "11px", "#555", "right");
      if (c > lo) { g.strokeStyle = "#ececec"; g.beginPath(); g.moveTo(x0 + 1, py(c)); g.lineTo(x0 + w, py(c)); g.stroke(); }
    }
    text("straight line", x0 + w, y0 - 5, "11px", C.soft, "right");
    text("0", x0, y0 + 15, "11px", "#555", "center"); text(D.work, x0 + w, y0 + 15, "11px", "#555", "center"); text("work", x0 + w / 2, y0 + 15, "12px", "#555", "center");
    const seen = best.filter(b => b[0] <= i);
    g.strokeStyle = "#bbb"; g.setLineDash([3, 3]); g.beginPath(); g.moveTo(px(f.w), y0 - h); g.lineTo(px(f.w), y0); g.stroke(); g.setLineDash([]);
    if (seen.length) {
      g.strokeStyle = C.path; g.lineWidth = 2; g.beginPath(); g.moveTo(px(seen[0][1]), py(seen[0][2]));
      seen.forEach((b, k) => { if (k) g.lineTo(px(b[1]), py(seen[k - 1][2])); g.lineTo(px(b[1]), py(b[2])); });
      const e = seen[seen.length - 1]; g.lineTo(px(Math.max(f.w, e[1])), py(e[2])); g.stroke();
      for (const b of seen) { g.beginPath(); g.arc(px(b[1]), py(b[2]), 3.5, 0, 7); g.fillStyle = C.path; g.fill(); }
      text(e[2].toFixed(3), Math.min(px(e[1]) + 6, x0 + w - 30), py(e[2]) - 8, "bold 12px", C.path);
    } else text("no path yet", x0 + w / 2, y0 - h / 2, "12px", C.soft, "center");
    text(`work ${f.w} of ${D.work}     step ${i + 1} of ${F.length}`, L, 494, "12px", C.soft);
    slider.value = i;
  }
  const go = k => { i = Math.max(0, Math.min(F.length - 1, k)); draw(); };
  const stop = () => { clearInterval(timer); timer = null; B("play").textContent = "Play"; };
  B("play").onclick = () => {
    if (timer) return stop();
    if (i === F.length - 1) go(0);
    B("play").textContent = "Pause"; last = performance.now(); carry = 0;
    timer = setInterval(() => {
      const now = performance.now(); carry += (now - last) / 1000 * speed.value; last = now;
      const k = Math.floor(carry); if (!k) return;
      carry -= k; go(i + k); if (i === F.length - 1) stop();
    }, 30);
  };
  B("back").onclick = () => { stop(); go(i - 1); };
  B("next").onclick = () => { stop(); go(i + 1); };
  const first = s => F.findIndex(f => f.s === s);
  B("nexts").onclick = () => { const k = first(F[i].s + 1); go(k < 0 ? F.length - 1 : k); };
  B("prevs").onclick = () => { const k = first(F[i].s); go(i > k ? k : Math.max(0, first(F[i].s - 1))); };
  slider.oninput = () => { stop(); go(+slider.value); };
  draw();
})();
</script>
"""


def player(task, data, discs):
    """
    Builds the player.

    Args:
        task (Task): The `discs` problem.
        data (dict): Recording from `record`.
        discs (list): Obstacles as (x, y, radius).

    Returns:
        IPython.display.HTML: The player.
    """
    space = task.space
    data = {**data, "lo": space.low.tolist(), "hi": space.high.tolist(), "start": task.start.tolist(), "goal": task.goal.tolist(),
            "discs": [list(map(float, d)) for d in discs], "low": float(space.distance(task.start, task.goal))}
    return HTML(PAGE.replace("DATA", json.dumps(data, separators=(",", ":"))).replace("ID", "s" + uuid.uuid4().hex))
