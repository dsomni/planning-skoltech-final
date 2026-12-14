"""Videos of the moonwalker and the piano task: `moonwalker.mp4` and `piano.mp4`.

- Moonwalker: two walkers on the 3-D hill. Both paths come from the team's planner, because `aorrtc` only knows path
  length: one run uses the terrain cost (length on the surface), the other the flat distance seen from above.
- Piano: one run of `aorrtc`. The two trees grow in (x, y, theta) while the rectangle moves in the corridor. The corridor
  is narrower than in the team's task, where the rectangle hardly has to turn.

Run `python task_videos.py moonwalker` or `python task_videos.py piano`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.colors

if __name__ == "__main__":
    matplotlib.use("Agg")  # draw without a window

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageDraw

import path_video as V  # first: it adds the folder of aorrtc.py and helpers.py to the search path

import aorrtc as A
import helpers as H
from planbench.core.planner import Budget
from planbench.envs import make_moonwalker_task, make_se2_task
from planbench.planners import AORRTC

mujoco = V.mujoco
HERE = Path(__file__).parent
DARK, SOFT = (30, 33, 40), (95, 100, 110)


def rgb(colour):
    """A colour in 0..1 as a tuple in 0..255."""
    return tuple(int(255 * v) for v in colour)


# ------------------------------------------------------------------ moonwalker
class HillScene(V.Scene):
    """The Gaussian hill of the moonwalker task, in its true proportions."""

    lookat = (0.0, 0.0, 0.7)
    tube = 0.035
    ground = (0.9, 0.91, 0.92)
    ball = 0.13

    def build(self, spec, world):
        space, self.floor = self.task.space, -0.1
        (x0, y0), (x1, y1) = space.low, space.high
        xx, yy = np.meshgrid(np.linspace(x0, x1, 801), np.linspace(y0, y1, 601))
        z = space.height(xx, yy)
        spec.add_hfield(name="hill", nrow=601, ncol=801, size=[(x1 - x0) / 2, (y1 - y0) / 2, z.max(), 0.1], userdata=(z / z.max()).ravel())

        # Contour lines every 0.25 m, painted on the surface. The map is symmetric, so its orientation does not matter.
        xx, yy = np.meshgrid(np.linspace(x0, x1, 2400), np.linspace(y0, y1, 1800))
        z, (gx, gy) = space.height(xx, yy), space.gradient(xx, yy)
        off = np.abs((z / 0.25 + 0.5) % 1 - 0.5) * 0.25 / np.maximum(np.hypot(gx, gy), 1e-9)  # distance on the map to the next line
        line = np.clip(1.6 - off / 0.006, 0, 1) * (z > 0.1)
        low, high = np.array([186, 190, 197.0]), np.array([232, 226, 214.0])
        colour = low + (z / z.max())[..., None] * (high - low)
        colour = colour * (1 - 0.35 * line[..., None])
        texture = spec.add_texture(name="map", type=mujoco.mjtTexture.mjTEXTURE_2D, width=2400, height=1800, nchannel=3)
        texture.data = colour.astype(np.uint8).tobytes()
        material = spec.add_material(name="map", specular=0.05)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "map"
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname="hill", material="map")

        for name, colour in (("robot", V.BLUE), ("flat", V.ORANGE)):
            world.add_body(name=name, mocap=True).add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[self.ball, 0, 0], rgba=[*colour, 1])
        for q, colour in ((self.task.start, (0.1, 0.1, 0.12)), (self.task.goal, V.GREEN)):
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.2, 0.012, 0], pos=[*q, 0.012], rgba=[*colour, 1])

    def above(self, q, gap):
        """Point at distance `gap` from the surface above the map position q, shape (3,)."""
        x, y = np.asarray(q, float)
        gx, gy = self.task.space.gradient(x, y)
        normal = np.array([-gx, -gy, 1.0]) / np.sqrt(1 + gx**2 + gy**2)
        return np.array([x, y, float(self.task.space.height(x, y))]) + gap * normal

    def place(self, copy, q):
        if copy != "ghost":
            self.move(copy, self.above(q, self.ball))


def walk(space, path, step):
    """States along a path, `step` apart on the surface, and the distance walked at each of them."""
    fine = V.motion(space, path, 0.002)
    z = space.height(fine[:, 0], fine[:, 1])
    done = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.column_stack([fine, z]), axis=0), axis=1))]
    at = np.r_[np.arange(0, done[-1], step), done[-1]]
    return np.column_stack([np.interp(at, done, fine[:, k]) for k in range(2)]), at


def moonwalker(output="moonwalker.mp4", seed=5, work=10000, speed=1.7, fps=30):
    """Video of the moonwalker task: how AORRTC moves the path off the hill, then a race against the flat path.

    Args:
        output (str): Name of the .mp4 file.
        seed (int): Seed of both planner runs. With seed 5 every path stays on the side that faces the camera.
        work (int): Budget of both runs. It is work and not time, so the paths are always the same.
        speed (float): Speed of both walkers on the surface, in metres per second.
        fps (int): Pictures per second.
    """
    terrain, flat = make_moonwalker_task(), make_moonwalker_task(objective="path_length")
    events = AORRTC(terrain, seed=seed, range=0.5, simplify=True).solve(Budget(max_work=work)).events
    # The flat run finds the straight line at once. No state can improve it, so its sampler stops using work: it needs a time limit.
    straight = AORRTC(flat, seed=seed, range=0.5, simplify=True).solve(Budget(max_work=work, max_time=1)).best_path
    space, scene = terrain.space, HillScene(terrain)
    paths = [np.asarray(e.path) for e in events]
    ours, theirs = walk(space, paths[-1], speed / fps), walk(space, straight, speed / fps)
    print(f"{len(events)} paths, first {events[0].cost:.2f}, last {events[-1].cost:.2f}; walked {ours[1][-1]:.2f} and {theirs[1][-1]:.2f}")

    def tube(states, gap=0.04):
        return np.array([scene.above(q, gap) for q in states])

    def picture(camera, trails, head, rows=(), blue=None, orange=None):
        """One frame. `camera` is (azimuth, elevation, width of the view in metres, opening angle in degrees)."""
        camera = np.array(camera)
        scene.model.vis.global_.fovy = camera[3]
        camera[2] /= 2 * np.tan(np.radians(camera[3] / 2))
        camera = camera[:3]
        scene.place("flat", terrain.start if orange is None else orange)
        image = scene.draw(terrain.start if blue is None else blue, camera, trails=trails)
        panel = Image.new("RGB", (image.width + V.PANEL, image.height), (255, 255, 255))
        panel.paste(image, (V.PANEL, 0))
        lines = [(30, 36, 30, DARK, "Moonwalker"), (30, 78, 22, DARK, "Walk to the other side"), (30, 108, 22, DARK, "of a 3 m high hill")]
        lines += [(30, 190 + 28 * i, 20, SOFT, part) for i, part in enumerate(head.split("\n"))]
        for i, (colour, name, value) in enumerate(rows):
            y = 320 + 130 * i
            ImageDraw.Draw(panel).rectangle([30, y + 2, 38, y + 84], rgb(colour))
            lines += [(54, y, 22, DARK, name), (54, y + 38, 30, DARK, value)]
        return V.text(panel, lines)

    front, side, top = np.array([64.0, -30, 8.4, 45]), np.array([112.0, -28, 8.2, 45]), np.array([90.0, -89.9, 7.4, 5])

    def blend(a, b, t):
        return a + t * t * (3 - 2 * t) * (b - a)

    def frames():
        for t in np.linspace(0, 1, 3 * fps):
            yield picture(blend(front + [-25, 8, 1, 0], front, t), (), "black: start, green: goal")

        # The improvements: the path slides from the top of the hill to its side.
        head = "AORRTC with the terrain cost:\nevery new path is shorter\non the surface"
        shown, old = [0, *range(1, len(paths))], []
        for n, i in enumerate(shown):
            trail = tube(walk(space, paths[i], 0.04)[0])
            row = [(V.BLUE, f"path {i + 1} of {len(paths)}", f"{events[i].cost:.2f} m")]
            hold = fps if n == 0 else 2 * fps if i == len(paths) - 1 else max(5, round(6 * fps / len(shown)))
            frame = picture(front, [*old, (trail, V.BLUE)], head, row)
            yield from [frame] * hold
            old = [*old, (tube(walk(space, paths[i], 0.04)[0], 0.0), (0.62, 0.72, 0.84))][-6:]

        # The race.
        head = "Two ways to measure a path,\nsame speed on the ground"
        n = max(len(ours[0]), len(theirs[0]))
        trails = [tube(ours[0]), tube(theirs[0])]
        for j in range(n + 3 * fps):
            a, b = min(j, len(ours[0]) - 1), min(j, len(theirs[0]) - 1)
            rows = [(V.BLUE, "cost: length on the surface", f"{ours[1][a]:.2f} m" + (" (arrived)" if a == len(ours[0]) - 1 else "")),
                    (V.ORANGE, "cost: length on a flat map", f"{theirs[1][b]:.2f} m" + (" (arrived)" if b == len(theirs[0]) - 1 else ""))]
            camera = blend(front, side, min(1, j / n))
            yield picture(camera, [(trails[0][: a + 1], V.BLUE), (trails[1][: b + 1], V.ORANGE)], head, rows, ours[0][a], theirs[0][b])

        # From above, the flat path looks shorter: this is what the planner with the flat distance sees.
        rows = [(c, name, f"{flat.objective.path_cost(p):.2f} m") for c, name, p in
                ((V.BLUE, "around the hill", paths[-1]), (V.ORANGE, "over the hill", straight))]
        for t in np.r_[np.linspace(0, 1, 2 * fps), np.ones(3 * fps)]:
            yield picture(blend(side, top, t), [(trails[0], V.BLUE), (trails[1], V.ORANGE)],
                          "On a flat map, the path over\nthe hill looks shorter", rows, ours[0][-1], theirs[0][-1])

    V.write_video(frames(), HERE / output, fps)
    return output


# ------------------------------------------------------------------ piano
class LoggedTree(A.Tree):
    """The tree of `aorrtc.py`, but every new vertex is also written to `log` as (tree, vertex)."""

    log: list = []

    def __init__(self, root):
        super().__init__(root)
        self.log.append((self, 0))

    def add(self, x, parent, cost):
        i = super().add(x, parent, cost)
        self.log.append((self, i))
        return i


def record(task, seed, work):
    """Run `aorrtc` and keep the order in which the vertices were added.

    Returns:
        tuple: (history, searches)
            history (list): What `aorrtc` returned.
            searches (list): One list per search with (is_start_tree, state, parent state) for every new vertex.
    """
    rng, tree = np.random.default_rng(seed), A.Tree
    LoggedTree.log = []
    try:
        A.Tree = LoggedTree
        history = A.aorrtc(task.space, task.start, task.goal, rng, H.Budget(max_work=work), A.Options(), H.make_simplify(task, rng))
    finally:
        A.Tree = tree
    searches, trees = [], []
    for t, i in LoggedTree.log:
        if i == 0:  # a new root: every search starts with the start tree and then the goal tree
            trees.append(t)
            if len(trees) % 2:
                searches.append([])
            continue
        searches[-1].append((t is trees[-2], t.states[i], t.states[t.parent[i]]))
    return history, searches


def obstacle_in_pose_space(space, rect, angles, directions):
    """Border of the block in (x, y, theta): the centre positions at which the moving rectangle just touches it.

    Args:
        space (SE2PianoSpace): Gives the shape of the moving rectangle.
        rect (Polygon): The block, at the lower right of the map.
        angles (np.ndarray): Angles of the moving rectangle.
        directions (np.ndarray): Directions in which to look for the border, seen from the lower right corner of the map.

    Returns:
        np.ndarray: Border points (x, y), shape (len(angles), len(directions), 2).
    """
    from shapely.geometry import LineString, MultiPoint

    corners, origin = np.asarray(rect.exterior.coords)[:-1], np.array([4.0, -4.0])
    out = np.zeros((len(angles), len(directions), 2))
    for i, angle in enumerate(angles):
        body = np.asarray(space.polygon(np.array([0.0, 0.0, angle])).exterior.coords)[:-1]
        blocked = MultiPoint((corners[:, None] - body[None]).reshape(-1, 2)).convex_hull
        for j, d in enumerate(directions):
            ray = LineString([origin, origin + 20 * np.array([np.cos(d), np.sin(d)])])
            out[i, j] = np.asarray(ray.intersection(blocked).coords)[-1]
    return np.clip(out, -4, 4)


def piano(output="piano.mp4", seed=0, work=20000, corridor=1.2, fps=30):
    """Video of the piano task: the trees in (x, y, theta) on the right, the rectangle in the corridor on the left.

    Args:
        output (str): Name of the .mp4 file.
        seed (int): Seed of the run.
        work (int): Budget of the run. It is work and not time, so the paths are always the same.
        corridor (float): Width of the corridor in metres. The rectangle is 1.2 m long.
        fps (int): Pictures per second.
    """
    task = make_se2_task(name="piano-narrow", obstacles=((-4 + corridor, -4, 4, 4 - corridor),),
                         start=(-4 + corridor / 2, -3, np.pi / 2), goal=(3, 4 - corridor / 2, 0))
    space = task.space
    history, searches = record(task, seed, work)
    print(f"searches {len(searches)}, vertices {[len(s) for s in searches]}, costs {[round(h.cost, 2) for h in history]}")

    # Part of the angle axis that the trees use; the rest of the circle stays empty.
    used = np.array([x[2] for events in searches for _, x, _ in events])
    low, high = np.radians(-60), np.radians(150)
    assert low < used.min() and used.max() < high, np.degrees([used.min(), used.max()])

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    left, right = fig.add_axes([0.055, 0.075, 0.42, 0.75]), fig.add_axes([0.47, -0.015, 0.53, 0.89], projection="3d", computed_zorder=False)
    right.patch.set_visible(False)  # it would cover the right edge of the other panel
    space.draw_background(left)
    left.set(xlabel="x [m]", ylabel="y [m]", xticks=range(-4, 5, 2), yticks=range(-4, 5, 2))
    right.set(xlim=(-4, 4), ylim=(-4, 4), zlim=(low, high), xlabel="x [m]", ylabel="y [m]", zlabel="angle θ")
    right.set_zticks(np.radians([-45, 0, 45, 90, 135]), ["−45°", "0°", "45°", "90°", "135°"])
    right.set(xticks=range(-4, 5, 2), yticks=range(-4, 5, 2))
    right.set_box_aspect((1, 1, 0.95), zoom=0.95)

    # The block as the planner sees it: larger than the real one, by an amount that depends on the angle.
    angles, directions = np.linspace(low, high, 85), np.radians(np.r_[np.linspace(90.01, 128, 30), np.linspace(128.2, 142, 80), np.linspace(143, 179.99, 30)])
    border = obstacle_in_pose_space(space, space.obstacles[0], angles, directions)
    light = matplotlib.colors.LightSource(azdeg=-72, altdeg=25)  # from the left of the camera, so that both sides get light
    right.plot_surface(border[..., 0], border[..., 1], np.repeat(angles[:, None], len(directions), 1), color="0.86", lightsource=light,
                       rstride=1, cstride=1, linewidth=0, antialiased=False, zorder=1)
    top = np.vstack([border[-1], [4, -4]])
    right.add_collection3d(Poly3DCollection([np.column_stack([top, np.full(len(top), high)])], facecolor="0.93", edgecolor="0.55", lw=0.6, zorder=2))

    for q, colour, name in ((task.start, H.START, "start"), (task.goal, H.GOAL, "goal")):
        space.draw_state(left, q, color=colour, alpha=0.35)
        right.plot(*[[v] for v in q], "o", color=colour, ms=8, zorder=8)
    fig.text(0.055, 0.945, "Piano", fontsize=21, color="#1e2128", va="center")
    head = fig.text(0.135, 0.945, "", fontsize=14, color="#5f646e", va="center")
    fig.text(0.055, 0.875, "What we see: the rectangle in the corridor", fontsize=12, color="#1e2128")
    fig.text(0.545, 0.875, "What the planner sees: one point per pose (x, y, θ)", fontsize=12, color="#1e2128")
    fig.text(0.545, 0.843, "grey: poses that would hit the dark block (outer walls not drawn)", fontsize=10, color="#5f646e")
    cost = fig.text(0.97, 0.945, "", fontsize=16, color="#1e2128", va="center", ha="right")

    artists = []  # everything that changes
    body = plt.Polygon(np.zeros((4, 2)), closed=True, facecolor=H.CAND, edgecolor="black", alpha=0.9, zorder=9)
    left.add_patch(body)
    dot, = right.plot([], [], [], "o", color=H.CAND, mec="black", ms=10, zorder=10)

    def lines(states, parents):
        """Edges as one line with gaps. An edge that passes 180 degrees is cut there and continues at -180 degrees."""
        out, gap = [], np.full(3, np.nan)
        for a, b in zip(parents, states):
            turn = (b[2] - a[2] + np.pi) % (2 * np.pi) - np.pi
            end = np.array([b[0], b[1], a[2] + turn])
            if abs(end[2]) <= np.pi + 1e-9:
                out += [a, end, gap]
                continue
            wall = np.sign(end[2]) * np.pi
            cut = a + (wall - a[2]) / turn * (end - a)
            out += [a, cut, gap, [cut[0], cut[1], -wall], b, gap]
        return np.array(out).reshape(-1, 3)

    def clear():
        for artist in artists:
            artist.remove()
        artists.clear()

    def show(q, azimuth, robot=True):
        body.set_visible(robot)
        dot.set_visible(robot)
        body.set_xy(np.asarray(space.polygon(q).exterior.coords)[:-1])
        dot.set_data_3d(*[[v] for v in q])
        right.view_init(28, azimuth)
        fig.canvas.draw()
        return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

    def draw_path(path, colour, width, zorder):
        p = V.motion(space, path, 0.03)
        artists.extend(left.plot(p[:, 0], p[:, 1], color=colour, lw=width, zorder=zorder))
        artists.extend(right.plot(*lines(p[1:], p[:-1]).T, color=colour, lw=width, zorder=zorder))
        return p

    def frames():
        count = [0]

        def turn():
            """The camera swings slowly from side to side, which makes the depth visible."""
            count[0] += 1
            return 132 + 16 * np.sin(2 * np.pi * count[0] / (14 * fps))

        head.set_text("Move the rectangle (1.2 m × 0.6 m) from green to red")
        for _ in range(3 * fps):
            yield show(task.start, turn())
        seconds = [7, 4] + [2.5] * len(history)
        for k, solution in enumerate(history):
            events = searches_of[k]
            head.set_text(f"Search {k + 1}: two trees, " + ("any path is fine" if k == 0 else f"only paths below {history[k - 1].cost:.2f}"))
            n = round(seconds[k] * fps)
            grow = np.unique((len(events) * np.linspace(0, 1, n + 1)[1:] ** 1.6).astype(int).clip(1))  # slow at first, then faster
            for m in grow:
                clear()
                if k:
                    draw_path(history[k - 1].path, "0.55", 1.5, 4)
                for is_start, colour in ((True, H.START), (False, H.GOAL)):
                    part = [(x, p) for s, x, p in events[:m] if s == is_start]
                    if part:
                        edges = lines(*map(np.array, zip(*part)))
                        artists.extend(right.plot(*edges.T, color=colour, lw=0.9, zorder=3))
                        artists.extend(left.plot(edges[:, 0], edges[:, 1], color=colour, lw=0.6, alpha=0.7, zorder=4))
                yield show(events[m - 1][1], turn(), robot=k == 0)  # later searches are too fast to follow single poses

            last = k == len(history) - 1
            if k and not last:  # a short stop on the new path
                draw_path(solution.path, H.PATH, 3, 7)
                cost.set_text(f"best cost: {solution.cost:.2f}")
                head.set_text(f"Path {k + 1}, after shortcutting")
                for _ in range(round(1.2 * fps)):
                    yield show(task.goal, turn(), robot=False)
                continue
            p = draw_path(solution.path, H.PATH, 3, 7)
            cost.set_text(f"best cost: {solution.cost:.2f}")
            head.set_text(f"Path {k + 1}, after shortcutting" + (": the last one" if last else ""))
            for q in [*p, *[p[-1]] * (2 * fps if last else fps // 2)]:
                yield show(q, turn())

    # Only the searches that led to a better path are shown; the last one ran out of budget.
    searches_of = searches[: len(history)]
    V.write_video(frames(), HERE / output, fps)
    plt.close(fig)
    return output


if __name__ == "__main__":
    print({"moonwalker": moonwalker, "piano": piano}[sys.argv[1]]())
