"""Videos of paths found by `aorrtc`, for the Panda scenes and the maze (rendered with MuJoCo).

MuJoCo only draws. The pose of every Panda link comes from the kinematics the planner uses, so the video shows
exactly the configurations on the path. No physics is simulated.
The stand under the Panda and the floor are decoration: the planner does not know them.
The meshes in panda_meshes/ come from franka_description (Franka Emika, Apache 2.0).

Run `python path_video.py box`, `maze` or `table_pick`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # render without a window

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # aorrtc.py and helpers.py

MESHES = Path(__file__).parent / "panda_meshes"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GREEN, ORANGE, PURPLE, BLUE = (0.17, 0.63, 0.17), (1.0, 0.5, 0.05), (0.58, 0.4, 0.74), (0.12, 0.47, 0.71)
GREY = (0.62, 0.66, 0.72)
PANEL = 400  # width of the text panel in a video
LINKS = {f"link{i}": f"panda_link{i}" for i in range(8)} | {"hand": "panda_hand"}


def _quat(matrix):
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return np.array([w, x, y, z])


class Scene:
    """Common part of both scenes: light, floor and drawing. Use `PandaScene` or `MazeScene`.

    Args:
        task (Task): The planning task.
        width, height (int): Size of one picture in pixels.
    """

    def __init__(self, task, width=880, height=720):
        self.task = task
        spec = mujoco.MjSpec()
        spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
        spec.visual.quality.shadowsize = 8192
        spec.visual.quality.offsamples = 8
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse, spec.visual.headlight.specular = [0.45] * 3, [0.3] * 3, [0.05] * 3
        spec.visual.map.znear = 0.01
        spec.worldbody.add_light(pos=[0.5, -2, 4], dir=[0, 0.45, -1], diffuse=[0.45] * 3, specular=[0.1] * 3, castshadow=True,
                                 type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                         rgb1=[0.97, 0.97, 0.98], rgb2=[0.97, 0.97, 0.98], width=64, height=384)
        self.build(spec, spec.worldbody)
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[30, 30, 0.1], pos=[0, 0, self.floor], rgba=[*self.ground, 1])
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.options = mujoco.MjvOption()
        self.place("robot", task.start)
        self.place("ghost", task.goal)

    def move(self, body, position, quat=(1, 0, 0, 0)):
        i = self.model.body_mocapid[self.model.body(body).id]
        self.data.mocap_pos[i], self.data.mocap_quat[i] = position, quat

    def draw(self, q, camera, ghost=True, trails=()):
        """Picture of configuration q.

        Args:
            q (np.ndarray): Joint angles, shape (7,).
            camera (tuple): (azimuth, elevation, distance).
            ghost (bool): Show the goal configuration in see-through green.
            trails (list): (points, colour) pairs, drawn as tubes.

        Returns:
            PIL.Image: The picture.
        """
        self.place("robot", q)
        mujoco.mj_forward(self.model, self.data)
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = camera
        cam.lookat[:] = self.lookat
        self.options.geomgroup[4] = ghost
        self.renderer.update_scene(self.data, cam, self.options)
        scene = self.renderer.scene
        for points, colour in trails:
            for a, b in zip(points[:-1], points[1:]):
                if scene.ngeom >= scene.maxgeom or np.allclose(a, b):
                    continue
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), np.array([*colour, 1], np.float32))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, self.tube, a, b)
                scene.ngeom += 1
        return Image.fromarray(self.renderer.render())

class PandaScene(Scene):
    """A MotionBenchMaker task with the Panda arm, e.g. `helpers.problem("box/1")`."""

    views = ((35, -24, 2.3), (75, -24, 2.3), (125, -20, 2.1))  # (azimuth, elevation, distance): intro, paths, last view
    lookat = (0.35, 0.1, 0.1)
    tube = 0.006
    ground = (0.9, 0.91, 0.92)

    def build(self, spec, world):
        task, self.robot = self.task, self.task.space.model
        low = min((p.translation - np.abs(p.rotation) @ self._half(p))[2] for p in task.space.primitives)
        self.floor = min(low - 0.002, -0.02)
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.07, -self.floor / 2, 0], pos=[-0.04, 0, self.floor / 2],
                       rgba=[0.45, 0.47, 0.5, 1])

        # The target is the cylinder between the fingers at the goal; other cylinders are obstacles like the boxes.
        cylinders, hand = [p for p in task.space.primitives if p.kind == "cylinder"], self.marker(task.goal)
        target = min(cylinders, key=lambda p: np.linalg.norm(p.translation - hand), default=None)
        for p in task.space.primitives:
            kind = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE}[p.kind]
            size = self._half(p) if p.kind == "box" else [p.dimensions[-1], p.dimensions[0] / 2, 0]
            colour = [0.84, 0.15, 0.16, 1] if p is target else [*GREY, 0.28 if p.kind == "box" else 0.6]
            world.add_geom(type=kind, size=size, pos=p.translation, quat=_quat(p.rotation), rgba=colour)

        parts = json.loads((MESHES / "meshes.json").read_text())
        for part in parts:
            name = part["file"][:-4]
            spec.add_mesh(name=name, file=str(MESHES / part["file"]), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        for copy, tint in (("robot", None), ("ghost", [*GREEN, 0.3])):  # the ghost shows the goal
            for link in (*LINKS, "left", "right"):
                body = world.add_body(name=f"{copy}_{link}", mocap=True)
                for part in parts:
                    if part["link"] == ("finger" if link in ("left", "right") else link):
                        rgba = tint or [*np.clip(part["rgb"], 0.12, 0.93), 1]
                        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=part["file"][:-4], rgba=rgba, group=0 if copy == "robot" else 4)

    @staticmethod
    def _half(p):
        if p.kind == "box":
            return np.array(p.dimensions) / 2
        return np.array([p.dimensions[-1], p.dimensions[-1], p.dimensions[0] / 2])

    def place(self, copy, q):
        """Put the robot (or the ghost) in configuration q."""
        poses = self.robot.forward_kinematics(q)
        frames = {k: poses[v] for k, v in LINKS.items()}
        turn = np.diag([-1.0, -1.0, 1.0, 1.0])  # the right finger is the left one turned around
        frames |= {"left": poses["panda_leftfinger"], "right": poses["panda_rightfinger"] @ turn}
        for link, pose in frames.items():
            self.move(f"{copy}_{link}", pose[:3, 3], _quat(pose[:3, :3]))

    def marker(self, q):
        """Point between the fingertips, shape (3,)."""
        return self.robot.forward_kinematics(q)["panda_grasptarget"][:3, 3]


class MazeScene(Scene):
    """The PointMaze task: a ball between walls, e.g. `helpers.problem("maze")`."""

    views = ((50, -42, 6.6), (90, -60, 5.8), (130, -46, 6.4))
    lookat = (0.0, 0.0, 0.0)
    tube = 0.018
    ground = (0.7, 0.71, 0.72)

    def build(self, spec, world):
        space, self.floor = self.task.space, 0.0
        for x0, y0, x1, y1 in space.walls:
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[(x1 - x0) / 2, (y1 - y0) / 2, 0.15], pos=[(x0 + x1) / 2, (y0 + y1) / 2, 0.15],
                           rgba=[0.5, 0.56, 0.64, 1])
        for copy, colour in (("robot", [0.1, 0.1, 0.12, 1]), ("ghost", [*GREEN, 0.45])):
            world.add_body(name=copy, mocap=True).add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[space.radius, 0, 0], rgba=colour,
                                                           group=0 if copy == "robot" else 4)

    def place(self, copy, q):
        """Put the ball (or the goal mark) at position q."""
        self.move(copy, [*q, self.task.space.radius])

    def marker(self, q):
        """Centre of the ball, shape (3,)."""
        return np.array([*q, self.task.space.radius])


def motion(space, path, step):
    """States along the path, `step` apart in joint space; both ends and every waypoint are included."""
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(space.distance(a, b) / step)))
        out += [space.interpolate(a, b, i / n) for i in range(1, n + 1)]
    return np.array(out)


def text(image, lines):
    """Write (x, y, size, colour, string) lines on a picture."""
    d = ImageDraw.Draw(image)
    for x, y, size, colour, s in lines:
        d.text((x, y), s, font=ImageFont.truetype(FONT, size), fill=colour)
    return image


def ffmpeg():
    """Path of an ffmpeg program."""
    found = shutil.which("ffmpeg") or next(iter(Path.home().glob("*/lib/python3*/site-packages/imageio_ffmpeg/binaries/ffmpeg-*")), None)
    if found is None:
        raise RuntimeError("ffmpeg not found: sudo apt install ffmpeg")
    return str(found)


def write_video(frames, path, fps=30):
    """Save pictures as an H.264 video that browsers, VS Code and PowerPoint can play."""
    process = None
    for im in frames:
        if process is None:
            process = subprocess.Popen([ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{im.width}x{im.height}",
                                        "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                                        str(path)], stdin=subprocess.PIPE)
        process.stdin.write(im.convert("RGB").tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError("ffmpeg failed")


def path_video(scene, history, show, output, title, unit, speed, fps=30, cost=None, planner="AORRTC"):
    """Video of one planner run: first the task, then one drive along each path, then the last path from another side.

    Args:
        scene (Scene): `PandaScene(task)` or `MazeScene(task)`.
        history (list): What `aorrtc` returned, or any list of objects with `path`, `cost` and `time`.
        show (list): Which solutions to drive, at most three, e.g. [0, 1, -1] for the first two and the last.
        output (str | Path): Name of the .mp4 file.
        title (str): Text at the top left; the first line is larger.
        unit (str): Unit of the path length, e.g. "rad".
        speed (float): Path length per second of video. Every path is driven at the same speed.
        fps (int): Pictures per second.
        cost (callable): Cost of a straight motion, as cost(a, b). None: the distance of the space.
        planner (str): Name of the planner in the text panel.
    """
    numbers = [range(len(history))[i] for i in show]
    solutions = [history[i] for i in numbers]
    cost = cost or scene.task.space.distance
    space, colours = scene.task.space, (ORANGE, PURPLE, BLUE)[-len(solutions):]
    intro, main, last = (np.array(v, float) for v in scene.views)
    dark, soft = (30, 33, 40), (95, 100, 110)

    def label(image, head, now=None, done=0.0):
        """The picture with a text panel on its left."""
        panel = Image.new("RGB", (image.width + PANEL, image.height), (255, 255, 255))
        panel.paste(image, (PANEL, 0))
        lines = [(30, 36 + 40 * i, 30 if i == 0 else 22, dark, part) for i, part in enumerate(title.split("\n"))]
        lines.append((30, 210, 20, soft, head))
        for i, (s, c) in enumerate(zip(solutions, colours)):
            if now is None or i > now:
                continue
            y, ink = 300 + 110 * i, dark if i == now else soft
            length = f"{done:.2f} of {s.cost:.2f} {unit}" if i == now and done < s.cost - 1e-6 else f"{s.cost:.2f} {unit}"
            ImageDraw.Draw(panel).rectangle([30, y + 2, 38, y + 76], tuple(int(255 * v) for v in c))
            lines += [(54, y, 24, ink, f"path {numbers[i] + 1}: {length}"), (54, y + 42, 18, soft, f"found after {s.time:.2f} s")]
        return text(panel, lines)

    def frames():
        for t in np.linspace(0, 1, 4 * fps):  # the task, with a moving camera
            t = t * t * (3 - 2 * t)
            yield label(scene.draw(scene.task.start, intro + t * (main - intro)), "start pose; green: the goal")
        old = []
        views = [(i, main) for i in range(len(solutions))] + [(len(solutions) - 1, last)]
        for k, (i, camera) in enumerate(views):
            final = k == len(solutions)
            states = motion(space, solutions[i].path, speed / fps)
            points = np.array([scene.marker(q) for q in states])
            done = np.r_[0, np.cumsum([cost(a, b) for a, b in zip(states[:-1], states[1:])])]
            head = "last path, from another side" if final else f"path {numbers[i] + 1} of {len(history)} found by {planner}"
            show = [] if final else old
            for j in [*range(len(states)), *[len(states) - 1] * int((2 if final else 0.8) * fps)]:
                trails = [*show, (points[: j + 1], colours[i])]
                yield label(scene.draw(states[j], camera, ghost=False, trails=trails), head, i, done[j])
            if not final:
                old.append((points, colours[i]))

    write_video(frames(), output, fps)


def demo(name):
    """Run `aorrtc` on "box/1" or "maze" and save the video. The budget is work, so the paths are always the same."""
    import aorrtc as A
    import helpers as H

    scene, seed, work, show, output, title, unit = {
        "box/1": (PandaScene, 8, 250_000, [0, 1, 2], "panda_box.mp4", "Panda, box/1\nMove the hand to the\nred can inside the box", "rad"),
        "maze": (MazeScene, 2, 45_000, [0, 1, -1], "maze.mp4", "Maze\nMove the ball around\nthe wall to the goal", "m"),
    }[name]
    task, rng = H.problem(name), np.random.default_rng(seed)
    history = A.aorrtc(task.space, task.start, task.goal, rng, H.Budget(max_work=work), A.Options(), H.make_simplify(task, rng))
    path_video(scene(task), history, show, Path(__file__).parent / output, title, unit, speed=1.2)
    return output


class TablePickScene(PandaScene):
    """The same robot with a camera that shows the table, which stands beside the arm."""

    views = ((250, -28, 2.5), (196, -32, 2.0), (150, -34, 2.1))
    lookat = (0.25, -0.5, 0.38)


def table_pick(output="panda_table_pick.mp4"):
    """Video for `notebooks/03_panda_cost.ipynb`: AORRTC* on request 2 of `table_pick` with the end-effector cost.

    Task, planner settings and seed 0 are those of the notebook. The budget is work instead of time, so the paths are
    always the same; only the times in the text panel change.
    """
    from planbench.core.planner import Budget
    from planbench.envs.mbm import make_mbm_task
    from planbench.planners import AORRTCParams, AORRTCStar

    task = make_mbm_task("table_pick", 2, true_cost="end_effector", estimator="end_effector_endpoint", rotation_weight=2.0,
                         quadrature_nodes=16)
    result = AORRTCStar(task, seed=0, params=AORRTCParams(range=0.5)).solve(Budget(max_work=330))
    # Every search reports its path twice, before and after shortcutting. Show the shortened one.
    last_of_search = {event.work: event for event in result.events}
    path_video(TablePickScene(task), list(last_of_search.values()), [0, 1, 2], Path(__file__).parent / output,
               "Panda, table_pick/2\nMove the hand to the\nred can on the table\nCost: hand travel and turn", "m", speed=1.2, cost=task.objective.edge_cost,
               planner="AORRTC*")
    return output


if __name__ == "__main__":
    print({"box": lambda: demo("box/1"), "maze": lambda: demo("maze"), "table_pick": table_pick}[sys.argv[1]]())
