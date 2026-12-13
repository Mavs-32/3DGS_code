"""Browser-controlled FOCI route + MuJoCo Go2 interactive avoidance demo.

The scanned 3DGS supplies the static obstacle map and a point-center preview.
Editor-inserted obstacles are simulator truth; no camera detection is claimed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
import zipfile

import mujoco
import numpy as np

from dynamic_avoidance import Grid, lengths, load_points, wrap
from scene_import import convert, unpack_source

HERE = Path(__file__).resolve().parent
WEB = HERE / "interactive_web"
MAX_OBSTACLES = 12
DT = 0.05


def preview_cloud(path: Path, z_shift: float = 0.0) -> bytes:
    """Compact xyz/rgb float32 cloud; it is not a full Gaussian splat render."""
    with path.open("rb") as stream:
        count = 0
        names = []
        while True:
            line = stream.readline().decode("ascii").strip()
            if line.startswith("element vertex "):
                count = int(line.split()[-1])
            elif line.startswith("property float "):
                names.append(line.split()[-1])
            elif line == "end_header":
                break
        rows = np.fromfile(stream, dtype="<f4", count=count * len(names)).reshape(count, len(names))
    xyz = rows[:, [names.index(k) for k in ("x", "y", "z")]].copy()
    xyz[:, 2] += z_shift
    dc = rows[:, [names.index(k) for k in ("f_dc_0", "f_dc_1", "f_dc_2")]]
    rgb = np.clip(.5 + .2820947918 * dc, 0, 1)
    packed = np.concatenate((xyz, rgb), axis=1).astype("<f4")
    return packed.tobytes()


def route_is_clear(grid: Grid, path: np.ndarray, free: np.ndarray,
                   centers: list[np.ndarray], radius: float) -> bool:
    """Sample the full centerline against the inflated static and added obstacles."""
    for a, b in zip(path[:-1], path[1:]):
        count = max(2, int(np.linalg.norm(b - a) / .02) + 1)
        samples = np.linspace(a, b, count)
        cells = np.floor((samples - grid.origin) / grid.resolution).astype(int)
        if not ((cells >= 0) & (cells < grid.shape)).all():
            return False
        if not free[cells[:, 0], cells[:, 1]].all():
            return False
        if centers and any(np.linalg.norm(samples - c, axis=1).min() <= radius for c in centers):
            return False
    return True


def advance_route_progress(path: np.ndarray, xy: np.ndarray, previous: float,
                           forward_window: float = .35) -> float:
    """Project onto the nearby *ordered* route, never a remote crossing branch.

    A global nearest-segment search can jump from the first visit to a crossing
    to a much later visit at the same XY position. That made the controller
    alternate headings and also marked later waypoints as passed.
    """
    arc = lengths(path)
    lo = max(0.0, previous - .08)
    hi = min(float(arc[-1]), previous + forward_window)
    segment_length = np.maximum(np.diff(arc), 1e-9)
    a, delta = path[:-1], np.diff(path, axis=0)
    fraction = np.sum((xy - a) * delta, axis=1) / np.maximum(
        np.sum(delta * delta, axis=1), 1e-12)
    fraction = np.clip(fraction,
                       np.clip((lo - arc[:-1]) / segment_length, 0, 1),
                       np.clip((hi - arc[:-1]) / segment_length, 0, 1))
    projected = a + fraction[:, None] * delta
    distance = np.sum((projected - xy) ** 2, axis=1)
    distance[(arc[:-1] > hi) | (arc[1:] < lo)] = np.inf
    index = int(np.argmin(distance))
    if not np.isfinite(distance[index]):
        return previous
    return max(previous, float(arc[index] + fraction[index] * segment_length[index]))


class FociWorker:
    """Serialize FOCI requests while the HTTP and MuJoCo threads stay responsive."""
    def __init__(self, scene_dir: Path, foci_root: Path):
        self.lock = threading.Lock()
        executable = foci_root / ".venv/bin/python"
        if not executable.exists():
            raise FileNotFoundError(f"FOCI Python environment missing: {executable}")
        env = os.environ.copy()
        env["FOCI_SCENE_DIR"] = str(scene_dir)
        env["FOCI_ROOT"] = str(foci_root)
        self.log_path = Path(tempfile.gettempdir()) / "foci_interactive_worker.log"
        self.log = self.log_path.open("a", buffering=1)
        self.process = subprocess.Popen([str(executable), str(HERE / "foci_planner_worker.py")],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.log, text=True, bufsize=1, env=env)
        ready = self.process.stdout.readline()
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError(f"FOCI worker failed to start; inspect {self.log_path}")

    def solve(self, request: dict) -> dict:
        with self.lock:
            if self.process.poll() is not None:
                raise RuntimeError(f"FOCI worker exited; inspect {self.log_path}")
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            response = self.process.stdout.readline()
            if not response:
                raise RuntimeError("FOCI worker stopped during optimization")
            result = json.loads(response)
            if result.get("request_id") != request["request_id"]:
                raise RuntimeError("FOCI worker returned an unexpected request")
            return result

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()


class Plant:
    def __init__(self, grid: Grid, start: np.ndarray, image_nav_root: Path):
        sys.path.insert(0, str(image_nav_root.parent))
        from go2_gs_image_nav.navigation_map import merged_rectangles
        from go2_gs_image_nav.gsnav.locomotion import GO2_ASSETS, Go2VelocityController

        xml = ET.parse(GO2_ASSETS / "go2.xml").getroot()
        xml.find("compiler").set("meshdir", str(GO2_ASSETS / "assets"))
        xml.find("option").attrib.update(timestep=".005", integrator="implicitfast", iterations="60")
        world = xml.find("worldbody")
        world.find("body[@name='base_link']/freejoint").set("name", "root")
        ET.SubElement(world, "geom", name="ground", type="plane", size="35 35 .1",
                      friction=".8 .02 .01", condim="3")
        for i, (x0, x1, y0, y1) in enumerate(merged_rectangles(grid.static)):
            x, y = grid.origin + np.array([x0 + x1, y0 + y1]) * grid.resolution / 2
            ET.SubElement(world, "geom", name=f"map_obstacle_{i}", type="box",
                          pos=f"{x} {y} .4",
                          size=f"{max((x1-x0)*grid.resolution/2,.005)} {max((y1-y0)*grid.resolution/2,.005)} .4",
                          rgba=".5 .54 .59 .55")
        for i in range(MAX_OBSTACLES):
            body = ET.SubElement(world, "body", name=f"added_obstacle_{i}", mocap="true", pos="1000 1000 .42")
            ET.SubElement(body, "geom", name=f"added_geom_{i}", type="cylinder",
                          size=".25 .42", rgba=".9 .2 .15 1", friction=".8 .02 .01")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.controller = Go2VelocityController(self.model)
        self.base_id = self.model.body("base_link").id
        self.mocap_ids = [self.model.body(f"added_obstacle_{i}").mocapid[0] for i in range(MAX_OBSTACLES)]
        self.added_geom_ids = [self.model.geom(f"added_geom_{i}").id for i in range(MAX_OBSTACLES)]
        self.geom_ids = set(self.added_geom_ids)
        self.static_ids = {i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith("map_obstacle_")}
        self.start = start
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [*self.start[:2], .32]
        yaw = self.start[2]
        self.data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.data.qpos[self.controller.qpos_indices] = self.controller.default
        for mocap_id in self.mocap_ids:
            self.data.mocap_pos[mocap_id] = [1000, 1000, .42]
        self.controller.reset()
        self.contact_added = False
        self.contact_static = False
        self.fallen = False
        mujoco.mj_forward(self.model, self.data)
        self.step((0, 0), .6, [])

    @property
    def xyyaw(self) -> np.ndarray:
        rot = self.data.xmat[self.base_id].reshape(3, 3)
        return np.r_[self.data.xpos[self.base_id, :2], math.atan2(rot[1, 0], rot[0, 0])]

    def step(self, command: tuple[float, float], duration: float, obstacles: list[dict]):
        for i, mocap_id in enumerate(self.mocap_ids):
            if i < len(obstacles):
                p = obstacles[i]["position"]
                self.data.mocap_pos[mocap_id] = [p[0], p[1], .42]
                self.model.geom_size[self.added_geom_ids[i], 0] = obstacles[i]["radius"]
            else:
                self.data.mocap_pos[mocap_id] = [1000, 1000, .42]
        self.controller.set_command(*command)
        for _ in range(round(duration / self.model.opt.timestep)):
            self.controller.apply(self.data)
            mujoco.mj_step(self.model, self.data)
            for contact in self.data.contact[:self.data.ncon]:
                if contact.geom1 in self.geom_ids or contact.geom2 in self.geom_ids:
                    self.contact_added = True
                if contact.geom1 in self.static_ids or contact.geom2 in self.static_ids:
                    self.contact_static = True
            if self.data.xpos[self.base_id, 2] < .16 or self.data.xmat[self.base_id, 8] < .6:
                self.fallen = True


class Demo:
    def __init__(self, scene_dir: Path, image_nav_root: Path,
                 foci_root: Path, import_root: Path):
        self.default_scene_dir = scene_dir
        self.image_nav_root = image_nav_root
        self.foci_root = foci_root
        self.import_root = import_root
        self.lock = threading.RLock()
        self.plan_version = 0
        self.plan_pending = False
        self.plan_error = ""
        self.plan_meta = {}
        self.import_pending = False
        self.foci = None
        self.activate_scene(scene_dir)

    def activate_scene(self, scene_dir: Path):
        preview_path = scene_dir / "central_visible_voxel_0p1.ply"
        obstacle_path = scene_dir / "projected_obstacle_voxel_0p1.ply"
        preview_xy = load_points(preview_path)
        obstacle_xy = load_points(obstacle_path)
        route_path = scene_dir / "route_demo.json"
        if route_path.exists():
            route = json.loads(route_path.read_text())
            if not route.get("diagnostic_passed"):
                raise ValueError("保存的 FOCI 轨迹未通过诊断")
            saved_original = np.asarray(route["trajectory"], dtype=float)[:, :2]
            saved_start = np.asarray(route["start"], dtype=float)[[0, 1, 3]]
        else:
            saved_original = np.empty((0, 2))
            saved_start = None
        reference = np.vstack((preview_xy, saved_original))
        grid = Grid(obstacle_xy, reference)
        if grid.static.size > 1_000_000:
            raise ValueError("完整地图超过 100 万栅格；请调大导入体素或裁剪场景")
        if saved_start is None:
            center = (preview_xy.min(axis=0) + preview_xy.max(axis=0)) / 2
            available = np.argwhere(grid.free)
            if not len(available):
                raise ValueError("地图中没有可放置机器狗的空地")
            centers = grid.origin + (available + .5) * grid.resolution
            saved_start = np.r_[centers[np.argmin(np.linalg.norm(centers - center, axis=1))], 0.0]
        meta_path = scene_dir / "import_metadata.json"
        metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        floor = float(metadata.get("floor_z", -1.0))
        plant = Plant(grid, saved_start.copy(), self.image_nav_root)
        cloud = preview_cloud(preview_path, -1.0 - floor)
        foci = FociWorker(scene_dir, self.foci_root)
        cells = np.floor((preview_xy - grid.origin) / grid.resolution).astype(int)
        inside = ((cells >= 0) & (cells < grid.shape)).all(axis=1)
        coverage = np.unique(np.ravel_multi_index(cells[inside].T, grid.shape)).tolist()
        with self.lock:
            old_foci = self.foci
            self.plan_version += 1
            self.scene_dir = scene_dir
            self.scene_name = metadata.get("original_filename", "场景 65")
            self.scene_metadata = metadata
            self.saved_original = saved_original
            self.saved_start = saved_start
            self.original = saved_original.copy()
            self.goal = saved_original[-1].copy() if len(saved_original) else saved_start[:2].copy()
            self.grid = grid
            self.plant = plant
            self.cloud = cloud
            self.coverage = coverage
            self.foci = foci
            self.route_source = "FOCI 预存" if len(saved_original) else "等待选择起终点"
            self.waypoints = []
            self.remaining_waypoints = []
            self.waypoint_arcs = []
            self.import_pending = False
            self.reset(clear=True)
            if not len(saved_original):
                self.mode = "choose_route"
        if old_foci is not None:
            old_foci.close()

    def begin_import(self):
        with self.lock:
            if self.import_pending:
                raise ValueError("已有场景正在导入")
            self.import_pending = True
            self.running = False
            self.plan_version += 1
            self.plan_pending = False
            self.mode = "importing"

    def fail_import(self, message: str):
        with self.lock:
            self.import_pending = False
            self.plan_error = message
            self.mode = "ready" if len(self.active) >= 2 else "choose_route"

    def import_scene(self, upload: Path, filename: str, options: dict):
        self.import_root.mkdir(parents=True, exist_ok=True)
        target = self.import_root / uuid.uuid4().hex[:12]
        target.mkdir(parents=True, exist_ok=False)
        try:
            source = unpack_source(upload, target, filename)
            metadata = convert(source, target, original_name=filename, **options)
            self.activate_scene(target)
            return metadata
        except Exception:
            shutil.rmtree(target, ignore_errors=True)
            raise

    def reset(self, clear=False):
        with self.lock:
            self.plan_version += 1
            self.plan_pending = False
            self.plan_error = ""
            self.plan_meta = {}
            if clear:
                self.obstacles = []
                self.next_id = 1
            self.plant.reset()
            self.sim_time = 0.0
            self.running = False
            self.mode = "ready"
            self.active = self.original.copy()
            self.route_progress = 0.0
            self.trace = [self.plant.xyyaw[:2].tolist()]
            self.replans = 0
            self.last_replan = -10.0
            self.brake_ticks = 0
            self.dirty = False
            self.events = []
            self.remaining_waypoints = [point[:] for point in self.waypoints]
            self.waypoint_arcs = []
            for obs in self.obstacles:
                obs["position"] = obs["start"][:]
                obs["created_at"] = 0.0

    def obstacle_position(self, obs: dict, future: float) -> np.ndarray:
        a = np.asarray(obs["start"])
        if obs["kind"] == "static":
            return a
        b = np.asarray(obs["end"])
        span = float(np.linalg.norm(b - a))
        if span < 1e-6:
            return a
        phase = min(max(self.sim_time + future - obs["created_at"], 0.0) * obs["speed"] / span, 1.0)
        return a + (b - a) * phase

    def add_obstacle(self, payload: dict) -> dict:
        with self.lock:
            if self.plan_pending and not self.running and len(self.original) == 0:
                raise ValueError("请等待初始 FOCI 轨迹优化完成后再添加障碍")
            if len(self.obstacles) >= MAX_OBSTACLES:
                raise ValueError(f"最多添加 {MAX_OBSTACLES} 个障碍")
            kind = payload.get("kind")
            if kind not in ("static", "moving"):
                raise ValueError("障碍类型必须是 static 或 moving")
            try:
                start = np.asarray(payload["start"], dtype=float)
                end = np.asarray(payload.get("end", payload["start"]), dtype=float)
                radius = float(payload.get("radius", .25))
                speed = float(payload.get("speed", .25))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("坐标或参数无效") from exc
            if start.shape != (2,) or end.shape != (2,) or not np.isfinite(start).all() or not np.isfinite(end).all():
                raise ValueError("请提供有限的二维坐标")
            if not (.12 <= radius <= .45 and .05 <= speed <= .7):
                raise ValueError("半径须为 0.12–0.45，速度须为 0.05–0.7 场景单位/秒")
            for p in (start, end):
                cell = self.grid.cell(p)
                if not self.grid.inside(cell) or self.grid.static_clearance[cell] < radius + .05:
                    raise ValueError("放置点与扫描场景障碍重合，或超出地图")
                if np.linalg.norm(p - self.plant.xyyaw[:2]) < radius + self.grid.robot_radius + .18:
                    raise ValueError("障碍过于靠近机器狗，请放远一些")
                if np.linalg.norm(p - self.goal) < radius + self.grid.robot_radius + .12:
                    raise ValueError("障碍过于靠近终点")
            if kind == "moving":
                for p in np.linspace(start, end, 20):
                    cell = self.grid.cell(p)
                    if not self.grid.inside(cell) or self.grid.static_clearance[cell] < radius + .02:
                        raise ValueError("移动路径穿过了扫描场景中的静态障碍")
            obs = {"id": self.next_id, "kind": kind, "start": start.tolist(), "end": end.tolist(),
                   "position": start.tolist(), "radius": radius, "speed": speed,
                   "created_at": self.sim_time}
            self.next_id += 1
            self.obstacles.append(obs)
            self.dirty = True
            if self.plan_pending:
                self.plan_version += 1
                self.plan_pending = False
                self.mode = "waiting"
            self.events.append(f"{self.sim_time:.1f}s 添加{'静态' if kind == 'static' else '移动'}障碍 #{obs['id']}")
            return obs.copy()

    def remove_obstacle(self, obstacle_id: int):
        with self.lock:
            old = len(self.obstacles)
            self.obstacles = [o for o in self.obstacles if o["id"] != obstacle_id]
            if len(self.obstacles) == old:
                raise ValueError("找不到该障碍")
            self.dirty = True
            if self.plan_pending:
                self.plan_version += 1
                self.plan_pending = False
                self.mode = "waiting"
            self.events.append(f"{self.sim_time:.1f}s 移除障碍 #{obstacle_id}")

    def set_route(self, payload: dict) -> dict:
        """Choose endpoints before a run; every new route comes from FOCI."""
        with self.lock:
            if self.running or self.sim_time > 0:
                raise ValueError("请先点击“重置位置”，再设置起点和终点")
            restore = payload.get("restore") is True
            if restore:
                if not len(self.saved_original):
                    raise ValueError("导入场景还没有预存路线，请在地图上选择起点和终点")
                start = self.saved_start[:2].copy()
                goal = self.saved_original[-1].copy()
                route = self.saved_original.copy()
                start_yaw = float(self.saved_start[2])
                source = "FOCI"
                waypoints = []
            else:
                try:
                    start = np.asarray(payload["start"], dtype=float)
                    goal = np.asarray(payload["goal"], dtype=float)
                    waypoints = np.asarray(payload.get("waypoints", []), dtype=float).reshape(-1, 2)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError("请先在地图选择起点和终点") from exc
                if start.shape != (2,) or goal.shape != (2,) or not np.isfinite(start).all() or not np.isfinite(goal).all():
                    raise ValueError("起点和终点必须是有效的二维坐标")
                if len(waypoints) > 3 or not np.isfinite(waypoints).all():
                    raise ValueError("最多选择 3 个有效途经点")
                if np.linalg.norm(start - goal) < .6:
                    raise ValueError("起点和终点至少相距 0.6 场景单位")
                selected = [start, *waypoints, goal]
                if any(np.linalg.norm(a - b) < .4 for a, b in zip(selected[:-1], selected[1:])):
                    raise ValueError("相邻起终点或途经点至少相距 0.4 场景单位")
                for label, p in (("起点", start), *(("途经点", p) for p in waypoints), ("终点", goal)):
                    cell = self.grid.cell(p)
                    if not self.grid.inside(cell) or not self.grid.free[cell]:
                        raise ValueError(f"{label}位于障碍物内、离障碍太近或超出地图")
                obstacles = self.planning_obstacles()
                for label, p in (("起点", start), *(("途经点", p) for p in waypoints), ("终点", goal)):
                    if any(np.linalg.norm(p - item["center"]) < item["radius"] + self.grid.robot_radius + self.grid.margin + .1
                           for item in obstacles):
                        raise ValueError(f"{label}离新增障碍太近")
                # A* provides heading estimates only. Its polyline is never shown
                # or followed; the accepted trajectory must come from FOCI.
                try:
                    seeds = [self.grid.plan(a, b,
                              [np.asarray(item["center"]) for item in obstacles],
                              max((item["radius"] for item in obstacles), default=.25)
                              + self.grid.robot_radius + self.grid.margin + .1)
                             for a, b in zip(selected[:-1], selected[1:])]
                except ValueError as exc:
                    raise ValueError("选定的点之间没有找到可通行路线，请调整途经点") from exc
                start_yaw = float(math.atan2(*(seeds[0][1] - seeds[0][0])[::-1]))
                goal_yaw = float(math.atan2(*(seeds[-1][-1] - seeds[-1][-2])[::-1]))
                source = "自选 FOCI 优化"
            for label, p in (("起点", start), ("终点", goal)):
                if any(np.linalg.norm(p - self.obstacle_position(obs, 0)) <
                       obs["radius"] + self.grid.robot_radius + self.grid.margin + .1
                       for obs in self.obstacles):
                    raise ValueError(f"{label}离新增障碍太近，请先移走障碍")
            if restore:
                self.waypoints = []
                self.original = route
                self.goal = goal
                self.plant.start = np.r_[start, start_yaw]
                self.route_source = source
                self.reset(clear=False)
                self.events.append("0.0s 已恢复预存且通过检查的 FOCI 路线")
            else:
                self.waypoints = [p.tolist() for p in waypoints]
                self.reset(clear=False)
                self.original = np.empty((0, 2))
                self.active = self.original.copy()
                self.goal = goal
                self.plant.start = np.r_[start, start_yaw]
                self.plant.reset()
                self.trace = [self.plant.xyyaw[:2].tolist()]
                self.route_source = source
                self.start_plan(initial=True, start_yaw=start_yaw, goal_yaw=goal_yaw)
            return self.state()

    def planning_obstacles(self) -> list[dict]:
        return [{"center": self.obstacle_position(obs, h).tolist(), "radius": obs["radius"],
                 "kind": obs["kind"]}
                for obs in self.obstacles
                for h in ((0,) if obs["kind"] == "static" else (0, .75, 1.5, 2.25))]

    def goal_block_reason(self, obstacles: list[dict]) -> str:
        clearance = self.grid.robot_radius + self.grid.margin + .1
        targets = [("途经点", np.asarray(p)) for p in self.remaining_waypoints] + [("终点", self.goal)]
        for label, target in targets:
            for item in obstacles:
                distance = float(np.linalg.norm(target - item["center"]))
                if distance < item["radius"] + clearance:
                    return (f"移动障碍的当前或预测位置暂时占用{label}安全区，机器狗停车等待其移开"
                            if item["kind"] == "moving" else f"新增静态障碍占用{label}安全区，请移开障碍")
        return ""

    def validate_foci_route(self, path: np.ndarray, obstacles: list[dict]) -> bool:
        if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
            return False
        if not route_is_clear(self.grid, path, self.grid.free, [], 0):
            return False
        for item in obstacles:
            if route_is_clear(self.grid, path, self.grid.free,
                              [np.asarray(item["center"])],
                              item["radius"] + self.grid.robot_radius + self.grid.margin + .1) is False:
                return False
        return True

    def start_plan(self, initial=False, start_yaw=None, goal_yaw=None):
        if self.plan_pending:
            return
        obstacles = self.planning_obstacles()
        blocked = self.goal_block_reason(obstacles)
        if blocked:
            if self.plan_error != blocked:
                self.events.append(f"{self.sim_time:.1f}s {blocked}")
            self.plan_error = blocked
            self.mode = "waiting" if self.running else "route_failed"
            self.last_replan = self.sim_time
            return
        self.plan_version += 1
        version = self.plan_version
        self.plan_pending = True
        self.plan_error = ""
        self.mode = "optimizing"
        self.last_replan = self.sim_time
        pose = self.plant.xyyaw
        if initial:
            pose = np.r_[self.plant.start[:2], start_yaw]
        if goal_yaw is None:
            direction = self.original[-1] - self.original[-2] if len(self.original) >= 2 else self.goal - pose[:2]
            goal_yaw = float(math.atan2(direction[1], direction[0]))
        request = {"request_id": version, "start": [float(pose[0]), float(pose[1]), -.85, float(pose[2])],
                   "goal": [float(self.goal[0]), float(self.goal[1]), -.85, float(goal_yaw)],
                   "obstacles": obstacles,
                   "waypoints": [[float(p[0]), float(p[1]), -.85] for p in self.remaining_waypoints]}
        planned_waypoints = [p[:] for p in self.remaining_waypoints]
        self.events.append(f"{self.sim_time:.1f}s FOCI 正在优化{'初始' if initial else '绕障'}轨迹")

        def work():
            result = {}
            try:
                result = self.foci.solve(request)
                path = np.asarray(result["trajectory"], dtype=float)[:, :2] if result.get("accepted") else None
                valid = path is not None and self.validate_foci_route(path, obstacles)
                error = "" if valid else ("FOCI 已收敛，但二维栅格碰撞检查未通过" if path is not None
                    else result.get("error") or f"FOCI 求解未通过 ({result.get('solver_status', 'unknown')})")
            except Exception as exc:
                path, valid, error = None, False, str(exc)
            with self.lock:
                if version != self.plan_version:
                    return
                self.plan_pending = False
                self.plan_error = error
                self.plan_meta = {k: result.get(k) for k in
                                  ("seconds", "solver_status", "minimum_center_distance")}
                if valid:
                    if initial:
                        self.original = path.copy()
                    self.active = path
                    self.route_progress = 0.0
                    self.remaining_waypoints = planned_waypoints
                    arc = lengths(path)
                    indices = result.get("waypoint_indices") or []
                    if len(indices) == len(self.remaining_waypoints):
                        self.waypoint_arcs = [float(arc[int(i)]) for i in indices]
                    else:
                        self.waypoint_arcs = [float(arc[np.argmin(np.linalg.norm(path - p, axis=1))])
                                              for p in self.remaining_waypoints]
                    self.route_source = "FOCI 优化"
                    if not initial:
                        self.replans += 1
                    self.mode = "ready" if initial or not self.running else "detour"
                    self.dirty = False
                    self.events.append(f"{self.sim_time:.1f}s FOCI 优化通过，{len(path)} 个轨迹点")
                else:
                    self.mode = "waiting" if self.running else "route_failed"
                    self.events.append(f"{self.sim_time:.1f}s {error}")
        threading.Thread(target=work, daemon=True).start()

    def predicted_distance(self) -> float:
        if not self.obstacles:
            return math.inf
        path = self.active
        arc = lengths(path)
        horizon = np.linspace(0, 3, 19)
        position_arc = np.minimum(self.route_progress + .32 * horizon, arc[-1])
        route_xy = np.column_stack([np.interp(position_arc, arc, path[:, i]) for i in range(2)])
        return min(
            float(np.linalg.norm(route_xy[i] - self.obstacle_position(obs, float(h)))) -
            obs["radius"] - self.grid.robot_radius - self.grid.margin
            for obs in self.obstacles for i, h in enumerate(horizon))

    def route_obstructed(self) -> bool:
        if not self.obstacles:
            return False
        arc = lengths(self.active)
        s = np.linspace(self.route_progress, arc[-1], 160)
        route_xy = np.column_stack([np.interp(s, arc, self.active[:, i]) for i in range(2)])
        return any(np.linalg.norm(route_xy - self.obstacle_position(o, 0), axis=1).min() <
                   o["radius"] + self.grid.robot_radius + self.grid.margin
                   for o in self.obstacles if o["kind"] == "static")

    def tick(self):
        with self.lock:
            if not self.running or self.mode in ("reached", "collision", "fallen"):
                return
            dog = self.plant.xyyaw
            if len(self.active) >= 2:
                self.route_progress = advance_route_progress(
                    self.active, dog[:2], self.route_progress)
            if self.waypoint_arcs and len(self.active) >= 2:
                while self.waypoint_arcs and self.route_progress >= self.waypoint_arcs[0] - .12:
                    self.waypoint_arcs.pop(0)
                    self.remaining_waypoints.pop(0)
            if (len(self.active) >= 2 and not self.remaining_waypoints
                    and self.route_progress >= lengths(self.active)[-1] - .35
                    and np.linalg.norm(dog[:2] - self.goal) <= .24):
                self.mode, self.running = "reached", False
                self.events.append(f"{self.sim_time:.1f}s 到达终点")
                return
            if self.plant.contact_added or self.plant.contact_static or self.plant.fallen:
                self.mode = "fallen" if self.plant.fallen else "collision"
                self.running = False
                self.events.append(f"{self.sim_time:.1f}s {self.mode}")
                return
            if self.plan_pending:
                # Keep the simulated obstacles still while an expensive FOCI
                # solve runs, so its prediction snapshot is not stale on arrival.
                self.plant.step((0.0, 0.0), DT, self.obstacles)
                return
            near = self.predicted_distance() < .03
            change = self.route_obstructed() or (self.dirty and not any(o["kind"] == "moving" for o in self.obstacles))
            if self.dirty and not change and not near and self.mode != "waiting":
                self.dirty = False
            retry_allowed = (self.mode != "waiting" or self.dirty or
                             any(o["kind"] == "moving" for o in self.obstacles))
            if self.mode == "waiting" and not retry_allowed:
                command = (0.0, 0.0)
            elif near or change or self.mode == "waiting":
                self.brake_ticks += 1
                if self.brake_ticks >= 5 and self.sim_time - self.last_replan > .7:
                    self.dirty = False
                    self.start_plan()
                    self.brake_ticks = 0
                else:
                    if self.mode != "waiting":
                        self.mode = "braking"
                command = (0.0, 0.0)
            else:
                self.brake_ticks = 0
                arc = lengths(self.active)
                s = min(self.route_progress + .55, float(arc[-1]))
                target = np.array([np.interp(s, arc, self.active[:, i]) for i in range(2)])
                error = wrap(math.atan2(target[1] - dog[1], target[0] - dog[0]) - dog[2])
                yaw = float(np.clip(1.5 * error, -.85, .85))
                forward = .32 if abs(error) < .32 else .15 if abs(error) < .65 else 0.0
                if np.linalg.norm(dog[:2] - self.goal) < .55:
                    forward = min(forward, .20)
                command = (forward, yaw)
                if self.mode not in ("detour",):
                    self.mode = "tracking"
            for obs in self.obstacles:
                obs["position"] = self.obstacle_position(obs, 0).tolist()
            self.plant.step(command, DT, self.obstacles)
            self.sim_time += DT
            if len(self.trace) == 0 or np.linalg.norm(self.plant.xyyaw[:2] - self.trace[-1]) > .025:
                self.trace.append(self.plant.xyyaw[:2].tolist())

    def state(self) -> dict:
        with self.lock:
            return {"time": round(self.sim_time, 2), "running": self.running, "mode": self.mode,
                    "dog": self.plant.xyyaw.tolist(), "route": self.active.tolist(), "trace": self.trace[-1200:],
                    "start": self.plant.start[:2].tolist(), "goal": self.goal.tolist(),
                    "route_progress": round(self.route_progress, 3),
                    "initial_route": self.original.tolist(), "route_source": self.route_source,
                    "waypoints": self.waypoints, "remaining_waypoints": self.remaining_waypoints,
                    "planning": self.plan_pending, "plan_error": self.plan_error,
                    "plan_meta": self.plan_meta,
                    "scene_name": self.scene_name, "scene_metadata": self.scene_metadata,
                    "obstacles": self.obstacles, "replans": self.replans, "events": self.events[-16:],
                    "contacts": {"added": self.plant.contact_added, "static": self.plant.contact_static},
                    "observation": "simulator/editor truth"}

    def config(self) -> dict:
        grid = self.grid
        occupied = np.flatnonzero(grid.static.ravel()).tolist()
        return {"origin": grid.origin.tolist(), "shape": grid.shape.tolist(), "resolution": grid.resolution,
                "occupied": occupied, "coverage": self.coverage,
                "initial_route": self.original.tolist(), "goal": self.goal.tolist(),
                "robot_radius": grid.robot_radius, "margin": grid.margin,
                "cloud_points": len(self.cloud) // 24, "max_obstacles": MAX_OBSTACLES,
                "scene_units_calibrated": False, "has_saved_route": bool(len(self.saved_original)),
                "scene_name": self.scene_name}


class Handler(BaseHTTPRequestHandler):
    demo: Demo

    def log_message(self, fmt, *args):
        if not self.path.startswith("/api/state"):
            super().log_message(fmt, *args)

    def send_bytes(self, data: bytes, content_type: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/config":
            data, content_type = json.dumps(self.demo.config()).encode(), "application/json"
        elif self.path == "/api/state":
            data, content_type = json.dumps(self.demo.state()).encode(), "application/json"
        elif self.path == "/api/cloud.bin":
            data, content_type = self.demo.cloud, "application/octet-stream"
        else:
            name = {"/": "index.html", "/app.js": "app.js", "/style.css": "style.css"}.get(self.path)
            if name is None:
                self.send_error(404)
                return
            data = (WEB / name).read_bytes()
            content_type = {"index.html": "text/html; charset=utf-8", "app.js": "text/javascript; charset=utf-8",
                            "style.css": "text/css; charset=utf-8"}[name]
        self.send_bytes(data, content_type)

    def do_POST(self):
        try:
            if urlsplit(self.path).path == "/api/import":
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 8 * 1024**3:
                    raise ValueError("文件为空或超过 8 GiB")
                name = Path(unquote(self.headers.get("X-Filename", "")).replace("\\", "/")).name
                if not name.lower().endswith((".ply", ".zip")):
                    raise ValueError("请选择 Z-up 3DGS PLY 或含单个 PLY 的 ZIP")
                query = parse_qs(urlsplit(self.path).query)
                def option(key, default):
                    return float(query[key][0]) if key in query else default
                raw_floor = query.get("floor_z", ["auto"])[0]
                options = {"min_opacity": option("min_opacity", .5),
                           "floor_z": None if raw_floor == "auto" else float(raw_floor),
                           "min_height": option("min_height", .25),
                           "max_height": option("max_height", 1.5),
                           "voxel_size": option("voxel_size", .1)}
                self.demo.begin_import()
                upload = Path(tempfile.gettempdir()) / f"foci-upload-{uuid.uuid4().hex}"
                try:
                    with upload.open("wb") as target:
                        left = size
                        while left:
                            part = self.rfile.read(min(left, 4 * 1024**2))
                            if not part:
                                raise ValueError("文件上传中断")
                            target.write(part)
                            left -= len(part)
                    result = self.demo.import_scene(upload, name, options)
                except Exception as exc:
                    self.demo.fail_import(str(exc))
                    raise
                finally:
                    upload.unlink(missing_ok=True)
                self.send_bytes(json.dumps(result, ensure_ascii=False).encode(), "application/json; charset=utf-8")
                return
            n = int(self.headers.get("Content-Length", "0"))
            if n < 0 or n > 10000:
                raise ValueError("请求过大")
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/obstacles":
                result = self.demo.add_obstacle(body)
            elif self.path == "/api/route":
                result = self.demo.set_route(body)
            elif self.path == "/api/scene":
                if body.get("restore") is not True:
                    raise ValueError("未知场景操作")
                self.demo.activate_scene(self.demo.default_scene_dir)
                result = self.demo.state()
            elif self.path == "/api/remove":
                self.demo.remove_obstacle(int(body["id"]))
                result = {"ok": True}
            elif self.path == "/api/control":
                action = body.get("action")
                with self.demo.lock:
                    if action == "start":
                        if self.demo.import_pending:
                            raise ValueError("请等待场景导入完成")
                        if self.demo.mode in ("reached", "collision", "fallen"):
                            raise ValueError("请先重置仿真")
                        if self.demo.plan_pending or self.demo.mode == "route_failed" or len(self.demo.active) < 2:
                            raise ValueError("请等待 FOCI 优化通过后再开始仿真")
                        self.demo.running = True
                    elif action == "pause":
                        self.demo.running = False
                    elif action == "reset":
                        self.demo.reset(clear=False)
                    elif action == "clear":
                        self.demo.reset(clear=True)
                    else:
                        raise ValueError("未知操作")
                result = self.demo.state()
            else:
                self.send_error(404)
                return
            data = json.dumps(result).encode()
            self.send_bytes(data, "application/json")
        except (ValueError, KeyError, TypeError, OSError, RuntimeError, zipfile.BadZipFile) as exc:
            data = json.dumps({"error": str(exc)}, ensure_ascii=False).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, default=HERE)
    parser.add_argument("--image-nav-root", type=Path)
    parser.add_argument("--foci-root", type=Path)
    parser.add_argument("--import-root", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    scene_dir = args.scene_dir.resolve()
    root = (args.image_nav_root or scene_dir.parent / "Image_nav_mac" / "go2_gs_image_nav").resolve()
    foci_root = (args.foci_root or HERE.parent / "foci-mac").resolve()
    import_root = (args.import_root or HERE / "imported_scenes").resolve()
    demo = Demo(scene_dir, root, foci_root, import_root)
    Handler.demo = demo
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)

    def loop():
        next_tick = time.monotonic()
        while True:
            demo.tick()
            next_tick += DT
            time.sleep(max(0, next_tick - time.monotonic()))
            if time.monotonic() - next_tick > .5:
                next_tick = time.monotonic()

    threading.Thread(target=loop, daemon=True).start()
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
