"""Closed-loop Go2 MuJoCo demonstration with a moving obstacle and online replanning.

The initial route is the saved FOCI trajectory for scene 65. Dynamic replans use
an inflated 2-D occupancy grid and A*, rather than invoking the slow FOCI CPU
optimizer in the control loop. Dynamic obstacle observations are simulator truth.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent


def load_points(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        count = None
        properties = []
        while True:
            line = stream.readline().decode("ascii").strip()
            if line == "format binary_little_endian 1.0":
                pass
            elif line.startswith("element vertex "):
                count = int(line.split()[-1])
            elif line.startswith("property "):
                kind, name = line.split()[1:]
                if kind != "float":
                    raise ValueError("Expected float-only vertex properties")
                properties.append(name)
            elif line == "end_header":
                break
        if count is None or properties[:3] != ["x", "y", "z"]:
            raise ValueError("Unsupported PLY layout")
        data = np.fromfile(stream, dtype="<f4", count=count * len(properties))
    if data.size != count * len(properties):
        raise ValueError("Incomplete PLY vertex data")
    return data.reshape(count, len(properties))[:, :2].astype(np.float64)


def wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def lengths(path: np.ndarray) -> np.ndarray:
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]


def path_target(path: np.ndarray, xy: np.ndarray, lookahead: float) -> tuple[np.ndarray, float]:
    a, b = path[:-1], path[1:]
    delta = b - a
    denom = np.maximum((delta * delta).sum(axis=1), 1e-12)
    fraction = np.clip(((xy - a) * delta).sum(axis=1) / denom, 0.0, 1.0)
    closest = a + fraction[:, None] * delta
    index = int(np.argmin(((closest - xy) ** 2).sum(axis=1)))
    arc = lengths(path)
    progress = arc[index] + fraction[index] * (arc[index + 1] - arc[index])
    target_arc = min(progress + lookahead, arc[-1])
    j = min(int(np.searchsorted(arc, target_arc, side="right")) - 1, len(path) - 2)
    u = (target_arc - arc[j]) / max(arc[j + 1] - arc[j], 1e-9)
    return path[j] * (1 - u) + path[j + 1] * u, progress


class Grid:
    def __init__(self, points: np.ndarray, reference: np.ndarray, resolution: float = 0.1):
        self.resolution = resolution
        self.origin = np.floor((reference.min(axis=0) - 1.5) / resolution) * resolution
        upper = np.ceil((reference.max(axis=0) + 1.5) / resolution) * resolution
        self.shape = np.ceil((upper - self.origin) / resolution).astype(int)
        self.static = np.zeros(tuple(self.shape), dtype=bool)
        cells = np.floor((points - self.origin) / resolution).astype(int)
        cells = cells[((cells >= 0) & (cells < self.shape)).all(axis=1)]
        self.static[cells[:, 0], cells[:, 1]] = True
        # Conservative center-space inflation for the rectangular Go2 body.
        self.static_clearance = distance_transform_edt(~self.static) * resolution
        self.robot_radius = math.hypot(.588 / 2, .22 / 2)
        self.margin = .08
        self.free = self.static_clearance > self.robot_radius + self.margin
        xx, yy = np.indices(tuple(self.shape))
        self.centers = self.origin + (np.stack((xx, yy), axis=-1) + .5) * resolution

    def cell(self, xy: np.ndarray) -> tuple[int, int]:
        return tuple(np.floor((xy - self.origin) / self.resolution).astype(int))

    def inside(self, cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < self.shape[0] and 0 <= cell[1] < self.shape[1]

    def blocked_with_dynamic(self, centers: list[np.ndarray], radius: float) -> np.ndarray:
        free = self.free.copy()
        for center in centers:
            free &= ((self.centers - center) ** 2).sum(axis=2) > radius * radius
        return free

    def plan(self, start: np.ndarray, goal: np.ndarray, dynamic: list[np.ndarray], radius: float) -> np.ndarray:
        free = self.blocked_with_dynamic(dynamic, radius)
        s, t = self.cell(start), self.cell(goal)
        if not self.inside(s) or not self.inside(t) or not free[t]:
            raise ValueError("Start or goal outside the traversable grid")
        # The robot can stand just inside a newly detected obstacle's inflated
        # region. Open only its current cell; an occupied next cell stays blocked.
        free[s] = True
        queue = [(0.0, 0.0, s)]
        cost = {s: 0.0}
        parent = {}
        steps = ((1, 0), (-1, 0), (0, 1), (0, -1),
                 (1, 1), (1, -1), (-1, 1), (-1, -1))
        while queue:
            _, old, p = heapq.heappop(queue)
            if old > cost[p] + 1e-8:
                continue
            if p == t:
                break
            for dx, dy in steps:
                q = (p[0] + dx, p[1] + dy)
                if not self.inside(q) or not free[q]:
                    continue
                if dx and dy and not (free[p[0] + dx, p[1]] and free[p[0], p[1] + dy]):
                    continue
                clearance = max(float(self.static_clearance[q]) - self.robot_radius, .05)
                step = math.hypot(dx, dy) * (1.0 + .02 / clearance**2)
                new = old + step
                if new < cost.get(q, math.inf):
                    cost[q] = new
                    parent[q] = p
                    h = math.dist(q, t)
                    heapq.heappush(queue, (new + h, new, q))
        if t not in cost:
            raise ValueError("No clear route around the moving obstacle")
        path = [t]
        while path[-1] != s:
            path.append(parent[path[-1]])
        path = path[::-1]
        raw = np.asarray([self.origin + (np.array(p) + .5) * self.resolution for p in path])
        raw[0], raw[-1] = start, goal
        return self.simplify(raw, free)

    def line_clear(self, a: np.ndarray, b: np.ndarray, free: np.ndarray) -> bool:
        n = max(2, int(np.linalg.norm(b - a) / (self.resolution / 3)) + 1)
        cells = np.floor((np.linspace(a, b, n) - self.origin) / self.resolution).astype(int)
        return bool(((cells >= 0) & (cells < self.shape)).all() and free[cells[:, 0], cells[:, 1]].all())

    def simplify(self, raw: np.ndarray, free: np.ndarray) -> np.ndarray:
        out = [raw[0]]
        i = 0
        while i < len(raw) - 1:
            j = len(raw) - 1
            while j > i + 1 and not self.line_clear(raw[i], raw[j], free):
                j -= 1
            out.append(raw[j])
            i = j
        return np.asarray(out)


class DynamicGo2Plant:
    """Articulated Go2 locomotion plus static map geoms and one mocap obstacle."""

    def __init__(self, grid: Grid, start: np.ndarray, obstacle_start: np.ndarray, image_nav_root: Path):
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
        moving = ET.SubElement(world, "body", name="moving_obstacle", mocap="true",
                               pos=f"{obstacle_start[0]} {obstacle_start[1]} .42")
        ET.SubElement(moving, "geom", name="map_obstacle_dynamic", type="cylinder",
                      size=".25 .42", rgba=".9 .2 .15 1", friction=".8 .02 .01")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.base_id = self.model.body("base_link").id
        self.dynamic_id = self.model.geom("map_obstacle_dynamic").id
        self.dynamic_mocap = self.model.body("moving_obstacle").mocapid[0]
        self.ground_id = self.model.geom("ground").id
        self.feet = {self.model.geom(name).id for name in ("FR", "FL", "RR", "RL")}
        self.static_ids = {i for i in range(self.model.ngeom)
                           if self.model.geom(i).name.startswith("map_obstacle_") and i != self.dynamic_id}
        self.controller = Go2VelocityController(self.model)
        self.start = np.asarray(start, dtype=float)
        self.contact_static = self.contact_dynamic = self.fallen = False
        self.dynamic_contact_count = 0
        self.remainder = 0.0
        self.initialize(obstacle_start)

    def initialize(self, obstacle_start: np.ndarray):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = [*self.start[:2], .32]
        yaw = self.start[2]
        self.data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.data.qpos[self.controller.qpos_indices] = self.controller.default
        self.data.mocap_pos[self.dynamic_mocap] = [*obstacle_start, .42]
        self.controller.reset()
        self.remainder = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.step((0.0, 0.0), .6, obstacle_start)

    @property
    def xyyaw(self) -> np.ndarray:
        rot = self.data.xmat[self.base_id].reshape(3, 3)
        return np.r_[self.data.xpos[self.base_id, :2], math.atan2(rot[1, 0], rot[0, 0])]

    def step(self, command: tuple[float, float], duration: float, obstacle: np.ndarray):
        self.data.mocap_pos[self.dynamic_mocap] = [*obstacle, .42]
        self.controller.set_command(*command)
        self.remainder += duration
        dt = self.model.opt.timestep
        while self.remainder + 1e-10 >= dt:
            self.controller.apply(self.data)
            mujoco.mj_step(self.model, self.data)
            self.remainder -= dt
            for contact in self.data.contact[:self.data.ncon]:
                a, b = contact.geom1, contact.geom2
                if a == self.dynamic_id or b == self.dynamic_id:
                    self.contact_dynamic = True
                    self.dynamic_contact_count += 1
                if a in self.static_ids or b in self.static_ids:
                    self.contact_static = True
            if self.data.xpos[self.base_id, 2] < .16 or self.data.xmat[self.base_id, 8] < .6:
                self.fallen = True


def moving_obstacle(t: float, crossing: np.ndarray, normal: np.ndarray, args) -> np.ndarray:
    # Crosses the initial FOCI route and remains just past it.
    u = np.clip((t - args.cross_start) / (args.cross_end - args.cross_start), 0.0, 1.0)
    return crossing + normal * (args.cross_from * (1 - u) + args.cross_to * u)


def predicted_conflict(path: np.ndarray, xy: np.ndarray, t: float,
                       crossing: np.ndarray, normal: np.ndarray, speed: float, args) -> float:
    arc = lengths(path)
    a, b = path[:-1], path[1:]
    delta = b - a
    denom = np.maximum((delta * delta).sum(axis=1), 1e-12)
    fraction = np.clip(((xy - a) * delta).sum(axis=1) / denom, 0.0, 1.0)
    closest = a + fraction[:, None] * delta
    index = int(np.argmin(((closest - xy) ** 2).sum(axis=1)))
    progress = arc[index] + fraction[index] * (arc[index + 1] - arc[index])
    horizon = np.linspace(0.0, 3.0, 25)
    future_arc = np.minimum(progress + speed * horizon, arc[-1])
    path_xy = np.column_stack([np.interp(future_arc, arc, path[:, i]) for i in range(2)])
    obstacles = np.array([moving_obstacle(t + dt, crossing, normal, args) for dt in horizon])
    return float(np.linalg.norm(path_xy - obstacles, axis=1).min())


def draw_frame(grid: Grid, original: np.ndarray, active: np.ndarray, trace: list,
               dog: np.ndarray, obstacle: np.ndarray, goal: np.ndarray,
               t: float, mode: str, replan_count: int, min_clearance: float) -> np.ndarray:
    width, height, scale = 960, 800, 68
    image = np.full((height, width, 3), (246, 248, 250), dtype=np.uint8)
    def pix(xy):
        x = int(95 + (xy[0] - grid.origin[0]) * scale)
        y = int(height - 90 - (xy[1] - grid.origin[1]) * scale)
        return x, y
    for x, y in np.argwhere(grid.static):
        p = grid.origin + np.array([x, y]) * grid.resolution
        left, bottom = pix(p)
        right, top = pix(p + grid.resolution)
        cv2.rectangle(image, (left, top), (right, bottom), (107, 112, 119), -1)
    def poly(points, color, thick):
        pts = np.array([pix(p) for p in points], np.int32)
        if len(pts) >= 2:
            cv2.polylines(image, [pts], False, color, thick, cv2.LINE_AA)
    poly(original, (25, 120, 225), 2)
    if active is not original:
        poly(active, (0, 154, 220), 3)
    poly(np.array(trace)[:, :2], (40, 160, 40), 3)
    cv2.circle(image, pix(goal), 8, (35, 180, 40), -1)
    cv2.circle(image, pix(obstacle), int(.25 * scale), (45, 65, 230), -1)
    yaw = dog[2]
    corners = np.array([[.294, .11], [.294, -.11], [-.294, -.11], [-.294, .11]])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    body = np.array([pix(p) for p in corners @ rot.T + dog[:2]], np.int32)
    cv2.fillConvexPoly(image, body, (222, 125, 52), cv2.LINE_AA)
    cv2.arrowedLine(image, pix(dog[:2]), pix(dog[:2] + .34 * np.array([math.cos(yaw), math.sin(yaw)])),
                    (255, 255, 255), 2, tipLength=.3)
    cv2.rectangle(image, (0, 0), (width, 64), (34, 41, 50), -1)
    cv2.putText(image, f"FOCI route + moving obstacle | t={t:05.1f}s | {mode}", (20, 28),
                cv2.FONT_HERSHEY_SIMPLEX, .72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(image, f"replans={replan_count}  min dynamic clearance={min_clearance:.2f}", (20, 52),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, "orange: FOCI  yellow: online detour  green: executed  red: moving obstacle", (18, height - 22),
                cv2.FONT_HERSHEY_SIMPLEX, .50, (40, 50, 60), 1, cv2.LINE_AA)
    return image


def run(args, avoid: bool) -> dict:
    route_data = json.loads(args.route.read_text())
    if not route_data.get("diagnostic_passed"):
        raise ValueError("FOCI input trajectory did not pass its recorded diagnostic")
    original = np.asarray(route_data["trajectory"], dtype=float)[:, :2]
    goal = original[-1].copy()
    points = load_points(args.obstacle_ply)
    grid = Grid(points, original)
    if not all(grid.free[grid.cell(p)] for p in original):
        raise ValueError("Initial FOCI route intersects the inflated static grid")
    if not 1 <= args.crossing_index < len(original) - 1:
        raise ValueError("Crossing index must have a neighboring point on both sides")
    crossing = original[args.crossing_index].copy()
    tangent = original[args.crossing_index + 1] - original[args.crossing_index - 1]
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    obstacle_start = moving_obstacle(0, crossing, normal, args)
    plant = DynamicGo2Plant(grid, np.asarray(route_data["start"])[[0, 1, 3]],
                            obstacle_start, args.image_nav_root)
    path = original
    trace = [plant.xyyaw.copy()]
    samples = []
    mode = "tracking" if avoid else "baseline_no_avoidance"
    replans = []
    brake_steps = 0
    braking_ticks_total = 0
    min_dynamic_distance = math.inf
    start_wall = time.perf_counter()
    dt = 1.0 / 30.0
    video_path = args.output_dir / ("dynamic_avoidance.mp4" if avoid else "no_avoidance.mp4")
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (960, 800))
    if not writer.isOpened():
        raise RuntimeError("Could not create MP4 video")
    status = "timeout"
    try:
        for step in range(int(args.max_seconds / dt)):
            t = step * dt
            obstacle = moving_obstacle(t, crossing, normal, args)
            dog = plant.xyyaw
            # Simulator-truth obstacle position is the observation in this
            # first controlled experiment; no image/depth detection is claimed.
            separation = np.linalg.norm(dog[:2] - obstacle)
            min_dynamic_distance = min(min_dynamic_distance, separation)
            if plant.contact_dynamic or plant.contact_static:
                status = "collision"
                break
            if plant.fallen:
                status = "fallen"
                break
            if np.linalg.norm(dog[:2] - goal) <= .24:
                status = "reached"
                break
            if avoid:
                predicted = predicted_conflict(path, dog[:2], t, crossing, normal, .32, args)
                if predicted < .67 and separation < 1.7:
                    mode = "braking"
                    brake_steps += 1
                    braking_ticks_total += 1
                    plant.step((0.0, 0.0), dt, obstacle)
                    trace.append(plant.xyyaw.copy())
                    if step % 3 == 0:
                        samples.append([t, *plant.xyyaw, *obstacle, 0.0, 0.0, None])
                        writer.write(draw_frame(grid, original, path, trace, plant.xyyaw, obstacle, goal,
                                                t, mode, len(replans), min_dynamic_distance - grid.robot_radius - .25))
                    # Wait until velocity has decayed before replacing the route.
                    if brake_steps >= 12 and (not replans or t - replans[-1]["time_s"] > 2.0):
                        future = [moving_obstacle(t + h, crossing, normal, args) for h in (0.0, .75, 1.5, 2.25)]
                        plan_start = time.perf_counter()
                        try:
                            new_path = grid.plan(plant.xyyaw[:2], goal, future,
                                                 .25 + grid.robot_radius + grid.margin)
                            if np.linalg.norm(new_path[-1] - goal) < 1e-6:
                                path = new_path
                                replans.append({"time_s": round(t, 3), "wall_s": time.perf_counter()-plan_start,
                                                "waypoints": len(path), "length": float(lengths(path)[-1])})
                                mode = "detour"
                                brake_steps = 0
                        except ValueError:
                            mode = "waiting_for_clear_route"
                    continue
            target, progress = path_target(path, dog[:2], .55)
            error = wrap(math.atan2(target[1] - dog[1], target[0] - dog[0]) - dog[2])
            yaw = float(np.clip(1.5 * error, -.85, .85))
            forward = .32 if abs(error) < .32 else .15 if abs(error) < .65 else 0.0
            if np.linalg.norm(dog[:2] - goal) < .55:
                forward = min(forward, .20)
            plant.step((forward, yaw), dt, obstacle)
            trace.append(plant.xyyaw.copy())
            if step % 3 == 0:
                samples.append([t, *plant.xyyaw, *obstacle, forward, yaw, progress])
                writer.write(draw_frame(grid, original, path, trace, plant.xyyaw, obstacle, goal,
                                        t, mode, len(replans), min_dynamic_distance - grid.robot_radius - .25))
        else:
            t = args.max_seconds
    finally:
        writer.release()
    executed = np.asarray(trace)
    return {"mode": "dynamic_avoidance" if avoid else "no_avoidance_baseline",
            "status": status, "simulated_seconds": round(float(t), 3),
            "wall_seconds": round(time.perf_counter()-start_wall, 3),
            "start": route_data["start"], "goal": route_data["goal"],
            "goal_error_scene_units": float(np.linalg.norm(plant.xyyaw[:2]-goal)),
            "initial_foci_length_scene_units": float(lengths(original)[-1]),
            "executed_length_scene_units": float(lengths(executed[:, :2])[-1]),
            "minimum_dynamic_center_distance_scene_units": float(min_dynamic_distance),
            "minimum_dynamic_center_clearance_scene_units": float(min_dynamic_distance - grid.robot_radius - .25),
            "dynamic_contact": plant.contact_dynamic, "static_contact": plant.contact_static,
            "dynamic_contact_count": plant.dynamic_contact_count, "fallen": plant.fallen,
            "braking_seconds": round(braking_ticks_total * dt, 3),
            "replans": replans, "video": video_path.name,
            "obstacle_observation": "simulator ground truth, not camera or depth inference",
            "scenario": {"crossing_index": args.crossing_index, "cross_start_s": args.cross_start,
                         "cross_end_s": args.cross_end, "cross_from": args.cross_from,
                         "cross_to": args.cross_to, "obstacle_radius": .25},
            "scene_scale_calibrated": False,
            "static_collision_certified": False,
            "samples": samples,
            "trace": executed.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", type=Path, default=HERE)
    parser.add_argument("--image-nav-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=HERE / "dynamic_sim")
    parser.add_argument("--max-seconds", type=float, default=80.0)
    parser.add_argument("--crossing-index", type=int, default=32)
    parser.add_argument("--cross-start", type=float, default=9.0)
    parser.add_argument("--cross-end", type=float, default=22.0)
    parser.add_argument("--cross-from", type=float, default=1.0)
    parser.add_argument("--cross-to", type=float, default=-.1)
    parser.add_argument("--compare", action="store_true", help="Also run without avoidance")
    args = parser.parse_args()
    if args.cross_end <= args.cross_start or args.max_seconds <= 0:
        parser.error("Crossing end and maximum duration must exceed their start values")
    if args.image_nav_root is None:
        args.image_nav_root = args.scene_dir.parent / "Image_nav_mac" / "go2_gs_image_nav"
    args.route = args.scene_dir / "route_demo.json"
    args.obstacle_ply = args.scene_dir / "projected_obstacle_voxel_0p1.ply"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = [run(args, True)]
    if args.compare:
        results.append(run(args, False))
    for result in results:
        print(json.dumps({k: v for k, v in result.items() if k not in ("samples", "trace")},
                         ensure_ascii=False, indent=2), flush=True)
        name = "dynamic_avoidance.json" if result["mode"] == "dynamic_avoidance" else "no_avoidance.json"
        (args.output_dir / name).write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
