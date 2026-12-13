"""Stream a Z-up 3D Gaussian PLY into preview and projected obstacle PLYs.

Height filtering is a demo heuristic, not semantic terrain classification.
The original file is retained so the user can review or reprocess it.
"""
from __future__ import annotations

import json
import math
import shutil
import zipfile
from pathlib import Path

import numpy as np


REQUIRED = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
            "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}
MAX_UNCOMPRESSED = 8 * 1024**3


def unpack_source(upload: Path, target: Path, filename: str) -> Path:
    source = target / "source.ply"
    if filename.lower().endswith(".ply"):
        upload.replace(source)
        return source
    if not filename.lower().endswith(".zip"):
        raise ValueError("请选择 Z-up 的 3DGS .ply 或包含该 PLY 的 .zip 文件")
    with zipfile.ZipFile(upload) as archive:
        candidates = [entry for entry in archive.infolist()
                      if not entry.is_dir() and entry.filename.lower().endswith(".ply")
                      and "__macosx" not in entry.filename.lower()]
        if len(candidates) != 1:
            raise ValueError("ZIP 中需要恰好一个 3DGS PLY 文件")
        entry = candidates[0]
        if entry.file_size > MAX_UNCOMPRESSED:
            raise ValueError("解压后的 PLY 超过 8 GiB，请先缩小场景")
        with archive.open(entry) as reader, source.open("wb") as writer:
            shutil.copyfileobj(reader, writer, length=4 * 1024**2)
    upload.unlink()
    return source


def read_header(path: Path) -> tuple[list[str], np.dtype, int, int]:
    header: list[str] = []
    fields: list[str] = []
    count = None
    with path.open("rb") as stream:
        for _ in range(512):
            line = stream.readline()
            if not line:
                raise ValueError("PLY 头部不完整")
            entry = line.decode("ascii", errors="strict")
            header.append(entry)
            parts = entry.strip().split()
            if len(header) == 1 and parts != ["ply"]:
                raise ValueError("文件不是 PLY")
            if parts[:1] == ["format"] and parts[1:2] != ["binary_little_endian"]:
                raise ValueError("目前仅支持 binary_little_endian 3DGS PLY")
            if parts[:2] == ["element", "vertex"]:
                count = int(parts[2])
            elif parts[:1] == ["element"]:
                raise ValueError("目前仅支持只有 vertex 记录的 3DGS PLY")
            elif parts[:1] == ["property"]:
                if len(parts) != 3 or parts[1] != "float":
                    raise ValueError("目前仅支持 float 类型的 3DGS PLY 属性")
                fields.append(parts[2])
            elif parts == ["end_header"]:
                offset = stream.tell()
                break
        else:
            raise ValueError("PLY 头部过长")
    if count is None or count <= 0 or len(fields) != len(set(fields)):
        raise ValueError("PLY 顶点数或属性无效")
    missing = REQUIRED - set(fields)
    if missing:
        raise ValueError(f"缺少 3DGS 属性：{', '.join(sorted(missing))}")
    dtype = np.dtype([(field, "<f4") for field in fields])
    if path.stat().st_size != offset + count * dtype.itemsize:
        raise ValueError("PLY 文件长度与顶点数不符")
    return header, dtype, count, offset


def estimate_floor(records: np.memmap, opacity_logit: float) -> float:
    step = max(1, len(records) // 200_000)
    sample = records[::step]
    mask = np.isfinite(sample["z"]) & (sample["opacity"] >= opacity_logit)
    z = np.asarray(sample["z"][mask], dtype=float)
    if len(z) < 100 or np.ptp(z) < .1:
        raise ValueError("无法估计地面高度；请填写地面 Z，或上传未经投影的 3DGS PLY")
    low, high = np.quantile(z, [.02, .70])
    edges = np.arange(math.floor(low / .05) * .05,
                      math.ceil(high / .05) * .05 + .051, .05)
    if len(edges) < 2 or len(edges) > 2000:
        raise ValueError("高度范围异常，请手动填写地面 Z")
    counts, _ = np.histogram(z, bins=edges)
    i = int(np.argmax(counts))
    return round(float((edges[i] + edges[i + 1]) / 2), 3)


def keep_best(out: dict, records: np.ndarray, voxel: float, axes: tuple[str, ...]):
    if not len(records):
        return
    coords = np.column_stack([records[k] for k in axes])
    cells = np.floor(coords / voxel).astype(np.int32)
    sort_keys = [-records["opacity"]] + [cells[:, j] for j in range(len(axes) - 1, -1, -1)]
    order = np.lexsort(sort_keys)
    ordered = cells[order]
    first = np.r_[True, np.any(np.diff(ordered, axis=0) != 0, axis=1)]
    for i in order[first]:
        key = tuple(cells[i])
        old = out.get(key)
        if old is None or records["opacity"][i] > old["opacity"]:
            out[key] = records[i].copy()


def write_ply(path: Path, header: list[str], records: np.ndarray):
    lines = [f"element vertex {len(records)}\n" if line.startswith("element vertex ") else line
             for line in header]
    with path.open("wb") as stream:
        stream.write("".join(lines).encode("ascii"))
        records.tofile(stream)


def convert(source: Path, target: Path, *, original_name: str,
            min_opacity: float = .5, floor_z: float | None = None,
            min_height: float = .25, max_height: float = 1.5,
            voxel_size: float = .1) -> dict:
    if not (.05 <= min_opacity < 1 and 0 <= min_height < max_height <= 5
            and .05 <= voxel_size <= .5):
        raise ValueError("透明度、高度范围或体素尺寸超出允许范围")
    header, dtype, count, offset = read_header(source)
    records = np.memmap(source, mode="r", dtype=dtype, offset=offset, shape=(count,))
    logit = math.log(min_opacity / (1 - min_opacity))
    floor = estimate_floor(records, logit) if floor_z is None else float(floor_z)
    if not math.isfinite(floor):
        raise ValueError("地面 Z 必须是有限数值")
    preview: dict = {}
    obstacle: dict = {}
    visible_count = obstacle_count = 0
    for offset in range(0, count, 200_000):
        block = records[offset:offset + 200_000]
        finite = np.isfinite(block["x"]) & np.isfinite(block["y"]) & np.isfinite(block["z"])
        selected = np.asarray(block[finite & (block["opacity"] >= logit)])
        visible_count += len(selected)
        if not len(selected):
            continue
        keep_best(preview, selected, voxel_size, ("x", "y", "z"))
        height = selected["z"] - floor
        selected_obstacles = selected[(height >= min_height) & (height <= max_height)]
        obstacle_count += len(selected_obstacles)
        keep_best(obstacle, selected_obstacles, voxel_size, ("x", "y"))
        if len(preview) > 300_000 or len(obstacle) > 120_000:
            raise ValueError("场景体素点过多；请增大体素尺寸后重新导入")
    if len(preview) < 100 or len(obstacle) < 20:
        raise ValueError("可见点或障碍点太少；请检查地面 Z 和障碍高度范围")
    visible = np.array(list(preview.values()), dtype=dtype)
    obstacles = np.array(list(obstacle.values()), dtype=dtype)
    bounds = {key: [float(visible[key].min()), float(visible[key].max())]
              for key in ("x", "y", "z")}
    if max(bounds[k][1] - bounds[k][0] for k in ("x", "y")) > 80:
        raise ValueError("场景水平跨度超过 80 场景单位；请先分场景或裁剪后导入")
    projected = obstacles.copy()
    projected["z"] = -.85
    write_ply(target / "central_visible_voxel_0p1.ply", header, visible)
    write_ply(target / "projected_obstacle_voxel_0p1.ply", header, projected)
    metadata = {"original_filename": original_name, "source_gaussians": count,
                "visible_gaussians": visible_count, "obstacle_candidate_gaussians": obstacle_count,
                "preview_voxel_gaussians": len(visible), "projected_obstacle_gaussians": len(projected),
                "bounds": bounds, "floor_z": floor, "floor_estimated": floor_z is None,
                "min_opacity": min_opacity, "min_obstacle_height": min_height,
                "max_obstacle_height": max_height, "voxel_size": voxel_size,
                "projection_z": -.85,
                "warning": "按高度投影，不等于地面/障碍物语义识别；场景坐标未标定为米"}
    (target / "import_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    return metadata
