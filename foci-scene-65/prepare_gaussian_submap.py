"""Prepare a bounded 3DGS PLY and a voxel representative set for FOCI."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--x', nargs=2, type=float, required=True, metavar=('MIN', 'MAX'))
    parser.add_argument('--y', nargs=2, type=float, required=True, metavar=('MIN', 'MAX'))
    parser.add_argument('--z', nargs=2, type=float, required=True, metavar=('MIN', 'MAX'))
    parser.add_argument('--min-opacity', type=float, default=.5)
    parser.add_argument('--voxel-size', type=float, default=.1)
    args = parser.parse_args()
    if any(lo >= hi for lo, hi in (args.x, args.y, args.z)):
        parser.error('Each coordinate interval must have MIN < MAX')
    if not 0 < args.min_opacity < 1 or args.voxel_size <= 0:
        parser.error('Opacity must be between 0 and 1; voxel size must be positive')

    with args.source.open('rb') as f:
        header = []
        fields = []
        unsupported = []
        while True:
            line = f.readline().decode('ascii')
            header.append(line)
            if line.startswith('element vertex '):
                vertex_count = int(line.split()[-1])
            elif line.startswith('element '):
                unsupported.append(line.strip())
            elif line.startswith('property float '):
                fields.append(line.split()[-1])
            elif line.startswith('property '):
                unsupported.append(line.strip())
            elif line.strip() == 'end_header':
                offset = f.tell()
                break
    if unsupported:
        parser.error(f'Only vertex records with float properties are supported: {unsupported}')
    required = {'x', 'y', 'z', 'opacity', 'scale_0', 'scale_1', 'scale_2',
                'rot_0', 'rot_1', 'rot_2', 'rot_3', 'f_dc_0', 'f_dc_1', 'f_dc_2'}
    if not required.issubset(fields):
        parser.error(f'Source lacks 3DGS fields: {sorted(required - set(fields))}')
    record_dtype = np.dtype([(field, '<f4') for field in fields])
    if args.source.stat().st_size != offset + vertex_count * record_dtype.itemsize:
        parser.error('File size does not match the expected binary vertex records')
    records = np.memmap(args.source, mode='r',
                        dtype=record_dtype,
                        offset=offset, shape=(vertex_count,))
    logit = np.log(args.min_opacity / (1 - args.min_opacity))
    mask = ((records['x'] >= args.x[0]) & (records['x'] <= args.x[1]) &
            (records['y'] >= args.y[0]) & (records['y'] <= args.y[1]) &
            (records['z'] >= args.z[0]) & (records['z'] <= args.z[1]) &
            (records['opacity'] >= logit))
    visible = np.array(records[mask])
    if not len(visible):
        parser.error('No Gaussians remain after filtering')
    xyz = np.column_stack([visible[k] for k in ('x', 'y', 'z')])
    cells = np.floor(xyz / args.voxel_size).astype(np.int32)
    order = np.lexsort((-visible['opacity'], cells[:, 2], cells[:, 1], cells[:, 0]))
    sorted_cells = cells[order]
    first = np.r_[True, np.any(np.diff(sorted_cells, axis=0) != 0, axis=1)]
    planning = visible[order[first]]

    def write_ply(path, data):
        lines = [f'element vertex {len(data)}\n' if line.startswith('element vertex ') else line
                 for line in header]
        with path.open('wb') as f:
            f.write(''.join(lines).encode('ascii'))
            data.tofile(f)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_ply(args.output_dir / 'central_visible_full.ply', visible)
    voxel_tag = str(args.voxel_size).replace('.', 'p')
    planning_name = f'central_visible_voxel_{voxel_tag}.ply'
    write_ply(args.output_dir / planning_name, planning)
    metadata = {
        'source_ply': str(args.source.resolve()),
        'source_gaussians': int(vertex_count),
        'bounds_scene_units': {'x': list(args.x), 'y': list(args.y), 'z': list(args.z)},
        'minimum_opacity': args.min_opacity,
        'visible_roi_gaussians': int(len(visible)),
        'planning_voxel_size_scene_units': args.voxel_size,
        'planning_gaussians': int(len(planning)),
        'planning_ply': planning_name,
        'note': 'Optimization subset only. Lower opacity and outside ROI are excluded; this is not a collision certificate.',
    }
    (args.output_dir / 'preprocess.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
