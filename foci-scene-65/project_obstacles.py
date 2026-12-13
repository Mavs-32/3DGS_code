"""Project elevated Gaussian centers onto the robot's planning plane.

This deliberately conservative 2.5D obstacle footprint is for a demo. It
does not replace terrain classification or physical collision modelling.
"""
import argparse
from pathlib import Path
import numpy as np


def project(source: Path, target: Path, height: float):
    with source.open('rb') as f:
        header = []
        fields = []
        while True:
            line = f.readline()
            header.append(line)
            text = line.decode('ascii')
            if text.startswith('element vertex '):
                count = int(text.split()[-1])
            elif text.startswith('property float '):
                fields.append(text.split()[-1])
            elif text.strip() == 'end_header':
                offset = f.tell()
                break
    dtype = np.dtype([(field, '<f4') for field in fields])
    data = np.memmap(source, dtype=dtype, mode='r', offset=offset, shape=(count,))
    projected = np.array(data)
    projected['z'] = height
    with target.open('wb') as f:
        f.writelines(header)
        projected.tofile(f)
    print(source.name, count, '->', target)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('scene', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--z', type=float, default=-0.85)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for name in ('obstacle_full.ply', 'obstacle_voxel_0p1.ply'):
        project(a.scene / name, a.output / ('projected_' + name), a.z)
