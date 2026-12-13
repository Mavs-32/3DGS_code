"""Rebuild a projected obstacle map while retaining the outer stone plinth."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--min-z', type=float, default=-0.8)
    parser.add_argument('--projection-z', type=float, default=-0.85)
    args = parser.parse_args()
    scene = args.scene_dir.resolve()
    output = (args.output_dir or scene).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = scene / 'central_visible_full.ply'
    config = json.loads((scene / 'preprocess.json').read_text())
    bounds = config['bounds_scene_units']
    if not bounds['z'][0] <= args.min_z < bounds['z'][1]:
        parser.error('min-z must be within the source scene height range')

    with tempfile.TemporaryDirectory(prefix='foci-obstacle-') as temp_dir:
        temp = Path(temp_dir)
        subprocess.run([
            sys.executable, str(scene / 'prepare_gaussian_submap.py'),
            '--source', str(source), '--output-dir', str(temp),
            '--x', *map(str, bounds['x']), '--y', *map(str, bounds['y']),
            '--z', str(args.min_z), str(bounds['z'][1]),
            '--min-opacity', str(config['minimum_opacity']),
            '--voxel-size', str(config['planning_voxel_size_scene_units']),
        ], check=True)
        mapping = {
            'central_visible_full.ply': 'obstacle_full.ply',
            'central_visible_voxel_0p1.ply': 'obstacle_voxel_0p1.ply',
        }
        for source_name, target_name in mapping.items():
            shutil.copy2(temp / source_name, output / target_name)
        built = json.loads((temp / 'preprocess.json').read_text())
        built.update({
            'source_archive': config.get('source_archive'),
            'obstacle_min_z': args.min_z,
            'projection_z': args.projection_z,
            'note': 'Height filter, not semantic ground or obstacle segmentation.',
        })
        (output / 'obstacle_preprocess.json').write_text(json.dumps(built, indent=2))

    subprocess.run([
        sys.executable, str(scene / 'project_obstacles.py'), str(output), str(output),
        '--z', str(args.projection_z),
    ], check=True)
    print('Rebuilt obstacle maps in', output)


if __name__ == '__main__':
    main()
