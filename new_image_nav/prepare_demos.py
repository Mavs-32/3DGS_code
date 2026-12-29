"""Prepare the textureless map and optional upstream baseline in ignored directories."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / '.runtime/go2_gs_image_nav'
PKG = Path(os.getenv('GO2_NAV_HOME', RUNTIME)).resolve()
REV = 'de36403babfbd822054317cc9193effebe21e821'


def prepare_original(repo):
    target = ROOT / 'initial_office/go2_gs_image_nav'
    if target.exists():
        print('Existing baseline left unchanged:', target)
        return

    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args])

    # Read only the needed source and checkpoint from the initial commit.
    listing = git('ls-tree', '-r', REV).decode().splitlines()
    with tempfile.TemporaryDirectory(dir=ROOT / '.runtime') as tmp:
        stage = Path(tmp) / 'go2_gs_image_nav'
        for row in listing:
            meta, name = row.split('\t', 1)
            path = Path(name)
            if not (name in {'config/baseline.json', 'assets/gsnav/policy.pt'} or
                    (path.suffix == '.py' and str(path.parent) in {'.', 'gsnav'})):
                continue
            dest = stage / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(git('cat-file', 'blob', meta.split()[2]))
        # Only the renderer needs the Metal compatibility patch.
        shutil.copyfile(PKG / 'rendering.py', stage / 'rendering.py')
        for name in ('go2_sim', 'scan', 'test2_corridor'):
            (stage / 'assets' / name).symlink_to(PKG / 'assets' / name, target_is_directory=True)
        stage.rename(target)
    print('Initial release:', REV)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--original', action='store_true', help='Also prepare original and photo modes')
    parser.add_argument('--repo', type=Path, default=RUNTIME, help='Local Git checkout of jmxaaa/Image_nav')
    args = parser.parse_args()
    if not (PKG / 'config/recommended_10_15.json').is_file():
        parser.error('Run bash setup.sh or set GO2_NAV_HOME first')
    sys.path[:0] = [str(PKG.parent), str(ROOT / 'blank_gs')]
    from scene_gs import HERE, PLY, write_map, gridmap
    if not PLY.exists():
        write_map()
    gridmap().save(HERE / 'navigation.npz')
    if args.original:
        (ROOT / '.runtime').mkdir(exist_ok=True)
        prepare_original(args.repo)
