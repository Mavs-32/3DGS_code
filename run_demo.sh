#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec Image_nav_mac/go2_gs_image_nav/.venv/bin/python foci-scene-65/interactive_demo.py "$@"
