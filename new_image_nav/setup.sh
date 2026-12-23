#!/usr/bin/env bash
# Prepare an isolated, pinned copy. Existing Image_nav checkouts are never edited.
set -euo pipefail
cd "$(dirname "$0")"
rev=94339fc5b44af32d741822023a1eb9bdb92a0ed0
pkg=.runtime/go2_gs_image_nav
if [[ -e "$pkg" ]]; then
  echo "Already present: $pkg. Use a fresh directory for a new install." >&2
  exit 1
fi
mkdir -p .runtime
work=$(mktemp -d .runtime/build.XXXXXXXX)
src=${IMAGE_NAV_SOURCE:-https://github.com/jmxaaa/Image_nav.git}
export GIT_LFS_SKIP_SMUDGE=1
git clone --filter=blob:none --no-checkout "$src" "$work/source"
git -C "$work/source" sparse-checkout set --no-cone '/*.py' '/gsnav/' '/config/' '/assets/go2_sim/' '/assets/test2_corridor/' '/assets/scan/test2_yup.ply' '/.gitattributes'
git -C "$work/source" checkout --detach "$rev"
git -C "$work/source" apply "$PWD/compat/runtime.patch"
cp compat/recommended_10_15.json "$work/source/config/"
cp compat/{replan,foci_worker}.py "$work/source/gsnav/"
mv "$work/source" "$pkg"
rmdir "$work"
echo "Ready: $pkg"
