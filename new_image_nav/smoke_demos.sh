#!/bin/bash
set -eu
cd "$(dirname "$0")"
for preset in 'blank original' 'blank tags' 'blank icp' 'blank noicp' 'office original' 'office photo' 'office tags' 'office icp'; do
  bash demo.sh $preset --smoke
done
