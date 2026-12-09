#!/usr/bin/env bash
# Run Windows Blender headless from WSL on build_scene.py; paths may be WSL paths.
# Usage: blender.sh SCENE.json OUT.blend [build_scene.py options]
BLENDER="${BLENDER:-/mnt/c/Program Files/Blender Foundation/Blender 5.3/blender.exe}"
HERE="$(cd "$(dirname "$0")" && pwd)"
SCENE=$(wslpath -w "$(realpath "$1")"); BLEND=$(wslpath -w "$(realpath -m "$2")"); shift 2
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in --frames-dir|--video) ARGS+=("$1" "$(wslpath -w "$(realpath -m "$2")")"); shift 2;;
                 *) ARGS+=("$1"); shift;; esac
done
"$BLENDER" --background --factory-startup --python "$(wslpath -w "$HERE/build_scene.py")" \
    -- "$SCENE" "$BLEND" "${ARGS[@]}" 2>&1 | tr -d '\r'
