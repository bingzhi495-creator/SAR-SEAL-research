#!/usr/bin/env bash
# Run from Linux or WSL. Pass native Linux paths, including /mnt/e/... for Windows files.
set -euo pipefail

graph="$(cd "$(dirname "$0")" && pwd)/preprocess_reference.xml"
script_dir="$(cd "$(dirname "$0")" && pwd)"
gpt=""
scene=""
work=""
orbit=""
dem=""
workers=5
heap=11G
cache=3G
precise_product=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpt) gpt="$2"; shift 2 ;;
        --safe) scene="$2"; shift 2 ;;
        --work) work="$2"; shift 2 ;;
        --orbit-cache) orbit="$2"; shift 2 ;;
        --dem-cache) dem="$2"; shift 2 ;;
        --graph) graph="$(realpath -e "$2")"; shift 2 ;;
        --precise-product) precise_product="$(realpath -e "$2")"; shift 2 ;;
        --workers) workers="$2"; shift 2 ;;
        --heap) heap="$2"; shift 2 ;;
        --cache) cache="$2"; shift 2 ;;
        *) echo "Unknown option $1" >&2; exit 2 ;;
    esac
done
if [[ -z "$gpt" || -z "$scene" || -z "$work" || -z "$orbit" || -z "$dem" ]]; then
    echo "Usage: bash run_snap.sh --gpt GPT --safe SAFE_DIR --work OUTPUT_DIR --orbit-cache ORBITS_DIR --dem-cache DEM_DIR [--workers 5] [--heap 11G] [--cache 3G]" >&2
    exit 2
fi
[[ -d "$scene" ]] && scene="$scene/manifest.safe"
gpt="$(realpath -e "$gpt")"
scene="$(realpath -e "$scene")"
orbit="$(realpath -e "$orbit")"
dem="$(realpath -e "$dem")"
mkdir -p "$work"
work="$(realpath -e "$work")"
runtime="$work/snap_runtime"
aux="$runtime/.snap/auxdata"
mkdir -p "$aux"
link_cache() {
    local src="$1" dst="$2"
    if [[ -e "$dst" || -L "$dst" ]]; then
        [[ "$(realpath -e "$dst")" == "$src" ]] || { echo "Conflicting cache location $dst" >&2; exit 2; }
    else
        ln -s "$src" "$dst"
    fi
}
link_cache "$orbit" "$aux/Orbits"
link_cache "$dem" "$aux/dem"
opts=("-J-Duser.home=$runtime" "-J-Dsnap.userdir=$runtime/.snap" "-J-Xmx$heap" -q "$workers" -c "$cache")
if [[ -z "$precise_product" ]]; then
    precise_product="$work/precise.dim"
    "$gpt" "${opts[@]}" Apply-Orbit-File "-PorbitType=Sentinel Precise (Auto Download)" \
        -PpolyDegree=3 -PcontinueOnFail=false "-Ssource=$scene" -f BEAM-DIMAP -t "$precise_product" >"$work/precise.log" 2>&1
fi
python3 "$script_dir/verify_orbit.py" "$precise_product" "$orbit" --manifest "$scene" >"$work/precise_orbit_check.json"
"$gpt" "${opts[@]}" "$graph" "-Pscene=$precise_product" "-Poutput=$work/ground.dim" >"$work/gpt.log" 2>&1
test -s "$work/ground.dim"
test -s "$work/ground.data/Sigma0_VV.img"
test -s "$work/ground.data/Sigma0_VH.img"
python3 "$script_dir/verify_orbit.py" "$work/ground.dim" "$orbit" --manifest "$scene" >"$work/ground_orbit_check.json"
