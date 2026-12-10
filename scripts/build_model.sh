#!/usr/bin/env bash
# Builds every file for one model into out/<site>/ (and out/ecmwf-coast/
# for ECMWF's coast squares), ready to publish as the site
# "<prefix>-<site>-maps" (coast: "<prefix>-ecmwf-coast").
#
# Every model also gets the common map files (python -m forecast_builder,
# see forecast_builder/models.py) in maps/: GFS world files and band
# tiles; ICON-EU and AROME coast squares in coast/ on their own site.
#
#   scripts/build_model.sh MODEL [--quick]
#
# MODEL is gfs, ecmwf, icon or arome. --quick makes a few hours and a
# couple of tiles, to check the tools work (pull requests).
# Env: SITE_PREFIX (to skip a run already online), AREAS (default solent),
# RUN (a run to build instead of the newest), MODELS (comma list of models
# to build, such as "ecmwf"; empty = all), REBUILD (non-empty: build even
# if the newest run is already online, for example after a format change).
# Prints built=true|false to $GITHUB_OUTPUT when set.
set -euo pipefail

site="$1"; quick="${2:-}"
case "$site" in
  gfs) model=gfs ;; ecmwf) model=ecmwf ;; icon) model=icon-eu ;; arome) model=arome ;;
  *) echo "unknown model $site" >&2; exit 2 ;;
esac
areas="${AREAS:-solent}"
# ICON-EU: the packs, tiles and map files share one download of each field.
if [ "$model" = icon-eu ]; then export ICON_EU_CACHE="${ICON_EU_CACHE:-$(mktemp -d)}"; fi
out="out/$site"
say() { if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "$1" >> "$GITHUB_OUTPUT"; fi; }

if [ -n "${MODELS:-}" ] && [[ ",${MODELS// /}," != *",$site,"* ]]; then
  echo "$site: not in MODELS ($MODELS): nothing to do"
  say "built=false"; exit 0
fi

run="${RUN:-}"
if [ -z "$run" ]; then run=$(python3 packs/latest_run.py "$model"); fi
run_iso="${run}:00:00Z"
echo "$model: newest run $run_iso"

if [ -z "$quick" ] && [ -n "${SITE_PREFIX:-}" ] && [ -z "${RUN:-}" ] && [ -z "${REBUILD:-}" ]; then
  online=$(curl -fsS -A "forecast-builder/0.1" "https://${SITE_PREFIX}-${site}-maps.pages.dev/run.json" 2>/dev/null \
           | python3 -c 'import json,sys; print(json.load(sys.stdin).get("run",""))' 2>/dev/null || true)
  if [ "$online" = "$run_iso" ]; then
    echo "$model run $run_iso is already online: nothing to do"
    say "built=false"; exit 0
  fi
fi

rm -rf "$out"; mkdir -p "$out"

# Regional packs
pack_hours=120; [ "$model" = arome ] && pack_hours=48
[ -n "$quick" ] && pack_hours=12 && [ "$model" = arome ] && pack_hours=6
for area in ${areas//,/ }; do
  mkdir -p "$out/packs/$area"
  python3 packs/build_forecast_pack.py "$out/packs/$area/$model.sfwx" \
    --area "$area" --model "$model" --run "$run" --hours "$pack_hours"
done

# 0.25 degree (and ICON-EU European) tiles
if [ "$model" != arome ]; then
  if [ -n "$quick" ]; then tiles=(--hours 12 --only n50w005,n45w010); else tiles=(); fi
  python3 packs/build_world_tiles.py "$out/tiles" --model "$model" --run "$run" "${tiles[@]}"
fi

# Map files: ECMWF 0.1 degree world files, band tiles and coast squares;
# GFS world files and band tiles; ICON-EU and AROME coast squares.
tmp=$(mktemp -d)
if [ -n "$quick" ]; then
  fine=(--hours 6 --band n50w005 --coast n50w002)
  [ "$model" = arome ] && fine=(--hours 3 --coast n50w002,n43e005)
else
  fine=(--workers 6)
fi
coast_base="../coast/"
if [ "$model" = ecmwf ] && [ -n "${SITE_PREFIX:-}" ]; then
  coast_base="https://${SITE_PREFIX}-ecmwf-coast.pages.dev/coast/"
fi
if python3 -m forecast_builder "$tmp" --model "$site" --run "$run" --coast-base "$coast_base" "${fine[@]}"; then
  mv "$tmp/main" "$out/maps"
  if [ "$model" = ecmwf ]; then
    rm -rf out/ecmwf-coast; mkdir -p out/ecmwf-coast
    mv "$tmp/coast/coast" out/ecmwf-coast/coast
    cp packs/site/_headers out/ecmwf-coast/
    printf '{"model":"ecmwf","run":"%s"}\n' "$run_iso" > out/ecmwf-coast/run.json
  elif [ -d "$tmp/coast/coast" ]; then
    mv "$tmp/coast/coast" "$out/coast"
  fi
elif [ "$model" = ecmwf ]; then
  echo "ECMWF map files failed" >&2; exit 1
else
  # The other models' map files are new and no app relies on them yet:
  # publish the packs and tiles without them rather than keep the old run.
  echo "::warning::$model map files failed; publishing packs and tiles without them"
fi
rm -rf "$tmp"

cp packs/site/_headers "$out/"
# run.json goes in last: it says the whole site is from this run.
printf '{"model":"%s","run":"%s"}\n' "$model" "$run_iso" > "$out/run.json"
echo "$model: built run $run_iso into $out"
say "built=true"
