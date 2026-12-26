#!/usr/bin/env bash
# Builds every file for one model into out/<site>/, ready to publish as
# the site "<prefix>-<site>-maps" (ECMWF's coast squares:
# "<prefix>-ecmwf-coast").
#
# Every model's files are the common map files (python -m forecast_builder,
# see forecast_builder/models.py) in maps/: ECMWF world files and band
# tiles (from its 0.25 degree files); ECMWF coast squares (from its 0.1
# degree files, about 2 hours later, on their own site); GFS world files
# and band tiles; ICON-EU and AROME coast squares in coast/ on their own
# site. If they fail, nothing is published and the site keeps its last
# good run.
#
#   scripts/build_model.sh MODEL [--quick]
#
# MODEL is gfs, ecmwf, ecmwf-coast, ecmwf-weather, icon or arome. --quick makes a few hours and a
# couple of tiles, to check the tools work (pull requests).
# Env: SITE_PREFIX (to skip a run already online),
# RUN (a run to build instead of the newest), MODELS (comma list of models
# to build, such as "ecmwf"; empty = all), REBUILD (non-empty: build even
# if the newest run is already online, for example after a format change).
# Prints built=true|false to $GITHUB_OUTPUT when set.
set -euo pipefail

site="$1"; quick="${2:-}"
case "$site" in
  gfs) model=gfs ;; ecmwf) model=ecmwf ;; ecmwf-coast) model=ecmwf-coast ;;
  ecmwf-weather) model=ecmwf-weather ;;
  icon) model=icon-eu ;; arome) model=arome ;;
  *) echo "unknown model $site" >&2; exit 2 ;;
esac
# The published site's name.
if [ "$site" = ecmwf-coast ]; then site_name="ecmwf-coast"; else site_name="$site-maps"; fi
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
  online=$(curl -fsS -A "forecast-builder/0.1" "https://${SITE_PREFIX}-${site_name}.pages.dev/run.json" 2>/dev/null \
           | python3 -c 'import json,sys; print(json.load(sys.stdin).get("run",""))' 2>/dev/null || true)
  if [ "$online" = "$run_iso" ]; then
    echo "$model run $run_iso is already online: nothing to do"
    say "built=false"; exit 0
  fi
fi

rm -rf "$out"; mkdir -p "$out"

# Map files: ECMWF world files and band tiles, or its coast squares; GFS
# world files and band tiles; ICON-EU and AROME coast squares.
tmp=$(mktemp -d)
if [ -n "$quick" ]; then
  fine=(--hours 6 --band n50w005 --coast n50w002)
  [ "$model" = arome ] && fine=(--hours 3 --coast n50w002,n43e005)
else
  fine=(--workers 6)
fi
if python3 -m forecast_builder "$tmp" --model "$site" --run "$run" --coast-base "../coast/" "${fine[@]}"; then
  mv "$tmp/main" "$out/maps"
  if [ -d "$tmp/coast/coast" ]; then mv "$tmp/coast/coast" "$out/coast"; fi
  if [ "$model" = ecmwf ] && [ -n "${SITE_PREFIX:-}" ]; then
    # Older readers look for the ECMWF coast square list on this site:
    # keep a copy of the one on the coast site.
    curl -fsS -A "forecast-builder/0.1" -o "$out/maps/coast.json" \
      "https://${SITE_PREFIX}-ecmwf-coast.pages.dev/maps/coast.json" 2>/dev/null \
      || rm -f "$out/maps/coast.json"
  fi
else
  echo "$model map files failed" >&2; exit 1
fi
rm -rf "$tmp"

cp packs/site/_headers "$out/"
# run.json goes in last: it says the whole site is from this run.
printf '{"model":"%s","run":"%s"}\n' "$model" "$run_iso" > "$out/run.json"
echo "$model: built run $run_iso into $out"
say "built=true"
