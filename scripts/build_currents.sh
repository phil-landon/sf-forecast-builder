#!/usr/bin/env bash
# Builds one Copernicus Marine currents or waves forecast (forecast_builder/cmems.py)
# into out/<site>/, ready to publish as the site "<prefix>-<site>-maps":
# maps/ (index, coast.json and, for the global forecast, world files and
# band tiles) and coast/ (the coast squares). Nothing else goes in these
# sites: each forecast has its own.
#
#   scripts/build_currents.sh SITE [--quick]
#
# SITE is cmems-glo, cmems-nws, cmems-ibi or cmems-med (currents), or
# waves-nws, waves-bal or waves-med. --quick makes a
# few hours and one square, to check the tools work (pull requests).
# Env: SITE_PREFIX (to skip a run already online), RUN, MODELS, REBUILD:
# as for build_model.sh. Needs COPERNICUSMARINE_SERVICE_USERNAME and
# _PASSWORD. Prints built=true|false to $GITHUB_OUTPUT when set.
set -euo pipefail

site="$1"; quick="${2:-}"
case "$site" in
  cmems-glo) sample=(--band n50w005 --coast n50w002) ;;
  cmems-nws) sample=(--coast n50w002) ;;
  cmems-ibi) sample=(--coast n43w009) ;;
  cmems-med) sample=(--coast n43e005) ;;
  waves-nws) sample=(--coast n50w002) ;;
  waves-bal) sample=(--coast n60e024) ;;
  waves-med) sample=(--coast n43e005) ;;
  *) echo "unknown Copernicus forecast $site" >&2; exit 2 ;;
esac
out="out/$site"
say() { if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "$1" >> "$GITHUB_OUTPUT"; fi; }

if [ -n "${MODELS:-}" ] && [[ ",${MODELS// /}," != *",$site,"* ]]; then
  echo "$site: not in MODELS ($MODELS): nothing to do"
  say "built=false"; exit 0
fi
if [ -z "${COPERNICUSMARINE_SERVICE_USERNAME:-}" ] || [ -z "${COPERNICUSMARINE_SERVICE_PASSWORD:-}" ]; then
  echo "::warning::$site: no Copernicus Marine account set (see forecasts.yml): skipped"
  say "built=false"; exit 0
fi

run="${RUN:-}"
if [ -z "$run" ]; then
  run=$(python3 -c 'import sys; from forecast_builder import cmems; print(cmems.latest_run(key=sys.argv[1]).strftime("%Y-%m-%dT%H"))' "$site")
fi
run_iso="${run}:00:00Z"
echo "$site: forecast from $run_iso"

if [ -z "$quick" ] && [ -n "${SITE_PREFIX:-}" ] && [ -z "${RUN:-}" ] && [ -z "${REBUILD:-}" ]; then
  online=$(curl -fsS -A "forecast-builder/0.1" "https://${SITE_PREFIX}-${site}-maps.pages.dev/run.json" 2>/dev/null \
           | python3 -c 'import json,sys; print(json.load(sys.stdin).get("run",""))' 2>/dev/null || true)
  if [ "$online" = "$run_iso" ]; then
    echo "$site forecast $run_iso is already online: nothing to do"
    say "built=false"; exit 0
  fi
fi

rm -rf "$out"; mkdir -p "$out"
tmp=$(mktemp -d)
if [ -n "$quick" ]; then fine=(--hours 3 "${sample[@]}"); else fine=(--workers 6); fi
python3 -m forecast_builder "$tmp" --model "$site" --run "$run" --coast-base "../coast/" "${fine[@]}"
mv "$tmp/main" "$out/maps"
# A notice, so the check run's summary shows what was made.
python3 - "$site" "$out/maps" <<'PY'
import json, sys
site, maps = sys.argv[1], sys.argv[2]
i = json.load(open(maps + "/index.json"))
squares = len(json.load(open(maps + "/coast.json"))["squares"]) if i.get("coastFile") else 0
print("::notice::%s: %d coast squares, %d band tiles, %d world times, hours %s to %s (%d times), average coast square %.0f KB"
      % (site, squares, len(i["bandTiles"]), len(i["worldHours"]), i["hours"][0],
         i["hours"][-1], len(i["hours"]), i["averageBytes"].get("coast", 0) / 1024))
PY
if [ -d "$tmp/coast/coast" ]; then mv "$tmp/coast/coast" "$out/coast"; fi
rm -rf "$tmp"

cp packs/site/_headers "$out/"
# run.json goes in last: it says the whole site is from this run.
printf '{"model":"%s","run":"%s"}\n' "$site" "$run_iso" > "$out/run.json"
echo "$site: built forecast $run_iso into $out"
say "built=true"
