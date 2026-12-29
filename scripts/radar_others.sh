#!/bin/sh
# Prints how many other runs of the Rain radar workflow are waiting or running.
# Needs GH_TOKEN, GITHUB_REPOSITORY and GITHUB_RUN_ID, as Actions sets them.
set -e
n=0
for status in waiting queued pending requested in_progress; do
  ids=$(gh api "repos/$GITHUB_REPOSITORY/actions/workflows/radar.yml/runs?branch=main&status=$status&per_page=50" \
    --jq '.workflow_runs[].id')
  for id in $ids; do
    if [ "$id" != "$GITHUB_RUN_ID" ]; then n=$((n + 1)); fi
  done
done
echo "$n"
