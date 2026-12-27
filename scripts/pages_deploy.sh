#!/usr/bin/env bash
# Publish a viewer folder (VIEWER, default $T/viewer: index.html, *.js, lib/, scenes/, scenes.json, site.json) to Cloudflare Pages.
# Needs in local.env: CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_TOKEN_FILE (API token with Pages edit), PAGES_PROJECT.
# PAGES_BRANCH: main (default) is the public site; any other name makes a preview at NAME.<project's domain> and leaves the public site as it is.
# STANDBY=1: publish to the public site and at once roll back to the version that was public before (the new one is public for a few seconds).
#   The new version can then be switched on by hand: dashboard, Workers & Pages, the project, Deployments, the version's menu, "Rollback to this
#   deployment" (it also goes forward to newer ones; previews cannot be chosen there).
# First time only: wrangler pages project create "$PAGES_PROJECT" --production-branch main --force
#   (--force = classic Pages; without it wrangler 4 delegates to Workers and fails for a plain asset folder).
# wrangler lives in $ENVD/tools/wrangler (npm install wrangler@4). Files must be <= 25 MB each.
set -euo pipefail
cd "$(dirname "$0")/.." && . ./env.sh
export CLOUDFLARE_API_TOKEN=$(tr -d ' \r\n' < "${CLOUDFLARE_TOKEN_FILE:?}") CLOUDFLARE_ACCOUNT_ID=${CLOUDFLARE_ACCOUNT_ID:?}
export WRANGLER_SEND_METRICS=false XDG_CONFIG_HOME=$ENVD/tools/wrangler/.config
V=${VIEWER:-$T/viewer}
[ -f "$V/site.json" ] || { [ -f "$SITE_DIR/viewer/site.json" ] && cp "$SITE_DIR/viewer/site.json" "$V/"; } || true   # title, about, scene names
big=$(find "$V" -type f -size +25M | head -1); [ -z "$big" ] || { echo "file over 25 MB: $big"; exit 1; }
api() { curl -sS -m 40 -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" "$@"; }
A="https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/pages/projects/${PAGES_PROJECT:?}"
live() { api "$A" | python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["canonical_deployment"]["id"])'; }      # the version that is public now
old=; rc=0
if [ "${STANDBY:-0}" = 1 ]; then [ "${PAGES_BRANCH:-main}" = main ] || { echo "STANDBY is for the public site (PAGES_BRANCH=main)"; exit 1; }; old=$(live); [ -n "$old" ]; echo "public before: ${old:0:8}"; fi
cd "$T"   # not a git repo: wrangler would otherwise attach the repo's commit info
"$ENVD/tools/wrangler/node_modules/.bin/wrangler" pages deploy "$V" --project-name "${PAGES_PROJECT:?}" --branch "${PAGES_BRANCH:-main}" \
  --commit-dirty=true --commit-message "${1:-viewer update}" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -v '^$' | tail -4 || rc=$?
if [ -n "$old" ]; then      # also after an error: the new version may be public already
  for i in 1 2 3 4 5 6; do
    now=$(live) || now=; if [ "$now" = "$old" ]; then [ -n "${new:-}" ] && break; sleep 2; continue; fi      # give a new version a moment to show up
    [ -n "$now" ] && { new=$now; api -X POST "$A/deployments/$old/rollback" | python3 -c 'import json,sys; d=json.load(sys.stdin); print("rolled back:", d["success"], d["errors"])' || true; }; sleep 2
  done
  now=$(live) || now=unknown; echo "public now: ${now:0:8}; ready to switch on: ${new:-none}"
  [ "$now" = "$old" ] || { echo "NOT ROLLED BACK: the public site is ${now:0:8}, it should be ${old:0:8}"; exit 1; }; [ -n "${new:-}" ] || { echo "no new version showed up"; exit 1; }
fi
exit $rc
