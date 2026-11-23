#!/usr/bin/env bash
# Render the linking Job for one stage and print it (default) or apply it (--apply).
# Usage: deploy/k8s/submit.sh <gen|sapbert|rerank> [--apply]
set -euo pipefail
stage="${1:?stage: gen | sapbert | rerank}"
case "$stage" in gen|sapbert|rerank) ;; *) echo "unknown stage $stage" >&2; exit 1;; esac
manifest="$(sed "s/STAGE/${stage}/g" "$(dirname "$0")/job-linking.yaml")"
if [[ "${2:-}" == "--apply" ]]; then
  echo "$manifest" | kubectl apply -f -
else
  echo "$manifest"
fi
