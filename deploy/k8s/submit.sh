#!/usr/bin/env bash
# Render the linking Job for one stage and print it (default) or apply it (--apply).
# Usage: deploy/k8s/submit.sh <gen|sapbert|rerank> [--apply] [--corpora C1 C2 ...]
set -euo pipefail
stage="${1:?stage: gen | sapbert | rerank}"
case "$stage" in gen|sapbert|rerank) ;; *) echo "unknown stage $stage" >&2; exit 1;; esac
shift
apply=0; extra=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply) apply=1; shift;;
    --corpora) shift; extra="--corpora"; while [[ $# -gt 0 && "$1" != --* ]]; do extra="$extra $1"; shift; done;;
    *) echo "unknown argument $1" >&2; exit 1;;
  esac
done
manifest="$(sed -e "s/STAGE/${stage}/g" -e "s/LINKARGS/${extra}/" "$(dirname "$0")/job-linking.yaml")"
if [[ $apply == 1 ]]; then
  echo "$manifest" | kubectl apply -f -
else
  echo "$manifest"
fi
