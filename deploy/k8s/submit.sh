#!/usr/bin/env bash
# Render the linking Job for one stage and print it (default) or apply it (--apply).
# Usage: deploy/k8s/submit.sh <gen|sapbert|rerank|llm-detect|llm-detect-passages|encoders|biolord|coder|detectors|detectors2|vaner2> [--apply] [--corpora C1 C2 ...]
#   encoders = GLiNER then KRISSBERT in one job (job-encoder.yaml); biolord / coder = BioLORD-2023 / CODER++ name search (job-encoder.yaml); detectors = HunFlair2 + OpenBioNER
#   (job-detectors.yaml); detectors2 = GLiNER large, scispaCy, AIONER (job-detectors2.yaml); vaner2 = VANER2 (job-vaner2.yaml); --corpora applies to LLM stages only
set -euo pipefail
stage="${1:?stage: gen | sapbert | rerank | llm-detect | llm-detect-passages | encoders | biolord | coder | detectors | detectors2 | vaner2}"
case "$stage" in gen|sapbert|rerank|llm-detect|llm-detect-passages|encoders|biolord|coder|detectors|detectors2|vaner2) ;; *) echo "unknown stage $stage" >&2; exit 1;; esac
shift
apply=0; extra=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply) apply=1; shift;;
    --corpora) shift; extra="--corpora"; while [[ $# -gt 0 && "$1" != --* ]]; do extra="$extra $1"; shift; done;;
    *) echo "unknown argument $1" >&2; exit 1;;
  esac
done
if [[ $stage == detectors || $stage == detectors2 || $stage == vaner2 ]]; then
  manifest="$(cat "$(dirname "$0")/job-$stage.yaml")"
elif [[ $stage == biolord || $stage == coder ]]; then
  manifest="$(sed -e "s/STAGES/$stage/" -e "s/annotagent-link-encoders/annotagent-link-$stage/" \
    -e "s/stage: encoders/stage: $stage/g" "$(dirname "$0")/job-encoder.yaml")"
elif [[ $stage == encoders ]]; then
  manifest="$(sed -e "s/STAGES/gliner krissbert/" "$(dirname "$0")/job-encoder.yaml")"
else
  manifest="$(sed -e "s/STAGE/${stage}/g" -e "s/LINKARGS/${extra}/" "$(dirname "$0")/job-linking.yaml")"
fi
if [[ $apply == 1 ]]; then
  echo "$manifest" | kubectl apply -f -
else
  echo "$manifest"
fi
