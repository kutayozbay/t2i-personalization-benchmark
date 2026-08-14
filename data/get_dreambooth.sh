#!/usr/bin/env bash
# Fetch the 30 original DreamBooth subjects and assemble the full 40-subject
# DreamBooth-Ext benchmark.
#
# The DreamBooth images belong to Google and are redistributed under their own
# terms, so they are NOT vendored in this repository -- this script pulls them
# from the official release instead. The 10 subjects we photographed ourselves
# are already in data/new_objects/ and are simply linked alongside them.
#
# Usage:
#   bash data/get_dreambooth.sh [target_dir]
#
# Default target_dir is data/subjects/, which is what the --dataset_dir
# examples in the README assume.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-${REPO_ROOT}/data/subjects}"
CACHE="${REPO_ROOT}/data/dreambooth/_download"

DREAMBOOTH_URL="https://github.com/google/dreambooth.git"

# The 30 subjects of the original DreamBooth release (9 live + 21 objects).
DREAMBOOTH_SUBJECTS=(
  backpack backpack_dog bear_plushie berry_bowl can candle cat cat2 clock
  colorful_sneaker dog dog2 dog3 dog5 dog6 dog7 dog8 duck_toy fancy_boot
  grey_sloth_plushie monster_toy pink_sunglasses poop_emoji rc_car red_cartoon
  robot_toy shiny_sneaker teapot vase wolf_plushie
)

command -v git >/dev/null 2>&1 || { echo "error: git is required" >&2; exit 1; }

if [[ -d "${CACHE}/.git" ]]; then
  echo "==> Updating cached DreamBooth clone at ${CACHE}"
  git -C "${CACHE}" pull --quiet --ff-only
else
  echo "==> Cloning DreamBooth from ${DREAMBOOTH_URL}"
  mkdir -p "$(dirname "${CACHE}")"
  git clone --quiet --depth 1 "${DREAMBOOTH_URL}" "${CACHE}"
fi

SOURCE="${CACHE}/dataset"
[[ -d "${SOURCE}" ]] || { echo "error: ${SOURCE} not found; the upstream layout may have changed" >&2; exit 1; }

echo "==> Assembling 40 subjects in ${TARGET}"
mkdir -p "${TARGET}"

missing=0
for subject in "${DREAMBOOTH_SUBJECTS[@]}"; do
  if [[ -d "${SOURCE}/${subject}" ]]; then
    rm -rf "${TARGET:?}/${subject}"
    cp -r "${SOURCE}/${subject}" "${TARGET}/${subject}"
  else
    echo "  warning: DreamBooth subject '${subject}' not found upstream" >&2
    missing=$((missing + 1))
  fi
done

for dir in "${REPO_ROOT}"/data/new_objects/*/; do
  subject="$(basename "${dir}")"
  rm -rf "${TARGET:?}/${subject}"
  cp -r "${dir}" "${TARGET}/${subject}"
done

count=$(find "${TARGET}" -mindepth 1 -maxdepth 1 -type d | wc -l)
echo "==> ${count} subjects in ${TARGET} (expected 40)"
[[ ${missing} -eq 0 ]] || echo "==> ${missing} DreamBooth subject(s) were missing upstream" >&2

cat <<EOF

Next:
  python scripts/run_metrics.py \\
      --generations_dir generations \\
      --dataset_dir ${TARGET} \\
      --output_csv results/metrics.csv
EOF
