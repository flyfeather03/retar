#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH=$(readlink -f $(dirname $0))
REPO_ROOT=${SCRIPT_PATH}/..
ASSET_ROOT=${REPO_ROOT}/third_party/so_arm101
UPSTREAM_COMMIT=7629d2ad9853d10fb903093a33ef6114099d97e5
UPSTREAM_ROOT=https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/${UPSTREAM_COMMIT}

mkdir -p "${ASSET_ROOT}/assets"
curl -L --fail --silent --show-error \
  "${UPSTREAM_ROOT}/Simulation/SO101/so101_new_calib.urdf" \
  -o "${ASSET_ROOT}/so101_new_calib.urdf"
curl -L --fail --silent --show-error \
  "${UPSTREAM_ROOT}/LICENSE" \
  -o "${ASSET_ROOT}/LICENSE"

for asset in \
  base_motor_holder_so101_v1.stl \
  base_so101_v2.stl \
  motor_holder_so101_base_v1.stl \
  motor_holder_so101_wrist_v1.stl \
  moving_jaw_so101_v1.stl \
  rotation_pitch_so101_v1.stl \
  sts3215_03a_no_horn_v1.stl \
  sts3215_03a_v1.stl \
  under_arm_so101_v1.stl \
  upper_arm_so101_v1.stl \
  waveshare_mounting_plate_so101_v2.stl \
  wrist_roll_follower_so101_v1.stl \
  wrist_roll_pitch_so101_v2.stl
do
  curl -L --fail --silent --show-error \
    "${UPSTREAM_ROOT}/Simulation/SO101/assets/${asset}" \
    -o "${ASSET_ROOT}/assets/${asset}"
done

echo "SO-ARM101 assets installed in ${ASSET_ROOT}"
