#!/usr/bin/env bash
set -euo pipefail

# Package a staged standalone /opt/lse directory into .deb, .rpm, and Arch .pkg.tar.zst using nfpm.
# Usage: scripts/package_distros.sh <variant: cpu-gpu|npu> <version> <stage_lse_dir> <out_dir>

VARIANT="${1:?variant (cpu-gpu|npu) required}"
VERSION="${2:?version (e.g. 0.1.0) required}"
STAGE_LSE="${3:?stage lse directory required}"
OUT_DIR="${4:?output directory required}"

VERSION="${VERSION#v}"
STAGE_LSE="$(cd "${STAGE_LSE}" && pwd)"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

if ! command -v nfpm >/dev/null 2>&1; then
    echo "[pkg] ERROR: nfpm is required (https://nfpm.goreleaser.com/install/)." >&2
    exit 1
fi

CFG="$(mktemp -t lse-nfpm.XXXXXX.yaml)"
trap 'rm -f "${CFG}"' EXIT

OTHER_VARIANT="npu"
if [ "${VARIANT}" = "npu" ]; then
    OTHER_VARIANT="cpu-gpu"
fi

DESC="Real-time camera AI effects for Linux (${VARIANT} standalone bundle)"
cat > "${CFG}" <<EOF
name: "linux-studio-effects-${VARIANT}"
arch: "amd64"
platform: "linux"
version: "${VERSION}"
section: "video"
priority: "optional"
maintainer: "T-Dynamos <https://github.com/T-Dynamos/LinuxStudioEffects>"
description: "${DESC}"
homepage: "https://github.com/T-Dynamos/LinuxStudioEffects"
license: "MIT"
contents:
  - src: "${STAGE_LSE}"
    dst: "/opt/lse"
  - src: "/opt/lse/bin/lse"
    dst: "/usr/bin/lse"
    type: symlink
replaces:
  - linux-studio-effects-${OTHER_VARIANT}
conflicts:
  - linux-studio-effects-${OTHER_VARIANT}
EOF

for fmt in deb rpm archlinux; do
    echo "[pkg] Building ${fmt} package for linux-studio-effects-${VARIANT} ${VERSION}..."
    nfpm package --config "${CFG}" --packager "${fmt}" --target "${OUT_DIR}"
done

(
    cd "${OUT_DIR}"
    ls -lh linux-studio-effects-"${VARIANT}"*
)
