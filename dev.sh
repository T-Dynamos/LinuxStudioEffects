#!/usr/bin/env bash
set -euo pipefail

# Sync local src/linux_studio_effects into the installed /opt/lse venv for fast iteration.

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SRC_PKG="${REPO_DIR}/src/linux_studio_effects"
INSTALL_ROOT="${LSE_INSTALL_DIR:-/opt/lse}"

if [ "${EUID}" -ne 0 ]; then
    echo "[lse-dev] ERROR: Run as root: sudo ./dev.sh" >&2
    exit 1
fi

if [ ! -d "${INSTALL_ROOT}/.venv" ]; then
    echo "[lse-dev] ERROR: No venv found at ${INSTALL_ROOT}/.venv" >&2
    exit 1
fi

SITE_PKGS="$(echo "${INSTALL_ROOT}"/.venv/lib/python*/site-packages)"
DST_PKG="${SITE_PKGS}/linux_studio_effects"
if [ ! -d "${SITE_PKGS}" ]; then
    echo "[lse-dev] ERROR: Could not locate site-packages under ${INSTALL_ROOT}/.venv" >&2
    exit 1
fi

echo "[lse-dev] Syncing ${SRC_PKG} -> ${DST_PKG}..."
if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete --exclude '__pycache__' --exclude '*.pyc' "${SRC_PKG}/" "${DST_PKG}/"
else
    rm -rf "${DST_PKG}"
    cp -a "${SRC_PKG}" "${DST_PKG}"
    find "${DST_PKG}" -type d -name '__pycache__' -exec rm -rf {} +
fi

chmod -R a+rX "${DST_PKG}"
echo "[lse-dev] Done! Launch with: lse"
