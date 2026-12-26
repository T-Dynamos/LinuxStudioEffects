#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${LSE_REPO_URL:-https://github.com/T-Dynamos/LinuxStudioEffects.git}"
BRANCH="${LSE_BRANCH:-main}"
INSTALL_ROOT="${LSE_INSTALL_DIR:-/opt/lse}"
SRC_DIR="${INSTALL_ROOT}/src"

if [ "${EUID}" -ne 0 ]; then
    echo "[lse-install] ERROR: Run as superuser:" >&2
    echo "  curl -fsSL https://raw.githubusercontent.com/T-Dynamos/LinuxStudioEffects/main/install.sh | sudo bash" >&2
    exit 1
fi

missing=()
for cmd in git python3 uv curl; do
    command -v "${cmd}" >/dev/null 2>&1 || missing+=("${cmd}")
done
if [ "${#missing[@]}" -gt 0 ]; then
    echo "[lse-install] ERROR: Missing required package(s): ${missing[*]}" >&2
    echo "  - Arch Linux:    sudo pacman -S git python uv curl" >&2
    echo "  - Ubuntu/Debian: sudo apt install git python3 curl && curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    echo "  - Fedora:        sudo dnf install git python3 uv curl" >&2
    exit 1
fi

mkdir -p "${INSTALL_ROOT}"

if [ -d "${SRC_DIR}/.git" ]; then
    echo "[lse-install] Updating existing source checkout (${BRANCH}) at ${SRC_DIR}..."
    git -C "${SRC_DIR}" fetch --depth 1 origin "${BRANCH}"
    git -C "${SRC_DIR}" reset --hard "origin/${BRANCH}"
else
    echo "[lse-install] Cloning ${REPO_URL} (${BRANCH}) into ${SRC_DIR}..."
    rm -rf "${SRC_DIR}"
    git clone --depth 1 --branch "${BRANCH}" "${REPO_URL}" "${SRC_DIR}"
fi

exec python3 "${SRC_DIR}/install.py" --install-dir "${INSTALL_ROOT}" "$@"
