#!/usr/bin/env bash
set -euo pipefail

REPO="${LSE_REPO:-T-Dynamos/LinuxStudioEffects}"
INSTALL_ROOT="${LSE_INSTALL_DIR:-/opt/lse}"
LAUNCHER_PATH="${LSE_LAUNCHER:-/usr/bin/lse}"
BASE_URL="${LSE_RELEASE_BASE_URL:-https://github.com/${REPO}/releases/latest/download}"

if [ "${EUID}" -ne 0 ]; then
    echo "[lse-install] ERROR: Run as superuser:" >&2
    echo "  curl -fsSL https://raw.githubusercontent.com/${REPO}/main/install.sh | sudo bash" >&2
    exit 1
fi

missing=()
for cmd in curl tar zstd sha256sum; do
    command -v "${cmd}" >/dev/null 2>&1 || missing+=("${cmd}")
done
if [ "${#missing[@]}" -gt 0 ]; then
    echo "[lse-install] ERROR: Missing required tool(s): ${missing[*]}" >&2
    echo "  - Arch Linux:    sudo pacman -S curl tar zstd coreutils" >&2
    echo "  - Ubuntu/Debian: sudo apt install curl tar zstd coreutils" >&2
    echo "  - Fedora:        sudo dnf install curl tar zstd coreutils" >&2
    exit 1
fi

# Detect AMD NPU (/dev/accel/accel* + amdxdna)
has_npu=0
if compgen -G "/dev/accel/accel*" >/dev/null && [ -d /sys/module/amdxdna ]; then
    has_npu=1
fi

VARIANT="${LSE_VARIANT:-}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --npu) VARIANT="npu" ;;
        --cpu-gpu) VARIANT="cpu-gpu" ;;
        *)
            echo "[lse-install] Unknown option: $1 (supported: --npu, --cpu-gpu)" >&2
            exit 1
            ;;
    esac
    shift
done

if [ -z "${VARIANT}" ]; then
    default_choice="2"
    detect_msg="no AMD NPU detected"
    if [ "${has_npu}" -eq 1 ]; then
        default_choice="1"
        detect_msg="AMD NPU detected"
    fi
    if [ -r /dev/tty ]; then
        echo ""
        echo "Choose LinuxStudioEffects bundle (${detect_msg}):"
        echo "  1) NPU + GPU + CPU  (AMD Ryzen AI NPU via XRT/MLIR-AIE)"
        echo "  2) CPU + GPU only   (smaller download, no NPU runtime)"
        printf "Selection [%s]: " "${default_choice}"
        read -r answer </dev/tty || answer=""
        answer="${answer:-${default_choice}}"
    else
        answer="${default_choice}"
    fi
    case "${answer}" in
        1|npu|NPU) VARIANT="npu" ;;
        2|cpu-gpu|cpu|gpu|CPU|GPU) VARIANT="cpu-gpu" ;;
        *)
            echo "[lse-install] Invalid selection: ${answer}" >&2
            exit 1
            ;;
    esac
fi

ARCHIVE_NAME="lse-${VARIANT}-linux-x86_64.tar.zst"
ARCHIVE_URL="${BASE_URL}/${ARCHIVE_NAME}"
SHA_URL="${ARCHIVE_URL}.sha256"

TMP_DIR="$(mktemp -d -t lse-install.XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[lse-install] Downloading ${ARCHIVE_NAME}..."
curl -fL --progress-bar --retry 2 -o "${TMP_DIR}/${ARCHIVE_NAME}" "${ARCHIVE_URL}"
curl -fsSL --retry 2 -o "${TMP_DIR}/${ARCHIVE_NAME}.sha256" "${SHA_URL}"

echo "[lse-install] Verifying SHA-256 checksum..."
EXPECTED_SHA="$(awk '{print $1}' "${TMP_DIR}/${ARCHIVE_NAME}.sha256")"
ACTUAL_SHA="$(sha256sum "${TMP_DIR}/${ARCHIVE_NAME}" | awk '{print $1}')"
if [ "${EXPECTED_SHA}" != "${ACTUAL_SHA}" ]; then
    echo "[lse-install] ERROR: Checksum mismatch (got ${ACTUAL_SHA}, expected ${EXPECTED_SHA})" >&2
    exit 1
fi

echo "[lse-install] Unpacking into ${INSTALL_ROOT}..."
PARENT_DIR="$(dirname "${INSTALL_ROOT}")"
mkdir -p "${PARENT_DIR}"
STAGE_DIR="${TMP_DIR}/extract"
mkdir -p "${STAGE_DIR}"
tar --zstd -xf "${TMP_DIR}/${ARCHIVE_NAME}" -C "${STAGE_DIR}"
if [ ! -d "${STAGE_DIR}/lse" ]; then
    echo "[lse-install] ERROR: Archive missing expected top-level 'lse/' directory" >&2
    exit 1
fi

rm -rf "${INSTALL_ROOT}"
mv "${STAGE_DIR}/lse" "${INSTALL_ROOT}"
chmod -R a+rX "${INSTALL_ROOT}"
ln -sf "${INSTALL_ROOT}/bin/lse" "${LAUNCHER_PATH}"

if [ "${VARIANT}" = "npu" ] && [ ! -f /etc/udev/rules.d/99-amdxdna.rules ]; then
    echo 'SUBSYSTEM=="accel", KERNEL=="accel*", GROUP="render", MODE="0660"' > /etc/udev/rules.d/99-amdxdna.rules
    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules || true
        udevadm trigger --subsystem-match=accel --action=add || true
    fi
    echo "[lse-install] Installed /etc/udev/rules.d/99-amdxdna.rules (add your user to 'render' group if needed)."
fi

echo ""
echo "[lse-install] Installed LinuxStudioEffects (${VARIANT}) to ${INSTALL_ROOT}"
echo "[lse-install] Launcher: ${LAUNCHER_PATH}"
echo "[lse-install] Run anytime with: lse"
