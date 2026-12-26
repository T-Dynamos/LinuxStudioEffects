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

for cmd in curl; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
        echo "[lse-install] ERROR: '${cmd}' is required." >&2
        exit 1
    fi
done

# Detect AMD NPU (/dev/accel/accel* + amdxdna)
has_npu=0
if compgen -G "/dev/accel/accel*" >/dev/null && [ -d /sys/module/amdxdna ]; then
    has_npu=1
fi

VARIANT="${LSE_VARIANT:-}"
PKG_FORMAT="${LSE_FORMAT:-auto}"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --npu) VARIANT="npu" ;;
        --no-npu) VARIANT="no_npu" ;;
        --format)
            shift
            PKG_FORMAT="${1:-auto}"
            ;;
        --format=*) PKG_FORMAT="${1#*=}" ;;
        *)
            echo "[lse-install] Unknown option: $1 (supported: --npu, --no-npu, --format auto|deb|rpm|arch|tar)" >&2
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
        echo "  1) npu     (AMD Ryzen AI NPU + GPU + CPU)"
        echo "  2) no_npu  (CPU + GPU only, smaller download)"
        printf "Selection [%s]: " "${default_choice}"
        read -r answer </dev/tty || answer=""
        answer="${answer:-${default_choice}}"
    else
        answer="${default_choice}"
    fi
    case "${answer}" in
        1|npu|NPU) VARIANT="npu" ;;
        2|no_npu|no-npu|cpu-gpu|cpu|gpu|CPU|GPU) VARIANT="no_npu" ;;
        *)
            echo "[lse-install] Invalid selection: ${answer}" >&2
            exit 1
            ;;
    esac
fi

if [ "${PKG_FORMAT}" = "auto" ]; then
    if command -v pacman >/dev/null 2>&1; then
        PKG_FORMAT="arch"
    elif command -v apt-get >/dev/null 2>&1 && command -v dpkg >/dev/null 2>&1; then
        PKG_FORMAT="deb"
    elif command -v dnf >/dev/null 2>&1 || command -v zypper >/dev/null 2>&1 || command -v rpm >/dev/null 2>&1; then
        PKG_FORMAT="rpm"
    else
        PKG_FORMAT="tar"
    fi
fi

# Resolve latest release version (without leading 'v') for native package filenames
VERSION="${LSE_VERSION:-}"
if [ -z "${VERSION}" ] && [ "${PKG_FORMAT}" != "tar" ]; then
    latest_url="$(curl -fsSL -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest" || true)"
    tag="${latest_url##*/}"
    if [ -n "${tag}" ] && [ "${tag}" != "latest" ]; then
        VERSION="${tag#v}"
    fi
fi

TMP_DIR="$(mktemp -d -t lse-install.XXXXXX)"
trap 'rm -rf "${TMP_DIR}"' EXIT

download_with_progress() {
    local url="$1"
    local dest="$2"
    local label="${3:-$(basename "${dest}")}"
    local bytes size_mb=""
    bytes="$(curl -fsSLI "${url}" 2>/dev/null | awk 'tolower($1)=="content-length:" {val=$2} END {gsub(/\r/,"",val); print val}' || true)"
    if [[ "${bytes}" =~ ^[0-9]+$ ]] && [ "${bytes}" -gt 0 ]; then
        size_mb="$(awk -v b="${bytes}" 'BEGIN {printf " (%.1f MB)", b / 1048576}')"
    fi
    echo "[lse-install] Downloading ${label}${size_mb}..."
    curl -fL --retry 2 -o "${dest}" "${url}"
}

install_tar_fallback() {
    for cmd in tar zstd sha256sum; do
        if ! command -v "${cmd}" >/dev/null 2>&1; then
            echo "[lse-install] ERROR: Missing required tool for tar.zst install: ${cmd}" >&2
            exit 1
        fi
    done

    local archive_name="lse-${VARIANT}-linux-x86_64.tar.zst"
    local archive_url="${BASE_URL}/${archive_name}"
    download_with_progress "${archive_url}" "${TMP_DIR}/${archive_name}" "${archive_name}"
    curl -fsSL --retry 2 -o "${TMP_DIR}/${archive_name}.sha256" "${archive_url}.sha256"

    echo "[lse-install] Verifying SHA-256 checksum..."
    local expected_sha actual_sha
    expected_sha="$(awk '{print $1}' "${TMP_DIR}/${archive_name}.sha256")"
    actual_sha="$(sha256sum "${TMP_DIR}/${archive_name}" | awk '{print $1}')"
    if [ "${expected_sha}" != "${actual_sha}" ]; then
        echo "[lse-install] ERROR: Checksum mismatch (got ${actual_sha}, expected ${expected_sha})" >&2
        exit 1
    fi

    echo "[lse-install] Unpacking into ${INSTALL_ROOT}..."
    mkdir -p "$(dirname "${INSTALL_ROOT}")" "${TMP_DIR}/extract"
    tar --zstd -xf "${TMP_DIR}/${archive_name}" -C "${TMP_DIR}/extract"
    if [ ! -d "${TMP_DIR}/extract/lse" ]; then
        echo "[lse-install] ERROR: Archive missing expected top-level 'lse/' directory" >&2
        exit 1
    fi

    rm -rf "${INSTALL_ROOT}"
    mv "${TMP_DIR}/extract/lse" "${INSTALL_ROOT}"
    chmod -R a+rX "${INSTALL_ROOT}"
    ln -sf "${INSTALL_ROOT}/bin/lse" "${LAUNCHER_PATH}"
}

installed_via="${PKG_FORMAT}"
case "${PKG_FORMAT}" in
    arch)
        pkg_file="linux-studio-effects-${VARIANT}-${VERSION}-1-x86_64.pkg.tar.zst"
        if [ -n "${VERSION}" ] && download_with_progress "${BASE_URL}/${pkg_file}" "${TMP_DIR}/${pkg_file}" "${pkg_file}"; then
            echo "[lse-install] Installing Arch package (${pkg_file})..."
            pacman -U --noconfirm --ask 4 --overwrite '/opt/lse/*' "${TMP_DIR}/${pkg_file}"
        else
            echo "[lse-install] Arch package unavailable; falling back to standalone .tar.zst..."
            installed_via="tar"
            install_tar_fallback
        fi
        ;;
    deb)
        pkg_file="linux-studio-effects-${VARIANT}_${VERSION}_amd64.deb"
        if [ -n "${VERSION}" ] && download_with_progress "${BASE_URL}/${pkg_file}" "${TMP_DIR}/${pkg_file}" "${pkg_file}"; then
            echo "[lse-install] Installing Debian/Ubuntu package (${pkg_file})..."
            apt-get install -y "${TMP_DIR}/${pkg_file}"
        else
            echo "[lse-install] .deb package unavailable; falling back to standalone .tar.zst..."
            installed_via="tar"
            install_tar_fallback
        fi
        ;;
    rpm)
        pkg_file="linux-studio-effects-${VARIANT}-${VERSION}-1.x86_64.rpm"
        if [ -n "${VERSION}" ] && download_with_progress "${BASE_URL}/${pkg_file}" "${TMP_DIR}/${pkg_file}" "${pkg_file}"; then
            echo "[lse-install] Installing RPM package (${pkg_file})..."
            if command -v dnf >/dev/null 2>&1; then
                dnf install -y "${TMP_DIR}/${pkg_file}"
            elif command -v zypper >/dev/null 2>&1; then
                zypper --non-interactive install --allow-unsigned-rpm "${TMP_DIR}/${pkg_file}"
            else
                rpm -Uvh --replacepkgs "${TMP_DIR}/${pkg_file}"
            fi
        else
            echo "[lse-install] .rpm package unavailable; falling back to standalone .tar.zst..."
            installed_via="tar"
            install_tar_fallback
        fi
        ;;
    tar)
        install_tar_fallback
        ;;
    *)
        echo "[lse-install] ERROR: Unsupported format '${PKG_FORMAT}' (use: auto, deb, rpm, arch, tar)" >&2
        exit 1
        ;;
esac

if [ "${VARIANT}" = "npu" ] && [ ! -f /etc/udev/rules.d/99-amdxdna.rules ]; then
    echo 'SUBSYSTEM=="accel", KERNEL=="accel*", GROUP="render", MODE="0660"' > /etc/udev/rules.d/99-amdxdna.rules
    if command -v udevadm >/dev/null 2>&1; then
        udevadm control --reload-rules || true
        udevadm trigger --subsystem-match=accel --action=add || true
    fi
    echo "[lse-install] Installed /etc/udev/rules.d/99-amdxdna.rules (add your user to 'render' group if needed)."
fi

echo ""
echo "[lse-install] Installed LinuxStudioEffects (${VARIANT}, via ${installed_via})"
echo "[lse-install] Run anytime with: lse"
