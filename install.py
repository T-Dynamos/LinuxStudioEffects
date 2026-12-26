#!/usr/bin/env python3
"""System installer for LinuxStudioEffects (/opt/lse + /usr/bin/lse)."""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
import pathlib
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEFAULT_PYTHON_VERSION = "3.12"
SUPPORTED_PY_MINORS = (12, 13, 14)
DEFAULT_INSTALL_ROOT = pathlib.Path("/opt/lse")
DEFAULT_LAUNCHER_PATH = pathlib.Path("/usr/bin/lse")
MLIR_AIE_LATEST_WHEELS = "https://github.com/Xilinx/mlir-aie/releases/expanded_assets/latest-wheels-5"
MLIR_AIE_RELEASE_URL = "https://github.com/Xilinx/mlir-aie/releases"
MLIR_AIE_RAW_URL = "https://raw.githubusercontent.com/Xilinx/mlir-aie"
LLVM_AIE_NIGHTLY = "https://github.com/Xilinx/llvm-aie/releases/expanded_assets/nightly"
XRT_BUNDLE_DEFAULT = (
    "https://github.com/T-Dynamos/LinuxStudioEffects/releases/latest/download/"
    "ryzen-ai-xrt-npu1-linux-x86_64.tar"
)
XRT_BUNDLE_NAME = "ryzen-ai-xrt-npu1-linux-x86_64"

ACTIVATE_MARKER_START = "# >>> ironenv-npu >>>"
ACTIVATE_MARKER_END = "# <<< ironenv-npu <<<"


@dataclass
class PreflightResult:
    """Validated host capabilities discovered before modifying disk."""

    accel_nodes: list[str]
    vbnv: str
    fw_version: str
    npu2: int
    python_spec: str
    use_uv: bool
    npu_available: bool = False
    video_nodes: list[str] = field(default_factory=list)
    v4l2loopback_available: bool = False
    v4l2loopback_loaded: bool = False


def log(msg: str) -> None:
    print(f"[ironenv] {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"[ironenv] WARNING: {msg}", file=sys.stderr, flush=True)


def die(msg: str) -> None:
    print(f"[ironenv] ERROR: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(1)


def run(
    cmd: list[str],
    *,
    cwd: pathlib.Path | None = None,
    env: dict[str, str] | None = None,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess and raise cleanly on failure."""
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
    )


def fetch_bytes(url: str, timeout: int = 20) -> bytes:
    """Download a URL with a standard User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": "ironenv-setup/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_to_file(url: str, dest: pathlib.Path, timeout: int = 45) -> None:
    """Stream a URL to a local file, preferring curl with retries if available."""
    if shutil.which("curl"):
        run(
            [
                "curl",
                "-fL",
                "--connect-timeout",
                "15",
                "--max-time",
                str(timeout),
                "--retry",
                "2",
                "-o",
                str(dest),
                url,
            ]
        )
        return
    req = urllib.request.Request(url, headers={"User-Agent": "ironenv-setup/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def read_sysfs_attr(device_dir: pathlib.Path, name: str) -> str:
    """Return stripped sysfs attribute content or empty string if missing."""
    path = device_dir / name
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def find_compatible_python(preferred: str = DEFAULT_PYTHON_VERSION) -> str | None:
    """Locate a compatible CPython interpreter matching the project's venv version."""
    for name in (f"python{preferred}", *(f"python3.{m}" for m in SUPPORTED_PY_MINORS)):
        found = shutil.which(name)
        if not found:
            continue
        try:
            out = subprocess.check_output(
                [found, "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
                text=True,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            continue
        if out == preferred:
            return found
    return None


def require_superuser(*, check_only: bool) -> None:
    """Ensure system-wide installation into /opt/lse and /usr/bin/lse runs as root."""
    if not check_only and os.geteuid() != 0:
        die(
            "install.py installs into /opt/lse/ and /usr/bin/lse and must be run as superuser.\n"
            "  Run: sudo python3 install.py"
        )


def preflight_checks(*, test_only: bool, check_only: bool = False, python_version: str = DEFAULT_PYTHON_VERSION) -> PreflightResult:
    """Detect NPU device nodes, kernel driver, permissions, and required host packages."""
    print("[preflight] Checking host OS, required packages, NPU device, and permissions...")

    if platform.system() != "Linux" or platform.machine() != "x86_64":
        die(f"Unsupported platform: {platform.system()} {platform.machine()} (requires Linux x86_64)")
    print(f"  [OK]   Platform: {platform.system()} {platform.machine()} (kernel {platform.release()})")

    missing_pkgs: list[str] = []
    if shutil.which("python3") is None:
        missing_pkgs.append("python3")
    if shutil.which("uv") is None:
        missing_pkgs.append("uv")
    if shutil.which("curl") is None:
        missing_pkgs.append("curl")
    if missing_pkgs:
        print(f"  [FAIL] Missing required host package(s): {', '.join(missing_pkgs)}")
        die(
            f"Install missing required package(s) first: {', '.join(missing_pkgs)}\n"
            "  - Arch Linux:     sudo pacman -S python uv curl\n"
            "  - Ubuntu/Debian:  sudo apt install python3 curl && curl -LsSf https://astral.sh/uv/install.sh | sh\n"
            "  - Fedora:         sudo dnf install python3 uv curl"
        )
    print("  [OK]   Required packages: python3, uv, curl")

    use_uv = True
    py_bin = find_compatible_python(python_version)
    if py_bin:
        python_spec = py_bin
        py_ver = subprocess.check_output([py_bin, "-c", "import sys; print(sys.version.split()[0])"], text=True).strip()
        print(f"  [OK]   Python: {py_ver} at {py_bin} (uv available)")
    else:
        python_spec = python_version
        print(f"  [OK]   Python: uv will provision CPython {python_version} for the project venv")

    nodes = sorted(glob.glob("/dev/accel/accel*"))
    driver_bound = pathlib.Path("/sys/module/amdxdna").exists()
    vbnv = ""
    fw_version = ""
    for sys_dev in sorted(glob.glob("/sys/class/accel/accel*/device")):
        p = pathlib.Path(sys_dev)
        drv = p / "driver"
        if drv.is_symlink() and drv.resolve().name == "amdxdna":
            driver_bound = True
        vbnv = vbnv or read_sysfs_attr(p, "vbnv")
        fw_version = fw_version or read_sysfs_attr(p, "fw_version")

    rw_nodes = [n for n in nodes if os.access(n, os.R_OK | os.W_OK)]
    npu_available = bool(nodes and driver_bound)
    if npu_available:
        print(f"  [OK]   NPU device: {', '.join(rw_nodes or nodes)}")
        print(
            "  [OK]   Kernel driver: amdxdna bound"
            + (f", model={vbnv}" if vbnv else "")
            + (f", firmware={fw_version}" if fw_version else "")
        )
        if not rw_nodes and not check_only:
            warn(
                f"{nodes[0]} is not read/write; install.py will ensure /etc/udev/rules.d/99-amdxdna.rules "
                "and you should add your user to the 'render' group."
            )
    else:
        print("  [INFO] NPU not detected (no /dev/accel/accel* with amdxdna) -> CPU/GPU-only install")

    npu2 = 1 if re.search(r"RyzenAI-npu[456]", vbnv) else 0

    # Check V4L2 camera devices and v4l2loopback availability
    video_nodes = sorted(glob.glob("/dev/video*"))
    if video_nodes:
        print(f"  [OK]   V4L2 devices: {', '.join(video_nodes)}")
    else:
        print("  [WARN] No /dev/video* devices found (connect a webcam for live streaming)")

    v4l2loopback_loaded = pathlib.Path("/sys/module/v4l2loopback").exists()
    modinfo = shutil.which("modinfo")
    v4l2loopback_available = v4l2loopback_loaded or (
        modinfo is not None
        and subprocess.run([modinfo, "v4l2loopback"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode == 0
    )
    if v4l2loopback_loaded:
        print("  [OK]   v4l2loopback: kernel module loaded")
    elif v4l2loopback_available:
        print("  [INFO] v4l2loopback: available (not loaded yet; install.py will configure it)")
    else:
        print("  [WARN] v4l2loopback: module not found (install v4l2loopback-dkms for virtual camera output)")

    udev_v4l2 = pathlib.Path("/etc/udev/rules.d/99-v4l2loopback.rules").is_file()
    if udev_v4l2:
        print("  [OK]   udev: 99-v4l2loopback.rules present")
    else:
        print("  [INFO] udev: 99-v4l2loopback.rules not found")

    if npu_available:
        udev_npu = pathlib.Path("/etc/udev/rules.d/99-amdxdna.rules").is_file()
        if udev_npu:
            print("  [OK]   udev: 99-amdxdna.rules present")
        else:
            print("  [INFO] udev: 99-amdxdna.rules not found")

    return PreflightResult(
        accel_nodes=rw_nodes or nodes,
        vbnv=vbnv,
        fw_version=fw_version,
        npu2=npu2,
        python_spec=python_spec,
        use_uv=use_uv,
        npu_available=npu_available,
        video_nodes=video_nodes,
        v4l2loopback_available=v4l2loopback_available,
        v4l2loopback_loaded=v4l2loopback_loaded,
    )


def create_or_reuse_venv(venv_dir: pathlib.Path, preflight: PreflightResult, *, recreate: bool) -> None:
    """Create an isolated virtualenv inside venv_dir without system site-packages."""
    if recreate and venv_dir.exists():
        log(f"Removing existing {venv_dir} (--recreate)")
        shutil.rmtree(venv_dir)

    venv_python = venv_dir / "bin" / "python"
    if venv_python.exists():
        log(f"Reusing existing virtualenv at {venv_dir}")
        return

    log(f"Creating isolated virtualenv at {venv_dir}")
    if preflight.use_uv:
        run(["uv", "venv", "--seed", "--python", preflight.python_spec, str(venv_dir)])
    else:
        run([preflight.python_spec, "-m", "venv", str(venv_dir)])


def pip_install(venv_dir: pathlib.Path, preflight: PreflightResult, args: list[str]) -> None:
    """Install Python packages into venv_dir using uv if available, else pip."""
    venv_py = str(venv_dir / "bin" / "python")
    if preflight.use_uv:
        run(["uv", "pip", "install", "--python", venv_py, *args])
    else:
        run([venv_py, "-m", "pip", "install", *args])


def resolve_latest_mlir_aie_release_tag() -> str:
    """Resolve the latest GitHub release tag for Xilinx/mlir-aie without hitting API rate limits."""
    req = urllib.request.Request(
        f"{MLIR_AIE_RELEASE_URL}/latest",
        headers={"User-Agent": "ironenv-setup/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
    tag = final_url.rstrip("/").rsplit("/", 1)[-1]
    if not tag or tag == "releases":
        die(f"Could not resolve latest mlir-aie release tag from {final_url}")
    return tag


def install_python_toolchain(
    venv_dir: pathlib.Path,
    preflight: PreflightResult,
    *,
    channel: str,
    repo_dir: pathlib.Path,
) -> None:
    """Install core Python/UI packages, optional NPU toolchain, and linux-studio-effects."""
    core_pkgs = ["-U", "pip", "numpy>=2.0,<3.0", "av>=14", "textual", "kivy", "ncnn"]
    if preflight.npu_available:
        core_pkgs.extend(["ml_dtypes>=0.6.0", "cloudpickle"])
    log("Installing Python runtime and UI dependencies...")
    pip_install(venv_dir, preflight, core_pkgs)

    if preflight.npu_available:
        log("NPU detected: installing mlir_aie and llvm-aie...")
        if channel == "latest":
            pip_install(venv_dir, preflight, ["-U", "--pre", "mlir_aie", "-f", MLIR_AIE_LATEST_WHEELS])
            pip_install(venv_dir, preflight, ["-U", "--pre", "llvm-aie", "-f", LLVM_AIE_NIGHTLY])
        else:
            target_ref = resolve_latest_mlir_aie_release_tag()
            ver = target_ref.lstrip("v")
            pip_install(
                venv_dir,
                preflight,
                ["-U", f"mlir_aie=={ver}", "-f", f"{MLIR_AIE_RELEASE_URL}/expanded_assets/{target_ref}"],
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                req_path = pathlib.Path(tmpdir) / "peano-requirements.txt"
                fetch_to_file(f"{MLIR_AIE_RAW_URL}/{target_ref}/utils/peano-requirements.txt", req_path, timeout=30)
                pip_install(venv_dir, preflight, ["-U", "-r", str(req_path)])
    else:
        log("No NPU detected: skipping mlir_aie and llvm-aie.")

    log(f"Installing linux-studio-effects from {repo_dir}...")
    pip_install(venv_dir, preflight, ["-U", "--no-deps", str(repo_dir)])


def sha256_file(path: pathlib.Path) -> str:
    """Hash a large runtime archive without reading it all into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_sha256(path: pathlib.Path) -> str | None:
    """Read the first SHA-256 token from a conventional .sha256 sidecar."""
    sidecar = pathlib.Path(f"{path}.sha256")
    if not sidecar.is_file():
        return None
    parts = sidecar.read_text(encoding="utf-8").strip().split()
    return parts[0].lower() if parts else None


def is_xrt_runtime_ready(venv_dir: pathlib.Path) -> bool:
    """Return True if an already-installed standalone XRT runtime looks complete."""
    xrt_dir = venv_dir / "xrt"
    required = (
        xrt_dir / "setup.sh",
        xrt_dir / "bin" / "xclbinutil",
        xrt_dir / "bin" / "xrt-smi",
        xrt_dir / "lib" / "libxrt_core.so",
        xrt_dir / "lib" / "libxrt_driver_xdna.so.2",
    )
    return all(p.exists() for p in required) and bool(list((xrt_dir / "python").glob("pyxrt*.so")))


def install_xrt_runtime(venv_dir: pathlib.Path, bundle_source: str | pathlib.Path, *, force: bool = False) -> pathlib.Path:
    """Verify and unpack the standalone XRT + AMD XDNA bundle into the venv."""
    source_text = str(bundle_source)
    is_url = source_text.startswith(("https://", "http://"))
    xrt_dir = venv_dir / "xrt"

    if not force and is_xrt_runtime_ready(venv_dir):
        log(f"Reusing existing standalone XRT runtime at {xrt_dir} (pass --force-xrt to reinstall)")
        return xrt_dir

    with tempfile.TemporaryDirectory() as temporary:
        temp_dir = pathlib.Path(temporary)
        if is_url:
            archive = temp_dir / f"{XRT_BUNDLE_NAME}.tar"
            log(f"Downloading standalone XRT bundle from {source_text}")
            fetch_to_file(source_text, archive, timeout=180)
            try:
                sidecar = fetch_bytes(f"{source_text}.sha256", timeout=30).decode("utf-8", errors="replace")
                expected_sha = sidecar.strip().split()[0].lower()
            except (urllib.error.URLError, OSError, IndexError):
                die("XRT bundle URL must have a matching .sha256 sidecar")
        else:
            archive = pathlib.Path(source_text).expanduser().resolve()
            if not archive.is_file():
                die(
                    f"XRT bundle not found at {archive}. Put the bundle there or pass "
                    "--xrt-bundle PATH_OR_URL."
                )
            expected_sha = read_sha256(archive)

        if expected_sha:
            actual_sha = sha256_file(archive)
            if actual_sha != expected_sha:
                die(f"XRT bundle sha256 mismatch: got {actual_sha}, expected {expected_sha}")
            log(f"XRT bundle checksum verified ({actual_sha[:16]}...)")
        else:
            warn("XRT bundle has no .sha256 sidecar; archive integrity was not verified")

        extract_dir = temp_dir / "extracted"
        extract_dir.mkdir()
        try:
            with tarfile.open(archive, mode="r:*") as tar:
                tar.extractall(extract_dir, filter="data")
        except (tarfile.TarError, OSError) as exc:
            die(f"Could not extract XRT bundle: {exc}")
        source_xrt = extract_dir / XRT_BUNDLE_NAME / "xrt"
        required = (
            source_xrt / "setup.sh",
            source_xrt / "bin" / "xclbinutil",
            source_xrt / "bin" / "xrt-smi",
            source_xrt / "lib" / "libxrt_core.so",
            source_xrt / "lib" / "libxrt_driver_xdna.so.2",
        )
        missing = [str(path.relative_to(source_xrt)) for path in required if not path.exists()]
        if missing:
            die(f"XRT bundle is missing required files: {', '.join(missing)}")
        if not list((source_xrt / "python").glob("pyxrt*.so")):
            die("XRT bundle does not contain its pyxrt Python binding")

        if xrt_dir.exists():
            shutil.rmtree(xrt_dir)
        shutil.copytree(source_xrt, xrt_dir)

    # Do not leave an old runtime available to mask a broken XRT configuration.
    stale_hrx = venv_dir / "hrx"
    if stale_hrx.exists():
        shutil.rmtree(stale_hrx)

    pyxrt_sos = sorted((xrt_dir / "python").glob("pyxrt*.so"))
    m = re.search(r"cpython-(\d)(\d+)", pyxrt_sos[0].name) if pyxrt_sos else None
    py_version = subprocess.check_output(
        [str(venv_dir / "bin" / "python"), "-c", "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"],
        text=True,
    ).strip()
    if m is not None:
        bundle_py = f"{m.group(1)}.{m.group(2)}"
        if py_version != bundle_py:
            die(
                f"Bundled {pyxrt_sos[0].name} targets CPython {bundle_py}, "
                f"but {venv_dir} uses Python {py_version}. Re-run with --python {bundle_py} --recreate."
            )

    env = os.environ.copy()
    env["XILINX_XRT"] = str(xrt_dir)
    env["XRT_ROOT"] = str(xrt_dir)
    env["LD_LIBRARY_PATH"] = f"{xrt_dir / 'lib'}{os.pathsep}{env.get('LD_LIBRARY_PATH', '')}"
    version = subprocess.run(
        [str(xrt_dir / "bin" / "xclbinutil"), "--version"],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if version.returncode:
        die(f"Bundled xclbinutil failed to start:\n{version.stdout}")
    log(f"Installed standalone XRT runtime into {xrt_dir}")
    log(f"Bundled xclbinutil: {version.stdout.strip().splitlines()[0]}")

    # Confirm both the binary runtime and MLIR-AIE's selected Python backend
    # are using this bundle before declaring installation successful.
    binding_env = env.copy()
    binding_env["NPU_RUNTIME"] = "xrt"
    binding_env["PYTHONPATH"] = os.pathsep.join(
        [str(xrt_dir / "python"), binding_env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    binding = subprocess.run(
        [
            str(venv_dir / "bin" / "python"),
            "-c",
            (
                "import pyxrt; "
                "from aie.utils.tensor_factory import _NPU_RUNTIME, DEFAULT_TENSOR_CLASS; "
                "assert _NPU_RUNTIME == 'xrt', _NPU_RUNTIME; "
                "assert DEFAULT_TENSOR_CLASS.__name__ == 'XRTTensor', DEFAULT_TENSOR_CLASS; "
                "print('pyxrt:', pyxrt.__file__); "
                "print('MLIR-AIE backend:', _NPU_RUNTIME, DEFAULT_TENSOR_CLASS.__name__)"
            ),
        ],
        env=binding_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if binding.returncode:
        die(f"Standalone XRT Python binding/backend check failed:\n{binding.stdout}")
    for line in binding.stdout.splitlines():
        log(line)
    return xrt_dir


def locate_venv_package_dir(venv_dir: pathlib.Path, dist_name: str, subdir: str) -> pathlib.Path:
    """Resolve an installed package directory inside the target venv."""
    code = (
        "import importlib.metadata as md, pathlib, sys; "
        "print(pathlib.Path(md.distribution(sys.argv[1]).locate_file(sys.argv[2])))"
    )
    try:
        output = subprocess.check_output(
            [str(venv_dir / "bin" / "python"), "-c", code, dist_name, subdir],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except subprocess.CalledProcessError as exc:
        die(f"Could not locate installed distribution {dist_name!r}:\n{exc.output}")
    path = pathlib.Path(output)
    if not path.exists():
        die(f"Expected package directory not found for {dist_name!r}: {path}")
    return path


def _upsert_hook(path: pathlib.Path, hook_body: str) -> None:
    """Idempotently insert or replace the ironenv-npu hook block in an activate script."""
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf"\n?{re.escape(ACTIVATE_MARKER_START)}.*?{re.escape(ACTIVATE_MARKER_END)}\n?",
        re.DOTALL,
    )
    text = pattern.sub("\n", text).rstrip()
    block = f"\n{ACTIVATE_MARKER_START}\n{hook_body.rstrip()}\n{ACTIVATE_MARKER_END}\n"
    path.write_text(text + "\n" + block, encoding="utf-8")


def write_env_integration(venv_dir: pathlib.Path, preflight: PreflightResult) -> None:
    """Wire the bundled XRT libraries and pyxrt into shell and direct Python runs."""
    mlir_aie_pkg_dir = locate_venv_package_dir(venv_dir, "mlir_aie", "mlir_aie")
    peano_pkg_dir = locate_venv_package_dir(venv_dir, "llvm-aie", "llvm-aie")
    purelib = pathlib.Path(
        subprocess.check_output(
            [str(venv_dir / "bin" / "python"), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            text=True,
        ).strip()
    )
    xrt_dir = venv_dir / "xrt"

    iron_env_sh = venv_dir / "iron_env.sh"
    iron_env_sh.write_text(
        f"""# Auto-generated by setup_ironenv.py
_ironenv_root="{venv_dir}"
export MLIR_AIE_INSTALL_DIR="{mlir_aie_pkg_dir}"
export PEANO_INSTALL_DIR="{peano_pkg_dir}"
export XRT_ROOT="${{_ironenv_root}}/xrt"
export XILINX_XRT="${{XRT_ROOT}}"
export NPU_RUNTIME="xrt"
export NPU2="{preflight.npu2}"
export AIE_XCLBINUTIL="${{XRT_ROOT}}/bin/xclbinutil"
export PATH="${{MLIR_AIE_INSTALL_DIR}}/bin:${{_ironenv_root}}/bin:${{XRT_ROOT}}/bin:${{PATH}}"
export PYTHONPATH="${{XRT_ROOT}}/python:${{MLIR_AIE_INSTALL_DIR}}/python${{PYTHONPATH:+:${{PYTHONPATH}}}}"
export LD_LIBRARY_PATH="${{XRT_ROOT}}/lib:${{MLIR_AIE_INSTALL_DIR}}/lib${{LD_LIBRARY_PATH:+:${{LD_LIBRARY_PATH}}}}"
unset _ironenv_root
""",
        encoding="utf-8",
    )

    iron_env_fish = venv_dir / "iron_env.fish"
    iron_env_fish.write_text(
        f"""# Auto-generated by setup_ironenv.py
set -l _ironenv_root "{venv_dir}"
set -gx MLIR_AIE_INSTALL_DIR "{mlir_aie_pkg_dir}"
set -gx PEANO_INSTALL_DIR "{peano_pkg_dir}"
set -gx XRT_ROOT "$_ironenv_root/xrt"
set -gx XILINX_XRT "$XRT_ROOT"
set -gx NPU_RUNTIME "xrt"
set -gx NPU2 "{preflight.npu2}"
set -gx AIE_XCLBINUTIL "$XRT_ROOT/bin/xclbinutil"
set -gx PATH "$MLIR_AIE_INSTALL_DIR/bin" "$_ironenv_root/bin" "$XRT_ROOT/bin" $PATH
if set -q PYTHONPATH
    set -gx PYTHONPATH "$XRT_ROOT/python" "$MLIR_AIE_INSTALL_DIR/python" $PYTHONPATH
else
    set -gx PYTHONPATH "$XRT_ROOT/python" "$MLIR_AIE_INSTALL_DIR/python"
end
if set -q LD_LIBRARY_PATH
    set -gx LD_LIBRARY_PATH "$XRT_ROOT/lib" "$MLIR_AIE_INSTALL_DIR/lib" $LD_LIBRARY_PATH
else
    set -gx LD_LIBRARY_PATH "$XRT_ROOT/lib" "$MLIR_AIE_INSTALL_DIR/lib"
end
""",
        encoding="utf-8",
    )

    _upsert_hook(
        venv_dir / "bin" / "activate",
        'if [ -f "${VIRTUAL_ENV}/iron_env.sh" ]; then\n    . "${VIRTUAL_ENV}/iron_env.sh"\nfi',
    )
    _upsert_hook(
        venv_dir / "bin" / "activate.fish",
        'if test -f "$VIRTUAL_ENV/iron_env.fish"\n    source "$VIRTUAL_ENV/iron_env.fish"\nend',
    )

    # A .pth startup hook also supports direct venv Python use without activation.
    runtime_hook = purelib / "_ironenv_runtime.py"
    runtime_hook.write_text(
        f"""# Auto-generated by setup_ironenv.py
import os
import sys

_VENV_ROOT = {str(venv_dir)!r}
_MLIR_AIE = {str(mlir_aie_pkg_dir)!r}
_PEANO = {str(peano_pkg_dir)!r}
_XRT_ROOT = os.path.join(_VENV_ROOT, "xrt")
_MLIR_PY = os.path.join(_MLIR_AIE, "python")
_XRT_PY = os.path.join(_XRT_ROOT, "python")

os.environ["MLIR_AIE_INSTALL_DIR"] = _MLIR_AIE
os.environ["PEANO_INSTALL_DIR"] = _PEANO
os.environ["XRT_ROOT"] = _XRT_ROOT
os.environ["XILINX_XRT"] = _XRT_ROOT
os.environ["NPU_RUNTIME"] = "xrt"
os.environ["NPU2"] = {str(preflight.npu2)!r}
os.environ["AIE_XCLBINUTIL"] = os.path.join(_XRT_ROOT, "bin", "xclbinutil")

_bin_dirs = [os.path.join(_MLIR_AIE, "bin"), os.path.join(_VENV_ROOT, "bin"), os.path.join(_XRT_ROOT, "bin")]
_cur_path = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
os.environ["PATH"] = os.pathsep.join([d for d in _bin_dirs if d not in _cur_path] + _cur_path)
_lib_dirs = [os.path.join(_XRT_ROOT, "lib"), os.path.join(_MLIR_AIE, "lib")]
_cur_libs = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if os.environ.get("LD_LIBRARY_PATH") else []
os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([d for d in _lib_dirs if d not in _cur_libs] + _cur_libs)
for _python_dir in (_XRT_PY, _MLIR_PY):
    if _python_dir not in sys.path:
        sys.path.insert(0, _python_dir)
""",
        encoding="utf-8",
    )
    (purelib / "ironenv_npu.pth").write_text("import _ironenv_runtime\n", encoding="utf-8")
    log(f"Wired bash, fish, and Python startup hooks for bundled XRT in {venv_dir}")


_INLINE_NPU_JIT_TEST = """
import numpy as np
import aie.iron as iron
from aie.iron import In, ObjectFifo, Out, Program, Runtime, Worker
from aie.iron.controlflow import range_

@iron.jit
def _smoke_copy_add1(a: In, out: Out):
    n = 64
    tile_ty = np.ndarray[(n,), np.dtype[np.int32]]
    of_in = ObjectFifo(tile_ty, name="in")
    of_out = ObjectFifo(tile_ty, name="out")

    def core(f_in, f_out):
        ei = f_in.acquire(1)
        eo = f_out.acquire(1)
        for i in range_(n):
            eo[i] = ei[i] + 1
        f_in.release(1)
        f_out.release(1)

    worker = Worker(core, [of_in.cons(), of_out.prod()])

    def sequence(buf_in, buf_out, f_in, f_out):
        f_in.fill(buf_in)
        f_out.drain(buf_out, wait=True)

    rt = Runtime(sequence, [tile_ty, tile_ty, of_in.prod(), of_out.cons()])
    return Program(iron.get_current_device(), rt, workers=[worker]).resolve_program()

src = iron.arange(0, 64, dtype=np.int32, device="npu")
dst = iron.zeros(64, dtype=np.int32, device="npu")
_smoke_copy_add1(src, dst)
got = dst.numpy()
assert np.array_equal(got, np.arange(1, 65, dtype=np.int32)), got
print("[test] Inline @iron.jit NPU kernel passed:", got[:6].tolist())
""".strip()


def run_npu_tests(venv_dir: pathlib.Path) -> None:
    """Verify XRT tensor allocation and NPU JIT kernel execution inside a clean env."""
    log("Running NPU hardware verification tests in isolated environment...")
    with tempfile.TemporaryDirectory() as cache_dir:
        clean_env = {
            "HOME": os.environ.get("HOME", "/tmp"),
            "USER": os.environ.get("USER", ""),
            "TERM": os.environ.get("TERM", "xterm-256color"),
            "PATH": "/usr/bin:/bin",
            "IRON_CACHE_DIR": cache_dir,
        }
        # Test 1: direct venv python without any activate script (via .pth hook)
        run(
            [
                str(venv_dir / "bin" / "python3"),
                "-c",
                (
                    "import aie.iron as iron, numpy as np; "
                    "dev = iron.ensure_current_device(); "
                    "t = iron.arange(1, 17, dtype=np.int32, device='npu'); "
                    "assert type(t).__name__ == 'XRTTensor', type(t); "
                    "print('[test] Direct python (no activate):', dev, type(t).__name__)"
                ),
            ],
            env=clean_env,
        )

        # Test 2: bash activate + full inline @iron.jit NPU compile & run
        jit_script = pathlib.Path(cache_dir) / "npu_jit_smoke.py"
        jit_script.write_text(_INLINE_NPU_JIT_TEST, encoding="utf-8")
        script = f"""
set -euo pipefail
source "{venv_dir / 'bin' / 'activate'}"

echo "[test] python: $(which python3) ($(python3 -c 'import sys; print(sys.version.split()[0])'))"
echo "[test] xclbinutil: $(which xclbinutil)"
echo "[test] NPU_RUNTIME=${{NPU_RUNTIME}} NPU2=${{NPU2}} XRT_ROOT=${{XRT_ROOT}}"

echo "[test] Running self-contained @iron.jit NPU kernel..."
python3 "{jit_script}"
"""
        run(["bash", "-c", script], env=clean_env)

        # Test 3: fish activate.fish if fish is installed
        if shutil.which("fish"):
            fish_cmd = (
                f'source "{venv_dir / "bin" / "activate.fish"}"; '
                f'python3 -c "import aie.iron as iron, numpy as np; '
                f't = iron.zeros(8, dtype=np.int32, device=\'npu\'); '
                f'assert type(t).__name__ == \'XRTTensor\'; '
                f'print(\'[test] Fish activate.fish:\', iron.ensure_current_device(), type(t).__name__)"'
            )
            run(["fish", "-c", fish_cmd], env=clean_env)
    log("All NPU tests passed!")


def setup_system_rules(repo_dir: pathlib.Path, preflight: PreflightResult) -> None:
    """Configure udev rules and v4l2loopback camera setup without breaking existing setups."""
    if preflight.npu_available:
        npu_rule = pathlib.Path("/etc/udev/rules.d/99-amdxdna.rules")
        if not npu_rule.is_file():
            npu_rule.write_text('SUBSYSTEM=="accel", KERNEL=="accel*", GROUP="render", MODE="0660"\n', encoding="utf-8")
            run(["udevadm", "control", "--reload-rules"])
            run(["udevadm", "trigger", "--subsystem-match=accel", "--action=add"])
            log(f"Installed udev rule {npu_rule}")

    v4l2_rule = pathlib.Path("/etc/udev/rules.d/99-v4l2loopback.rules")
    if preflight.v4l2loopback_available:
        if not preflight.v4l2loopback_loaded:
            modprobe = shutil.which("modprobe") or "/usr/bin/modprobe"
            log("Loading v4l2loopback kernel module (LinuxStudioEffects Camera)...")
            res = subprocess.run(
                [modprobe, "v4l2loopback", "devices=1", "card_label=LinuxStudioEffects Camera", "exclusive_caps=1"],
                check=False,
            )
            if res.returncode != 0:
                warn(f"modprobe v4l2loopback exited with code {res.returncode}.")
        if not v4l2_rule.is_file():
            v4l2_rule.write_text(
                'KERNEL=="v4l2loopback", TAG+="uaccess"\n'
                'SUBSYSTEM=="video4linux", KERNEL=="video*", DRIVERS=="v4l2loopback", TAG+="uaccess"\n',
                encoding="utf-8",
            )
            run(["udevadm", "control", "--reload-rules"])
            if pathlib.Path("/dev/v4l2loopback").exists():
                run(["udevadm", "trigger", "/dev/v4l2loopback"])
            log(f"Installed udev rule {v4l2_rule}")
    else:
        warn("v4l2loopback kernel module not found; install v4l2loopback-dkms and re-run install.py.")


def install_launcher(install_root: pathlib.Path, venv_dir: pathlib.Path, launcher_path: pathlib.Path) -> None:
    """Install /usr/bin/lse wrapper and ensure /opt/lse is readable by non-root users."""
    launcher_path.parent.mkdir(parents=True, exist_ok=True)
    launcher_path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
if [ -f "{venv_dir / 'iron_env.sh'}" ]; then
    . "{venv_dir / 'iron_env.sh'}"
fi
exec "{venv_dir / 'bin' / 'python'}" -m linux_studio_effects.tui "$@"
""",
        encoding="utf-8",
    )
    os.chmod(launcher_path, 0o755)
    run(["chmod", "-R", "a+rX", str(install_root)])
    log(f"Installed launcher binary at {launcher_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Install LinuxStudioEffects, its private Python venv, and standalone XRT into /opt/lse with /usr/bin/lse."
    )
    parser.add_argument(
        "--install-dir",
        type=pathlib.Path,
        default=DEFAULT_INSTALL_ROOT,
        help="Target system install root (default: /opt/lse)",
    )
    parser.add_argument(
        "--launcher",
        type=pathlib.Path,
        default=DEFAULT_LAUNCHER_PATH,
        help="Target launcher path (default: /usr/bin/lse)",
    )
    parser.add_argument(
        "--python",
        default=DEFAULT_PYTHON_VERSION,
        help=f"Python version for /opt/lse/.venv via uv (default: {DEFAULT_PYTHON_VERSION})",
    )
    parser.add_argument(
        "--channel",
        choices=("latest", "release"),
        default="latest",
        help="Install rolling latest MLIR-AIE wheels ('latest') or latest stable release ('release')",
    )
    parser.add_argument(
        "--xrt-bundle",
        default=str(XRT_BUNDLE_DEFAULT),
        help="Standalone XRT .tar path or URL (default: latest GitHub Release URL)",
    )
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate /opt/lse/.venv from scratch")
    parser.add_argument("--force-xrt", action="store_true", help="Re-download and overwrite existing /opt/lse/.venv/xrt")
    parser.add_argument("--no-npu", action="store_true", help="Skip NPU toolchain and XRT even if an AMD NPU is detected")
    parser.add_argument("--check-only", action="store_true", help="Run host package, V4L2, NPU, and preflight checks only")
    parser.add_argument("--skip-test", action="store_true", help="Skip NPU verification tests")
    parser.add_argument("--test-only", action="store_true", help="Only run NPU verification tests on existing install")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_dir = pathlib.Path(__file__).resolve().parent
    install_root = args.install_dir.resolve()
    venv_dir = install_root / ".venv"
    launcher_path = args.launcher

    require_superuser(check_only=args.check_only)
    preflight = preflight_checks(
        test_only=args.test_only,
        check_only=args.check_only,
        python_version=args.python,
    )
    if args.no_npu and preflight.npu_available:
        log("--no-npu set: skipping NPU toolchain and XRT installation.")
        preflight.npu_available = False

    if args.check_only:
        log("Preflight checks passed (--check-only).")
        return

    if not args.test_only:
        install_root.mkdir(parents=True, exist_ok=True)
        if (venv_dir / "bin" / "python").exists() and not args.recreate:
            log(f"Found existing installation at {install_root}; updating in place.")
        create_or_reuse_venv(venv_dir, preflight, recreate=args.recreate)
        install_python_toolchain(venv_dir, preflight, channel=args.channel, repo_dir=repo_dir)
        if preflight.npu_available:
            install_xrt_runtime(venv_dir, args.xrt_bundle, force=(args.recreate or args.force_xrt))
            write_env_integration(venv_dir, preflight)
        setup_system_rules(repo_dir, preflight)
        install_launcher(install_root, venv_dir, launcher_path)

    if not args.skip_test and preflight.npu_available:
        run_npu_tests(venv_dir)
    elif not preflight.npu_available:
        log("CPU/GPU-only mode: skipping NPU hardware smoke test.")

    mode_txt = "NPU + GPU + CPU" if preflight.npu_available else "GPU + CPU (no NPU)"
    print(
        f"\nInstall complete ({mode_txt})!\n"
        f"  Runtime:  {install_root}\n"
        f"  Venv:     {venv_dir}\n"
        f"  Launcher: {launcher_path}\n\n"
        "Launch with:\n  lse"
    )


if __name__ == "__main__":
    main()
