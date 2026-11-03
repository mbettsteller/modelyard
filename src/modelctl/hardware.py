"""Best-effort GPU / memory detection (Linux) and backend recommendation.

Sources, all optional: ``/sys/class/drm`` (vendor, VRAM on amdgpu),
``vulkaninfo --summary`` (Vulkan device order and discrete/integrated type)
and ``nvidia-smi`` (NVIDIA names and VRAM). Nothing here needs root.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from modelctl.models import human_size

VENDORS = {"0x1002": "amd", "0x10de": "nvidia", "0x8086": "intel"}

DRM_ROOT = Path("/sys/class/drm")
MEMINFO = Path("/proc/meminfo")
CDI_DIRS = (Path("/etc/cdi"), Path("/var/run/cdi"))


@dataclass
class Gpu:
    vendor: str  # amd | nvidia | intel | other
    device_id: str = ""
    name: str = ""
    vram: int | None = None  # bytes
    discrete: bool | None = None  # None = unknown
    vulkan_index: int | None = None

    def describe(self) -> str:
        kind = {True: "discrete", False: "integrated", None: "unknown type"}[self.discrete]
        vram = human_size(self.vram) if self.vram else "VRAM ?"
        idx = f", vulkan #{self.vulkan_index}" if self.vulkan_index is not None else ""
        return f"{self.name or self.vendor + ' ' + self.device_id} ({self.vendor}, {kind}, {vram}{idx})"


def run(cmd: list[str], timeout: float = 10) -> str | None:
    """Run ``cmd`` and return stdout, or ``None`` if unavailable or failing."""
    if not shutil.which(cmd[0]):
        return None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def sysfs_gpus(root: Path | None = None) -> list[Gpu]:
    """GPUs bound to a DRM driver, from sysfs."""
    root = root or DRM_ROOT
    gpus = []
    for card in sorted(root.glob("card[0-9]*")):
        if not re.fullmatch(r"card\d+", card.name):
            continue  # connectors like card0-DP-1
        dev = card / "device"
        if not _read(dev / "class").startswith("0x03"):
            continue  # not a display controller
        vendor_id = _read(dev / "vendor")
        vram = _read(dev / "mem_info_vram_total")
        gpus.append(
            Gpu(
                vendor=VENDORS.get(vendor_id, "other"),
                device_id=_read(dev / "device"),
                vram=int(vram) if vram.isdigit() else None,
            )
        )
    return gpus


def _hex_id(value: str) -> str:
    try:
        return f"0x{int(value, 16):04x}"
    except ValueError:
        return value


def parse_vulkaninfo(text: str) -> list[dict[str, str]]:
    """Parse ``vulkaninfo --summary`` device blocks (GPU0, GPU1, ...) in order."""
    devices: list[dict[str, str]] = []
    for line in text.splitlines():
        if re.fullmatch(r"GPU\d+:", line.strip()):
            devices.append({})
        elif devices and "=" in line:
            key, _, value = line.partition("=")
            devices[-1][key.strip()] = value.strip()
    return devices


def parse_nvidia_smi(text: str) -> list[tuple[str, int]]:
    """Parse ``nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits``."""
    out = []
    for line in text.splitlines():
        name, _, mib = line.rpartition(",")
        if name and mib.strip().isdigit():
            out.append((name.strip(), int(mib.strip()) * 1024 * 1024))
    return out


def detect_gpus(root: Path | None = None) -> list[Gpu]:
    """Merge sysfs, vulkaninfo and nvidia-smi into one GPU list."""
    gpus = sysfs_gpus(root)
    vk_text = run(["vulkaninfo", "--summary"])
    for index, dev in enumerate(parse_vulkaninfo(vk_text or "")):
        dtype = dev.get("deviceType", "")
        if "CPU" in dtype:
            continue  # llvmpipe software renderer
        vendor_id = _hex_id(dev.get("vendorID", ""))
        device_id = _hex_id(dev.get("deviceID", ""))
        match = next(
            (
                g
                for g in gpus
                if g.vulkan_index is None and VENDORS.get(vendor_id) == g.vendor and g.device_id == device_id
            ),
            None,
        )
        if match is None:
            match = Gpu(vendor=VENDORS.get(vendor_id, "other"), device_id=device_id)
            gpus.append(match)
        match.vulkan_index = index
        match.name = re.sub(r"\s*\(.*\)$", "", dev.get("deviceName", "")) or match.name
        match.discrete = "DISCRETE" in dtype if dtype else None
    nv = parse_nvidia_smi(run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]) or "")
    known = [g for g in gpus if g.vendor == "nvidia"]
    for i, (name, vram) in enumerate(nv):
        if i >= len(known):  # e.g. headless box without nvidia-drm / vulkaninfo
            known.append(Gpu(vendor="nvidia"))
            gpus.append(known[i])
        known[i].name, known[i].vram, known[i].discrete = name, vram, True
    return gpus


def total_ram(meminfo: Path | None = None) -> int | None:
    """Total system RAM in bytes."""
    meminfo = meminfo or MEMINFO
    match = re.search(r"^MemTotal:\s+(\d+) kB", _read(meminfo), re.MULTILINE)
    return int(match.group(1)) * 1024 if match else None


def nvidia_cdi_available(dirs: tuple[Path, ...] | None = None) -> bool:
    """True if an NVIDIA CDI spec exists (needed for GPUs in rootless Podman)."""
    dirs = dirs or CDI_DIRS
    return any(p.is_file() and "nvidia" in p.name for d in dirs if d.is_dir() for p in d.iterdir())


def recommend_backend(gpus: list[Gpu]) -> str:
    """Pick the llama.cpp image flavour for the detected hardware."""
    vendors = {g.vendor for g in gpus}
    if "nvidia" in vendors:
        return "cuda"
    if vendors & {"amd", "intel"}:
        return "vulkan"
    return "cpu"


def vulkan_visible_devices(gpus: list[Gpu]) -> str:
    """Vulkan indices of discrete GPUs when integrated ones are also present.

    Keeps llama.cpp off iGPUs that would share system-RAM bandwidth. Returns
    ``""`` (let llama.cpp decide) when there is nothing to exclude.
    """
    discrete = [g.vulkan_index for g in gpus if g.discrete and g.vulkan_index is not None]
    integrated = [g for g in gpus if g.discrete is False and g.vulkan_index is not None]
    return ",".join(map(str, discrete)) if discrete and integrated else ""
