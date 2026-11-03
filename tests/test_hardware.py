"""GPU / RAM detection and backend recommendation, against fake sysfs and tool output."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from modelctl import hardware
from modelctl.hardware import Gpu

# `vulkaninfo --summary` device blocks from an RX 7900 XTX + Raphael iGPU host (fields trimmed).
DGPU = """
\tapiVersion         = 1.4.354
\tvendorID           = 0x1002
\tdeviceID           = 0x744c
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = AMD Radeon RX 7900 XTX (RADV NAVI31)
\tdriverName         = radv
"""
IGPU = """
\tapiVersion         = 1.4.354
\tvendorID           = 0x1002
\tdeviceID           = 0x164e
\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName         = AMD Ryzen 9 7950X3D 16-Core Processor (RADV RAPHAEL_MENDOCINO)
\tdriverName         = radv
"""
LLVMPIPE = """
\tapiVersion         = 1.4.354
\tvendorID           = 0x10005
\tdeviceID           = 0x0000
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 22.1.8, 256 bits)
\tdriverName         = llvmpipe
"""


def vulkaninfo(*blocks: str) -> str:
    header = "Vulkan Instance Version: 1.4.354\n\nInstance Extensions: count = 24\n"
    header += "VK_EXT_debug_report : extension revision 10\n\nDevices:\n========\n"
    return header + "".join(f"GPU{i}:{block}" for i, block in enumerate(blocks))


VULKANINFO = vulkaninfo(DGPU, IGPU, LLVMPIPE)
GIB = 1024**3


def make_card(root: Path, name: str, vendor: str, device: str, cls: str = "0x030000", vram: int | None = None) -> None:
    dev = root / name / "device"
    dev.mkdir(parents=True)
    (dev / "vendor").write_text(f"{vendor}\n")
    (dev / "device").write_text(f"{device}\n")
    (dev / "class").write_text(f"{cls}\n")
    if vram is not None:
        (dev / "mem_info_vram_total").write_text(f"{vram}\n")


@pytest.fixture
def drm(tmp_path: Path) -> Path:
    """Fake /sys/class/drm of this host: dGPU card0, iGPU card1, connectors, a render node."""
    root = tmp_path / "drm"
    make_card(root, "card0", "0x1002", "0x744c", vram=24 * GIB)
    make_card(root, "card1", "0x1002", "0x164e", vram=512 * 1024**2)
    for connector in ("card0-DP-1", "card1-HDMI-A-1"):
        (root / connector).mkdir()
    (root / "renderD128").mkdir()
    return root


def fake_tools(monkeypatch: pytest.MonkeyPatch, **outputs: str) -> None:
    """Stub ``hardware.run`` so ``outputs[argv[0]]`` is that tool's stdout (missing = not installed)."""
    monkeypatch.setattr(hardware, "run", lambda cmd, **_k: outputs.get(cmd[0].replace("-", "_")))


# --- sysfs ---------------------------------------------------------------


def test_sysfs_gpus_reads_cards_and_skips_connectors(drm: Path) -> None:
    gpus = hardware.sysfs_gpus(drm)
    assert gpus == [
        Gpu(vendor="amd", device_id="0x744c", vram=24 * GIB),
        Gpu(vendor="amd", device_id="0x164e", vram=512 * 1024**2),
    ]


def test_sysfs_gpus_skips_non_display_and_maps_unknown_vendor(tmp_path: Path) -> None:
    make_card(tmp_path, "card0", "0x8086", "0x56a0", cls="0x038000")  # Intel Arc: "display controller, other"
    make_card(tmp_path, "card1", "0x1af4", "0x1050", cls="0x020000")  # network class -> skipped
    make_card(tmp_path, "card2", "0x1234", "0x1111")  # unknown vendor, no VRAM file
    gpus = hardware.sysfs_gpus(tmp_path)
    assert [(g.vendor, g.device_id, g.vram) for g in gpus] == [("intel", "0x56a0", None), ("other", "0x1111", None)]


def test_sysfs_gpus_missing_root_is_empty(tmp_path: Path) -> None:
    assert hardware.sysfs_gpus(tmp_path / "nope") == []


# --- vulkaninfo ----------------------------------------------------------


def test_parse_vulkaninfo_device_blocks_in_order() -> None:
    devices = hardware.parse_vulkaninfo(VULKANINFO)
    assert [d["deviceID"] for d in devices] == ["0x744c", "0x164e", "0x0000"]
    assert devices[0]["deviceName"] == "AMD Radeon RX 7900 XTX (RADV NAVI31)"
    assert devices[2]["vendorID"] == "0x10005"
    assert devices[1]["deviceType"] == "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU"


def test_parse_vulkaninfo_ignores_text_without_devices() -> None:
    assert hardware.parse_vulkaninfo("") == []
    assert hardware.parse_vulkaninfo("Instance Extensions: count = 24\n") == []


# --- detect_gpus ---------------------------------------------------------


def test_detect_gpus_merges_sysfs_and_vulkan(project: Path, drm: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_tools(monkeypatch, vulkaninfo=VULKANINFO)
    dgpu, igpu = hardware.detect_gpus(drm)  # llvmpipe (GPU2) is not a GPU
    assert (dgpu.name, dgpu.discrete, dgpu.vulkan_index, dgpu.vram) == ("AMD Radeon RX 7900 XTX", True, 0, 24 * GIB)
    assert (igpu.name, igpu.discrete, igpu.vulkan_index) == ("AMD Ryzen 9 7950X3D 16-Core Processor", False, 1)


def test_detect_gpus_maps_vulkan_index_by_device_not_position(
    project: Path, drm: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Vulkan order differs from sysfs order; indices must follow the device IDs.
    fake_tools(monkeypatch, vulkaninfo=vulkaninfo(LLVMPIPE, IGPU, DGPU))
    dgpu, igpu = hardware.detect_gpus(drm)
    assert (dgpu.device_id, dgpu.vulkan_index) == ("0x744c", 2)
    assert (igpu.device_id, igpu.vulkan_index) == ("0x164e", 1)
    assert hardware.vulkan_visible_devices([dgpu, igpu]) == "2"


def test_detect_gpus_identical_cards_get_distinct_indices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_card(tmp_path, "card0", "0x1002", "0x744c")
    make_card(tmp_path, "card1", "0x1002", "0x744c")
    fake_tools(monkeypatch, vulkaninfo=vulkaninfo(DGPU, DGPU))
    assert [g.vulkan_index for g in hardware.detect_gpus(tmp_path)] == [0, 1]


def test_detect_gpus_adds_vulkan_only_devices(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No sysfs (e.g. container without /sys/class/drm): devices come from vulkaninfo alone.
    fake_tools(monkeypatch, vulkaninfo=VULKANINFO)
    gpus = hardware.detect_gpus()
    assert [(g.vendor, g.device_id, g.vulkan_index, g.discrete) for g in gpus] == [
        ("amd", "0x744c", 0, True),
        ("amd", "0x164e", 1, False),
    ]
    assert all(g.vram is None for g in gpus)


def test_detect_gpus_without_any_tools(project: Path, drm: Path) -> None:
    gpus = hardware.detect_gpus(drm)
    assert [(g.device_id, g.name, g.discrete, g.vulkan_index) for g in gpus] == [
        ("0x744c", "", None, None),
        ("0x164e", "", None, None),
    ]


NVIDIA_SMI = "NVIDIA GeForce RTX 4090, 24564\nNVIDIA RTX A2000, Inc., 6138\n"


def test_parse_nvidia_smi() -> None:
    assert hardware.parse_nvidia_smi(NVIDIA_SMI + "\n[N/A], [N/A]\n") == [
        ("NVIDIA GeForce RTX 4090", 24564 * 1024**2),
        ("NVIDIA RTX A2000, Inc.", 6138 * 1024**2),  # commas in names survive (rpartition)
    ]


def test_detect_gpus_merges_nvidia_smi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    make_card(tmp_path, "card0", "0x10de", "0x2684")
    make_card(tmp_path, "card1", "0x8086", "0xa780")  # Intel iGPU untouched by nvidia-smi
    fake_tools(monkeypatch, nvidia_smi="NVIDIA GeForce RTX 4090, 24564\n")
    nv, intel = hardware.detect_gpus(tmp_path)
    assert (nv.name, nv.vram, nv.discrete) == ("NVIDIA GeForce RTX 4090", 24564 * 1024**2, True)
    assert (intel.name, intel.vram, intel.discrete) == ("", None, None)


def test_detect_gpus_nvidia_smi_only(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_tools(monkeypatch, nvidia_smi="NVIDIA GeForce RTX 4090, 24564\n")
    gpus = hardware.detect_gpus()
    assert [(g.vendor, g.name) for g in gpus] == [("nvidia", "NVIDIA GeForce RTX 4090")]
    assert hardware.recommend_backend(gpus) == "cuda"


# --- RAM / CDI -----------------------------------------------------------


def test_total_ram(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       63998740 kB\nMemFree:        1234 kB\n")
    assert hardware.total_ram(meminfo) == 63998740 * 1024


def test_total_ram_unreadable(tmp_path: Path) -> None:
    assert hardware.total_ram(tmp_path / "missing") is None
    (tmp_path / "garbage").write_text("MemFree: 1 kB\n")
    assert hardware.total_ram(tmp_path / "garbage") is None


def test_nvidia_cdi_available(tmp_path: Path) -> None:
    etc, run = tmp_path / "etc-cdi", tmp_path / "run-cdi"
    etc.mkdir()
    (etc / "intel.yaml").write_text("")
    assert not hardware.nvidia_cdi_available((etc, run))  # run dir missing is fine
    run.mkdir()
    (run / "nvidia.yaml").mkdir()  # a directory is not a spec
    assert not hardware.nvidia_cdi_available((etc, run))
    (etc / "nvidia.json").write_text("{}")
    assert hardware.nvidia_cdi_available((etc, run))


# --- recommendations -----------------------------------------------------


def test_recommend_backend() -> None:
    assert hardware.recommend_backend([Gpu("nvidia")]) == "cuda"
    assert hardware.recommend_backend([Gpu("amd")]) == "vulkan"
    assert hardware.recommend_backend([Gpu("intel")]) == "vulkan"
    assert hardware.recommend_backend([Gpu("amd"), Gpu("nvidia")]) == "cuda"  # NVIDIA wins on mixed boxes
    assert hardware.recommend_backend([Gpu("other")]) == "cpu"
    assert hardware.recommend_backend([]) == "cpu"


def test_vulkan_visible_devices_hides_igpu() -> None:
    gpus = [Gpu("amd", discrete=False, vulkan_index=1), Gpu("amd", discrete=True, vulkan_index=0)]
    assert hardware.vulkan_visible_devices(gpus) == "0"
    gpus.append(Gpu("amd", discrete=True, vulkan_index=2))
    assert hardware.vulkan_visible_devices(gpus) == "0,2"


def test_vulkan_visible_devices_nothing_to_exclude() -> None:
    assert hardware.vulkan_visible_devices([Gpu("amd", discrete=True, vulkan_index=0)]) == ""
    assert hardware.vulkan_visible_devices([Gpu("intel", discrete=False, vulkan_index=0)]) == ""
    unknown = [Gpu("amd", vulkan_index=0), Gpu("amd", vulkan_index=1)]
    assert hardware.vulkan_visible_devices(unknown) == ""
    no_vulkan = [Gpu("amd", discrete=True), Gpu("amd", discrete=False)]  # sysfs knew the type, Vulkan did not see them
    assert hardware.vulkan_visible_devices(no_vulkan) == ""


def test_gpu_describe() -> None:
    full = Gpu("amd", "0x744c", "AMD Radeon RX 7900 XTX", 24 * GIB, discrete=True, vulkan_index=0)
    assert full.describe() == "AMD Radeon RX 7900 XTX (amd, discrete, 24.0 GiB, vulkan #0)"
    assert Gpu("intel", "0x56a0", discrete=False).describe() == "intel 0x56a0 (intel, integrated, VRAM ?)"


# --- run -----------------------------------------------------------------


def test_run_returns_stdout() -> None:
    assert hardware.run([sys.executable, "-c", "print('hi')"]) == "hi\n"


def test_run_missing_binary_or_failure_is_none() -> None:
    assert hardware.run(["modelctl-no-such-tool-xyz"]) is None
    assert hardware.run([sys.executable, "-c", "raise SystemExit(3)"]) is None
    assert hardware.run([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2) is None
