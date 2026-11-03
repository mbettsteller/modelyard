"""Tests for ``modelctl doctor`` checks and the command's exit code."""

from __future__ import annotations

import io
import shutil
import urllib.error
import urllib.request

import pytest
from conftest import make_gguf, make_ollama_model

from modelctl import backends, cli, doctor, hardware, models
from modelctl.doctor import FAIL, INFO, OK, WARN, Check
from modelctl.hardware import Gpu

GIB = 1024**3
AMD = Gpu("amd", name="RX 7900 XTX", vram=24 * GIB, discrete=True, vulkan_index=0)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """No GPUs, no RAM info and no server unless a test says otherwise.

    /dev/dri and /dev/kfd are fakes (dri with a world-rw render node).
    """
    dri = tmp_path / "dev" / "dri"
    dri.mkdir(parents=True)
    (dri / "renderD128").touch(mode=0o666)
    (dri / "renderD128").chmod(0o666)
    monkeypatch.setattr(doctor, "DRI_DIR", dri)
    monkeypatch.setattr(doctor, "KFD", tmp_path / "dev" / "kfd")
    monkeypatch.setattr(hardware, "detect_gpus", lambda *_a, **_k: [])
    monkeypatch.setattr(hardware, "total_ram", lambda *_a, **_k: None)

    def refused(*_a, **_k):
        raise urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))

    monkeypatch.setattr(urllib.request, "urlopen", refused)


def find(checks: list[Check], text: str) -> Check:
    matches = [c for c in checks if text in c.title]
    assert len(matches) == 1, f"expected one check containing {text!r}, got {checks}"
    return matches[0]


# --- .env / model -------------------------------------------------------------


def test_missing_env_warns(settings):
    check = find(doctor.run_checks(settings), "no .env")
    assert check.status == WARN
    assert "modelctl setup" in check.hint


def test_existing_env_is_ok(settings):
    settings.write({"LLAMA_BACKEND": "cpu"})
    assert find(doctor.run_checks(settings), ".env found").status == OK


def test_no_model_selected_fails(settings):
    check = find(doctor.run_checks(settings), "no model selected")
    assert check.status == FAIL
    assert "modelctl use" in check.hint


def test_selected_file_missing_on_disk_fails(settings):
    settings.write({"MODEL_NAME": "hf/gone", "MODEL_FILE": "/models/hf/gone.gguf"})

    check = find(doctor.run_checks(settings), "model hf/gone")

    assert check.status == FAIL
    assert "file not found" in check.title


def test_selected_file_on_unknown_mount_fails(settings):
    settings.write({"MODEL_NAME": "x", "MODEL_FILE": "/elsewhere/x.gguf"})

    check = find(doctor.run_checks(settings), "model x")

    assert check.status == FAIL
    assert "/elsewhere/x.gguf" in check.title


def test_split_model_with_missing_part_fails(settings):
    make_gguf(settings.local_dir / "Big-00001-of-00002.gguf")
    settings.write({"MODEL_NAME": "local/Big", "MODEL_FILE": "/models/local/Big-00001-of-00002.gguf"})

    assert find(doctor.run_checks(settings), "missing parts").status == FAIL


def test_non_gguf_model_fails(settings):
    path = settings.hf_dir / "fake.gguf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"nope")
    settings.write({"MODEL_NAME": "hf/fake", "MODEL_FILE": "/models/hf/fake.gguf"})

    assert find(doctor.run_checks(settings), "not a GGUF").status == FAIL


def test_valid_file_model_is_ok(settings):
    make_gguf(settings.hf_dir / "Tiny-Q8_0.gguf", size=2048)
    settings.write({"MODEL_NAME": "hf/Tiny-Q8_0", "MODEL_FILE": "/models/hf/Tiny-Q8_0.gguf"})

    check = find(doctor.run_checks(settings), "model hf/Tiny-Q8_0")

    assert check.status == OK
    assert "2.0 KiB" in check.title


def test_valid_ollama_model_is_ok(settings):
    blob = make_ollama_model(settings.ollama_store, "qwen3", "14b")
    settings.write({"MODEL_NAME": "qwen3:14b", "MODEL_BLOB": blob})

    assert find(doctor.run_checks(settings), "model qwen3:14b").status == OK


def test_model_dirs_report_missing_as_info(settings):
    settings.hf_dir.mkdir(parents=True)
    checks = doctor.run_checks(settings)

    assert find(checks, "HF_MODELS_DIR").status == OK
    assert find(checks, "LOCAL_MODELS_DIR").status == INFO


# --- backend ------------------------------------------------------------------


def test_backend_mismatch_warns(settings, monkeypatch):
    monkeypatch.setattr(hardware, "detect_gpus", lambda *_a, **_k: [AMD])
    settings.write({"LLAMA_BACKEND": "cuda"})
    backends.apply(settings, "cuda")

    checks = doctor.run_checks(settings)

    check = find(checks, "backend: cuda")
    assert check.status == WARN
    assert "--backend vulkan" in check.hint
    assert find(checks, "GPU: RX 7900 XTX").status == INFO
    assert not [c for c in checks if "compose.override.yaml" in c.title]


def test_matching_backend_is_ok(settings):
    settings.write({"LLAMA_BACKEND": "cpu"})
    backends.apply(settings, "cpu")

    assert find(doctor.run_checks(settings), "backend: cpu").status == OK


def test_unknown_backend_fails(settings):
    settings.write({"LLAMA_BACKEND": "metal"})

    check = find(doctor.run_checks(settings), "LLAMA_BACKEND=metal")

    assert check.status == FAIL
    assert "--backend cpu" in check.hint


def test_override_not_matching_backend_fails(settings):
    settings.write({"LLAMA_BACKEND": "cuda"})  # but no override symlink

    check = find(doctor.run_checks(settings), "does not match backend cuda")

    assert check.status == FAIL
    assert "setup --backend cuda" in check.hint


def test_hand_written_override_is_only_info(settings):
    settings.write({"LLAMA_BACKEND": "cuda"})
    settings.override_file.write_text("services: {}\n")

    assert find(doctor.run_checks(settings), "hand-written").status == INFO


def test_cuda_without_cdi_spec_fails(settings, monkeypatch):
    settings.write({"LLAMA_BACKEND": "cuda"})
    backends.apply(settings, "cuda")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(hardware, "nvidia_cdi_available", lambda *_a, **_k: False)

    check = find(doctor.run_checks(settings), "no NVIDIA CDI spec")

    assert check.status == FAIL
    assert "nvidia-ctk cdi generate" in check.hint


def test_cuda_with_cdi_spec_passes(settings, monkeypatch):
    settings.write({"LLAMA_BACKEND": "cuda"})
    backends.apply(settings, "cuda")
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(hardware, "nvidia_cdi_available", lambda *_a, **_k: True)

    assert not [c for c in doctor.run_checks(settings) if "CDI" in c.title]


def test_no_container_engine_fails(settings, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    check = find(doctor.run_checks(settings), "no container engine")

    assert check.status == FAIL
    assert "podman" in check.hint


# --- memory fit -----------------------------------------------------------------


def fit(settings, size: int, ram: int, gpus: list[Gpu], monkeypatch) -> list[Check]:
    monkeypatch.setattr(hardware, "total_ram", lambda *_a, **_k: ram)
    return list(doctor.check_fit(settings, size, gpus))


def test_fit_model_bigger_than_vram_and_ram_warns(settings, monkeypatch):
    [check] = fit(settings, 100 * GIB, 61 * GIB, [AMD], monkeypatch)

    assert check.status == WARN
    assert "exceeds RAM+VRAM" in check.title
    assert "--no-repack" in check.hint


def test_fit_huge_model_with_mmap_flags_is_ok(settings, monkeypatch):
    settings.write({"NO_REPACK": "1", "N_CPU_MOE": "999"})

    [check] = fit(settings, 100 * GIB, 61 * GIB, [AMD], monkeypatch)

    assert check.status == OK


def test_fit_model_bigger_than_vram_warns(settings, monkeypatch):
    [check] = fit(settings, 30 * GIB, 61 * GIB, [AMD], monkeypatch)

    assert check.status == WARN
    assert "exceeds VRAM" in check.title


def test_fit_partial_offload_flag_silences_vram_warning(settings, monkeypatch):
    settings.write({"N_CPU_MOE": "20"})

    assert fit(settings, 30 * GIB, 61 * GIB, [AMD], monkeypatch) == []


def test_fit_ignores_integrated_gpu_vram(settings, monkeypatch):
    igpu = Gpu("amd", vram=8 * GIB, discrete=False)  # counting it would make 70 GiB "fit"

    [check] = fit(settings, 70 * GIB, 64 * GIB, [igpu], monkeypatch)
    assert "(64.0 GiB)" in check.title

    assert "exceeds RAM+VRAM" in check.title


def test_fit_cpu_backend_ignores_vram(settings, monkeypatch):
    settings.write({"LLAMA_BACKEND": "cpu"})

    [check] = fit(settings, 70 * GIB, 64 * GIB, [AMD], monkeypatch)

    assert "exceeds RAM+VRAM" in check.title


def test_fit_model_that_fits_says_nothing(settings, monkeypatch):
    assert fit(settings, 8 * GIB, 61 * GIB, [AMD], monkeypatch) == []


def test_fit_unknown_ram_says_nothing(settings, monkeypatch):
    assert fit(settings, 500 * GIB, 0, [AMD], monkeypatch) == []


# --- server ---------------------------------------------------------------------


def test_server_healthy(settings, monkeypatch):
    seen = []

    def healthy(url, timeout):
        seen.append(url)
        return io.BytesIO(b'{"status": "ok"}')

    monkeypatch.setattr(urllib.request, "urlopen", healthy)
    settings.write({"LLAMA_PORT": "9999"})

    [check] = doctor.check_server(settings)

    assert check.status == OK
    assert "status: ok" in check.title
    assert seen == ["http://127.0.0.1:9999/health"]


def test_server_loading_warns(settings, monkeypatch):
    def loading(url, timeout):
        raise urllib.error.HTTPError(url, 503, "Loading model", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", loading)

    [check] = doctor.check_server(settings)

    assert check.status == WARN
    assert "HTTP 503" in check.title


def test_server_down_is_info(settings):
    [check] = doctor.check_server(settings)

    assert check.status == INFO
    assert "not reachable at http://127.0.0.1:8081/health" in check.title
    assert "up -d" in check.hint


def test_server_garbage_response_is_info(settings, monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"<html>"))

    assert next(doctor.check_server(settings)).status == INFO


# --- command --------------------------------------------------------------------


def test_cmd_doctor_exit_code_follows_failures(project, monkeypatch, capsys):
    monkeypatch.setattr(doctor, "run_checks", lambda _s: [Check(OK, "fine", "hidden"), Check(WARN, "meh", "try this")])
    assert cli.main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "✓ fine" in out
    assert "hidden" not in out
    assert "! meh\n    → try this" in out
    assert "0 problem(s), 1 warning(s)" in out

    monkeypatch.setattr(doctor, "run_checks", lambda _s: [Check(FAIL, "broken", "fix it")])
    assert cli.main(["doctor"]) == 1
    assert "✗ broken" in capsys.readouterr().out


def test_cmd_doctor_on_fresh_checkout_fails_for_missing_model(project, capsys):
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "no model selected" in out
    assert "no .env yet" in out


def test_check_model_flags_ollama_only_architecture(settings, monkeypatch):
    store = settings.ollama_store
    blob = make_ollama_model(store, "glm-4.7-flash")
    monkeypatch.setattr(doctor, "gguf_architecture", lambda _p: "glm4moelite")
    settings.write({"MODEL_NAME": "glm-4.7-flash:latest", "MODEL_BLOB": blob})
    checks = list(doctor.check_model(settings, []))
    assert checks[-1].status == doctor.FAIL
    assert "glm4moelite" in checks[-1].title
    assert checks[-1].hint == models.OLLAMA_ONLY_ARCHS["glm4moelite"]


def test_missing_dri_fails_for_vulkan(settings, monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "DRI_DIR", tmp_path / "nope")

    assert find(list(doctor.check_backend(settings, [])), "missing - no GPU driver").status == FAIL


def test_rocm_without_kfd_fails(settings):
    settings.write({"LLAMA_BACKEND": "rocm"})
    backends.apply(settings, "rocm")

    assert find(list(doctor.check_backend(settings, [])), "/dev/kfd missing").status == FAIL


def test_group_only_render_node_warns_under_podman(settings, monkeypatch):
    (doctor.DRI_DIR / "renderD128").chmod(0o660)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")

    check = find(list(doctor.check_backend(settings, [])), "not world-accessible")
    assert check.status == WARN
    assert "keep-groups" in check.hint


def test_compose_file_replaces_symlink_check(settings, monkeypatch):
    settings.write({"LLAMA_BACKEND": "cuda", "COMPOSE_FILE": "compose.yaml:backends/cuda.yaml"})
    monkeypatch.setattr(hardware, "nvidia_cdi_available", lambda *_a, **_k: True)

    checks = list(doctor.check_backend(settings, []))
    assert find(checks, "COMPOSE_FILE").status == INFO
    assert not [c for c in checks if c.status == FAIL]


def test_compose_file_missing_overlay_fails(settings):
    settings.write({"LLAMA_BACKEND": "cpu", "COMPOSE_FILE": "compose.yaml"})

    assert find(list(doctor.check_backend(settings, [])), "lacks backends/cpu.yaml").status == FAIL


def test_symlink_outside_model_dir_fails(settings, tmp_path):
    real = make_gguf(tmp_path / "elsewhere" / "m.gguf")
    settings.hf_dir.mkdir(parents=True)
    (settings.hf_dir / "m.gguf").symlink_to(real)
    settings.write({"MODEL_NAME": "hf/m", "MODEL_FILE": "/models/hf/m.gguf"})

    assert find(list(doctor.check_model(settings, [])), "symlink outside").status == FAIL


def test_later_split_part_selected_fails(settings):
    for i in (1, 2):
        make_gguf(settings.hf_dir / f"big-0000{i}-of-00002.gguf")
    settings.write({"MODEL_NAME": "hf/big", "MODEL_FILE": "/models/hf/big-00002-of-00002.gguf"})

    assert find(list(doctor.check_model(settings, [])), "later split part").status == FAIL
