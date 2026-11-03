"""End-to-end tests for the ``modelctl`` CLI, driven through ``cli.main``."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_gguf, make_ollama_model

from modelctl import __version__, cli, config, envfile, hardware
from modelctl.hardware import Gpu


def env(project: Path) -> dict[str, str]:
    return envfile.read(project / ".env")


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture
def no_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hardware, "detect_gpus", lambda *_a, **_k: [])


# --- basics -------------------------------------------------------------------


def test_version(project, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_outside_project_is_a_clean_error(project, tmp_path, monkeypatch, capsys):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    # Hide the source-checkout fallback (an editable install would find the real repo).
    monkeypatch.setattr(config, "__file__", str(tmp_path / "a" / "b" / "c" / "config.py"))

    code, _, err = run(capsys, "show")

    assert code == 1
    assert "cannot find the stack directory" in err


def test_project_dir_env_var_must_point_at_a_stack(project, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MODELCTL_PROJECT_DIR", str(tmp_path))

    code, _, err = run(capsys, "show")

    assert code == 1
    assert "MODELCTL_PROJECT_DIR" in err


def test_project_dir_env_var_works_from_anywhere(project, tmp_path, monkeypatch, capsys):
    make_gguf(project / "models" / "gguf" / "Tiny-Q8_0.gguf")
    monkeypatch.setenv("MODELCTL_PROJECT_DIR", str(project))
    monkeypatch.chdir(tmp_path)

    code, out, _ = run(capsys, "list")

    assert code == 0
    assert "hf/Tiny-Q8_0" in out


# --- list ---------------------------------------------------------------------


def test_list_shows_all_sources(project, capsys):
    make_ollama_model(project / "models" / "ollama", "qwen3", "14b", projector=True)
    make_gguf(project / "models" / "gguf" / "GLM-4.7-Flash-UD-Q4_K_XL.gguf")
    for i in (1, 2, 3):
        make_gguf(project / ".models" / f"Big-Q2_K-0000{i}-of-00003.gguf")

    code, out, _ = run(capsys, "list")

    assert code == 0
    lines = out.splitlines()
    assert lines[0].split() == ["MODEL", "PARAMS", "QUANT", "SIZE", "SOURCE"]
    rows = {line.split()[0]: line for line in lines[1:]}
    assert set(rows) == {"qwen3:14b", "hf/GLM-4.7-Flash-UD-Q4_K_XL", "local/Big-Q2_K"}
    assert "+vision" in rows["qwen3:14b"]
    assert "UD-Q4_K_XL" in rows["hf/GLM-4.7-Flash-UD-Q4_K_XL"]
    assert "(3 parts)" in rows["local/Big-Q2_K"]


def test_list_skips_split_model_with_missing_parts(project, capsys):
    make_gguf(project / "models" / "gguf" / "Ok-Q4_0.gguf")
    make_gguf(project / "models" / "gguf" / "Half-Q4_0-00001-of-00002.gguf")

    code, out, _ = run(capsys, "list")

    assert code == 0
    assert "hf/Ok-Q4_0" in out
    assert "Half" not in out


def test_list_without_models_explains_where_to_put_them(project, capsys):
    code, out, err = run(capsys, "list")

    assert code == 1
    assert out == ""
    assert "no models found" in err
    assert "modelctl setup" in err


# --- use: Ollama ------------------------------------------------------------------


def test_use_ollama_writes_blob_and_clears_file(project, capsys):
    blob = make_ollama_model(project / "models" / "ollama", "qwen3", "14b")
    (project / ".env").write_text("MODEL_FILE=/models/hf/old.gguf\n")

    code, out, _ = run(capsys, "use", "qwen3:14b")

    assert code == 0
    values = env(project)
    assert values["MODEL_NAME"] == "qwen3:14b"
    assert values["MODEL_BLOB"] == blob
    assert values["MODEL_FILE"] == ""
    assert values["LLAMA_EXTRA_ARGS"] == ""
    assert "selected qwen3:14b" in out
    assert "--force-recreate llama" in out


def test_use_ollama_tag_defaults_to_latest(project, capsys):
    make_ollama_model(project / "models" / "ollama", "gemma3")

    assert run(capsys, "use", "gemma3")[0] == 0
    assert env(project)["MODEL_NAME"] == "gemma3:latest"


def test_use_ollama_vision_model_adds_mmproj_before_extra(project, capsys):
    make_ollama_model(project / "models" / "ollama", "gemma3", "4b", projector=True)

    code, out, _ = run(capsys, "use", "gemma3:4b", "--extra=--jinja")

    assert code == 0
    extra = env(project)["LLAMA_EXTRA_ARGS"]
    assert extra.startswith("--mmproj /models/blobs/sha256-")
    assert extra.endswith(" --jinja")
    assert "vision projector" in out


def test_use_ollama_rejects_non_gguf_blob(project, capsys):
    store = project / "models" / "ollama"
    blob = make_ollama_model(store, "broken")
    (store / "blobs" / blob).write_bytes(b"not a gguf")

    code, _, err = run(capsys, "use", "broken")

    assert code == 1
    assert "not a GGUF" in err
    assert not (project / ".env").exists()


def test_use_ollama_missing_blob(project, capsys):
    store = project / "models" / "ollama"
    blob = make_ollama_model(store, "gone")
    (store / "blobs" / blob).unlink()

    code, _, err = run(capsys, "use", "gone")

    assert code == 1
    assert "blob for gone:latest missing" in err


def test_use_unknown_model(project, capsys):
    code, _, err = run(capsys, "use", "nope:7b")

    assert code == 1
    assert "'nope:7b' not found" in err
    assert "modelctl list" in err


# --- use: GGUF files -----------------------------------------------------------------


def test_use_hf_file(project, capsys):
    make_gguf(project / "models" / "gguf" / "GLM-4.7-Flash-UD-Q4_K_XL.gguf", size=2048)
    (project / ".env").write_text("MODEL_BLOB=sha256-old\n")

    code, out, _ = run(capsys, "use", "hf/GLM-4.7-Flash-UD-Q4_K_XL", "--extra=--jinja")

    assert code == 0
    values = env(project)
    assert values["MODEL_NAME"] == "hf/GLM-4.7-Flash-UD-Q4_K_XL"
    assert values["MODEL_FILE"] == "/models/hf/GLM-4.7-Flash-UD-Q4_K_XL.gguf"
    assert values["MODEL_BLOB"] == ""
    assert values["LLAMA_EXTRA_ARGS"] == "--jinja"
    assert "UD-Q4_K_XL, 2.0 KiB" in out


def test_use_accepts_filename_with_extension(project, capsys):
    make_gguf(project / ".models" / "Tiny-Q8_0.gguf")

    assert run(capsys, "use", "local/Tiny-Q8_0.gguf")[0] == 0
    assert env(project)["MODEL_FILE"] == "/models/local/Tiny-Q8_0.gguf"


def test_use_local_split_model_by_base_name(project, capsys):
    for i in (1, 2):
        make_gguf(project / ".models" / f"Qwen3-235B-Q2_K-0000{i}-of-00002.gguf")

    code, out, _ = run(capsys, "use", "local/Qwen3-235B-Q2_K")

    assert code == 0
    values = env(project)
    assert values["MODEL_NAME"] == "local/Qwen3-235B-Q2_K"
    assert values["MODEL_FILE"] == "/models/local/Qwen3-235B-Q2_K-00001-of-00002.gguf"
    assert "2 parts" in out


def test_use_split_model_with_missing_part(project, capsys):
    make_gguf(project / ".models" / "Big-Q2_K-00001-of-00003.gguf")
    make_gguf(project / ".models" / "Big-Q2_K-00003-of-00003.gguf")

    code, _, err = run(capsys, "use", "local/Big-Q2_K")

    assert code == 1
    assert "not all parts are present" in err


def test_use_rejects_non_gguf_file(project, capsys):
    path = project / "models" / "gguf" / "fake.gguf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"<html>404</html>")

    code, _, err = run(capsys, "use", "hf/fake")

    assert code == 1
    assert "not a GGUF file" in err


def test_use_file_ref_cannot_escape_model_dir(project, capsys):
    make_gguf(project / "models" / "secret.gguf")

    code, _, err = run(capsys, "use", "hf/../secret")

    assert code == 1
    assert "no GGUF matching" in err


def test_use_resolves_relative_dirs_against_project_not_cwd(project, monkeypatch, capsys):
    make_gguf(project / "models" / "gguf" / "Tiny-Q8_0.gguf")
    sub = project / "backends"
    monkeypatch.chdir(sub)

    assert run(capsys, "use", "hf/Tiny-Q8_0")[0] == 0
    assert env(project)["MODEL_FILE"] == "/models/hf/Tiny-Q8_0.gguf"


# --- use: tuning ----------------------------------------------------------------------


def test_tuning_flags_are_reset_but_ctx_is_kept(project, capsys):
    make_gguf(project / ".models" / "Huge-Q2_K.gguf")
    make_gguf(project / ".models" / "Small-Q8_0.gguf")

    code, out, _ = run(
        capsys,
        "use",
        "local/Huge-Q2_K",
        "--n-cpu-moe",
        "999",
        "--no-repack",
        "--no-warmup",
        "--load-mode",
        "mmap",
        "--ngl",
        "40",
        "--cache-type",
        "q8_0",
        "--ctx",
        "16384",
    )
    assert code == 0
    values = env(project)
    assert values["N_CPU_MOE"] == "999"
    assert values["NO_REPACK"] == "1"
    assert values["NO_WARMUP"] == "1"
    assert values["LOAD_MODE"] == "mmap"
    assert values["NGL"] == "40"
    assert values["CACHE_TYPE"] == "q8_0"
    assert values["CTX_SIZE"] == "16384"
    assert "tuning:" in out
    assert "N_CPU_MOE=999" in out

    assert run(capsys, "use", "local/Small-Q8_0")[0] == 0
    values = env(project)
    for key in cli.TUNING_KEYS:
        assert values[key] == "", key
    assert values["CTX_SIZE"] == "16384"


def test_use_rejects_invalid_choice(project, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["use", "x", "--cache-type", "q3"])
    assert exc.value.code == 2


# --- show -----------------------------------------------------------------------


def test_show_without_selection(project, capsys):
    code, _, err = run(capsys, "show")

    assert code == 1
    assert "no model selected" in err


def test_show_selected_file_model(project, capsys):
    path = make_gguf(project / "models" / "gguf" / "Tiny-Q8_0.gguf")
    run(capsys, "use", "hf/Tiny-Q8_0", "--ctx", "8192", "--extra=--jinja")

    code, out, _ = run(capsys, "show")

    assert code == 0
    assert "model:   hf/Tiny-Q8_0" in out
    assert f"file:    {path}" in out
    assert "backend: vulkan" in out
    assert "CTX_SIZE=8192" in out
    assert "extra:   --jinja" in out


def test_show_selected_ollama_model(project, capsys):
    store = project / "models" / "ollama"
    blob = make_ollama_model(store, "qwen3", "14b")
    run(capsys, "use", "qwen3:14b")

    code, out, _ = run(capsys, "show")

    assert code == 0
    assert f"blob:    {store / 'blobs' / blob}" in out


# --- setup ----------------------------------------------------------------------


def test_setup_writes_detected_backend_and_creates_dirs(project, monkeypatch, capsys):
    monkeypatch.setattr(hardware, "detect_gpus", lambda *_a, **_k: [Gpu("nvidia", name="RTX 4090", discrete=True)])

    code, out, _ = run(capsys, "setup")

    assert code == 0
    assert env(project)["LLAMA_BACKEND"] == "cuda"
    assert (project / "compose.override.yaml").readlink() == Path("backends/cuda.yaml")
    for sub in ("models/ollama", "models/gguf", ".models"):
        assert (project / sub).is_dir()
    assert "RTX 4090" in out
    assert "next steps" in out


def test_setup_without_gpu_picks_cpu(project, no_gpus, capsys):
    code, out, _ = run(capsys, "setup")

    assert code == 0
    assert env(project)["LLAMA_BACKEND"] == "cpu"
    assert "GPU: none" in out


def test_setup_explicit_backend_wins_and_notes_the_mismatch(project, no_gpus, capsys):
    code, out, _ = run(capsys, "setup", "--backend", "cuda")

    assert code == 0
    assert env(project)["LLAMA_BACKEND"] == "cuda"
    assert (project / "compose.override.yaml").is_symlink()
    assert "detected hardware suggests cpu" in out


def test_setup_back_to_vulkan_removes_override(project, no_gpus, capsys):
    run(capsys, "setup", "--backend", "rocm")
    assert (project / "compose.override.yaml").readlink() == Path("backends/rocm.yaml")

    assert run(capsys, "setup", "--backend", "vulkan")[0] == 0

    assert not (project / "compose.override.yaml").exists()
    assert not (project / "compose.override.yaml").is_symlink()
    assert env(project)["LLAMA_BACKEND"] == "vulkan"


def test_setup_dry_run_writes_nothing(project, no_gpus, capsys):
    code, out, _ = run(capsys, "setup", "--backend", "cuda", "--dry-run")

    assert code == 0
    assert "set LLAMA_BACKEND=cuda" in out
    assert "nothing written" in out
    assert not (project / ".env").exists()
    assert not (project / "compose.override.yaml").is_symlink()
    assert not (project / "models").exists()


def test_setup_is_idempotent_and_keeps_paths(project, tmp_path, no_gpus, capsys):
    hf = tmp_path / "hf-models"
    run(capsys, "setup", "--hf-dir", str(hf))
    first = (project / ".env").read_text()

    code, out, _ = run(capsys, "setup")

    assert code == 0
    assert "already up to date" in out
    assert (project / ".env").read_text() == first
    assert env(project)["HF_MODELS_DIR"] == str(hf)


def test_setup_keeps_existing_backend_choice(project, monkeypatch, capsys):
    (project / ".env").write_text("LLAMA_BACKEND=vulkan\n")
    monkeypatch.setattr(hardware, "detect_gpus", lambda *_a, **_k: [Gpu("nvidia", discrete=True)])

    code, out, _ = run(capsys, "setup")

    assert code == 0
    assert env(project)["LLAMA_BACKEND"] == "vulkan"
    assert "detected hardware suggests cuda" in out


def test_setup_resolves_explicit_dirs_to_absolute(project, capsys, no_gpus):
    code, _, _ = run(capsys, "setup", "--hf-dir", "~/hf", "--local-dir", "fast", "--ollama-store", "../ollama")

    assert code == 0
    values = env(project)
    home = Path.home()
    assert values["HF_MODELS_DIR"] == str(home / "hf")
    assert values["LOCAL_MODELS_DIR"] == str(project / "fast")
    assert values["OLLAMA_STORE"] == str(project.parent / "ollama")
    assert (home / "hf").is_dir()
    assert (project / "fast").is_dir()


def test_setup_detects_existing_ollama_install(project, no_gpus, capsys):
    store = Path.home() / ".ollama" / "models"
    (store / "manifests").mkdir(parents=True)

    assert run(capsys, "setup")[0] == 0
    assert env(project)["OLLAMA_STORE"] == str(store)


def test_setup_ignores_ollama_dir_without_manifests(project, no_gpus, capsys):
    (Path.home() / ".ollama" / "models").mkdir(parents=True)

    assert run(capsys, "setup")[0] == 0
    assert env(project).get("OLLAMA_STORE", "") != str(Path.home() / ".ollama" / "models")


def test_setup_does_not_replace_configured_ollama_store(project, tmp_path, no_gpus, capsys):
    (Path.home() / ".ollama" / "models" / "manifests").mkdir(parents=True)
    mine = tmp_path / "my-ollama"
    (project / ".env").write_text(f"OLLAMA_STORE={mine}\n")

    assert run(capsys, "setup")[0] == 0
    assert env(project)["OLLAMA_STORE"] == str(mine)
    assert mine.is_dir()


def test_setup_pins_discrete_gpu_next_to_igpu(project, monkeypatch, capsys):
    gpus = [
        Gpu("amd", name="Radeon 780M", discrete=False, vulkan_index=0),
        Gpu("amd", name="RX 7900 XTX", discrete=True, vulkan_index=1),
    ]
    monkeypatch.setattr(hardware, "detect_gpus", lambda *_a, **_k: gpus)

    assert run(capsys, "setup")[0] == 0
    values = env(project)
    assert values["LLAMA_BACKEND"] == "vulkan"
    assert values["GGML_VK_VISIBLE_DEVICES"] == "1"


def test_setup_refuses_to_touch_user_override(project, no_gpus, capsys):
    override = project / "compose.override.yaml"
    override.write_text("services: {}\n")

    code, _, err = run(capsys, "setup", "--backend", "cuda")

    assert code == 1
    assert "not managed by modelctl" in err
    assert override.read_text() == "services: {}\n"
    assert not (project / ".env").exists()


def test_setup_with_unknown_backend_in_env_is_a_clean_error(project, no_gpus, capsys):
    (project / ".env").write_text("LLAMA_BACKEND=metal\n")

    code, _, err = run(capsys, "setup")

    assert code == 1
    assert "metal" in err


def test_use_later_split_part_normalises_to_first(project, capsys):
    for i in (1, 2):
        make_gguf(project / "models" / "gguf" / f"big-0000{i}-of-00002.gguf")

    code, _, _ = run(capsys, "use", "hf/big-00002-of-00002")

    assert code == 0
    assert env(project)["MODEL_FILE"] == "/models/hf/big-00001-of-00002.gguf"


def test_use_rejects_symlink_outside_model_dir(project, tmp_path, capsys):
    real = make_gguf(tmp_path / "elsewhere" / "m.gguf")
    (project / "models" / "gguf").mkdir(parents=True)
    (project / "models" / "gguf" / "m.gguf").symlink_to(real)

    code, _, err = run(capsys, "use", "hf/m")

    assert code == 1
    assert "outside" in err


def test_setup_uses_shell_backend_consistently(project, no_gpus, monkeypatch, capsys):
    monkeypatch.setenv("LLAMA_BACKEND", "cpu")

    code, _, _ = run(capsys, "setup")

    assert code == 0
    assert env(project)["LLAMA_BACKEND"] == "cpu"
    assert (project / "compose.override.yaml").readlink().as_posix() == "backends/cpu.yaml"


def test_setup_detects_ollama_when_store_is_the_copied_default(project, no_gpus, capsys):
    (project / ".env").write_text("OLLAMA_STORE=./models/ollama\n")
    store = Path.home() / ".ollama" / "models"
    (store / "manifests").mkdir(parents=True)

    run(capsys, "setup")

    assert env(project)["OLLAMA_STORE"] == str(store)


def test_unwritable_model_dir_only_warns(project, no_gpus, monkeypatch, capsys):
    monkeypatch.setattr(Path, "mkdir", lambda *_a, **_k: (_ for _ in ()).throw(PermissionError("denied")))

    code, out, _ = run(capsys, "setup")

    assert code == 0
    assert "warning: cannot create" in out
