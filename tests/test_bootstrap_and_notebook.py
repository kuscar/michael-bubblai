"""Tests for bootstrap diagnostics, env setup helpers, and notebook validity."""

import ast
import json
import subprocess
from pathlib import Path

from michael_bubblai.bootstrap import check_runtime_status, setup_applio, setup_separator_env
from michael_bubblai.config import AppSettings


def test_check_runtime_status_and_setup_helpers(tmp_path: Path) -> None:
    settings = AppSettings(storage_root=tmp_path)
    status = check_runtime_status(settings)
    assert status.storage_root == tmp_path.resolve()
    assert status.applio_ready is False
    assert status.accelerator in {"mps", "cpu"} or status.accelerator.startswith("cuda:")

    cmds: list[list[str]] = []
    kwarg_log: list[dict[str, object]] = []

    def fake_runner(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        cmds.append(cmd)
        kwarg_log.append(dict(kwargs))
        if cmd[:2] == ["git", "clone"]:
            target = Path(cmd[-1])
            target.mkdir(parents=True, exist_ok=True)
            (target / "core.py").write_text("# core", encoding="utf-8")
            (target / "requirements-engine.txt").write_text("numpy\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    sep_venv = tmp_path / ".venvs" / "sep"
    cli = setup_separator_env(sep_venv, use_gpu=False, runner=fake_runner)
    assert cli == sep_venv / "bin" / "audio-separator"
    assert any("audio-separator[cpu]" in c for c in cmds)

    applio_dir = tmp_path / "cache" / "applio"
    rvc_venv = tmp_path / ".venvs" / "rvc"
    cloned_dir, rvc_py = setup_applio(
        applio_dir, rvc_venv, download_prerequisites=True, runner=fake_runner
    )
    assert (cloned_dir / "core.py").exists()
    assert rvc_py == rvc_venv / "bin" / "python"
    assert any("requirements-engine.txt" in arg for cmd in cmds for arg in cmd)
    prereq_idx = next(
        i for i, cmd in enumerate(cmds) if "prerequisites" in cmd and "--no-exe" in cmd
    )
    assert kwarg_log[prereq_idx].get("cwd") == applio_dir


def test_notebook_json_and_all_code_cells_parse_cleanly() -> None:
    nb_path = Path("michael_bubblai.ipynb")
    assert nb_path.exists()
    payload = json.loads(nb_path.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    cells = payload["cells"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(code_cells) >= 5

    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"michael_bubblai.ipynb#cell-{idx}")


def test_notebook_cell_0_handles_missing_google_package() -> None:
    payload = json.loads(Path("michael_bubblai.ipynb").read_text(encoding="utf-8"))
    code_cells = [c for c in payload["cells"] if c["cell_type"] == "code"]
    cell_0_src = "".join(code_cells[0]["source"])
    ns: dict[str, object] = {}
    exec(compile(cell_0_src, "michael_bubblai.ipynb#cell-0", "exec"), ns)
    assert ns["IN_COLAB"] is False


def test_detect_best_gpu_index_picks_highest_vram(monkeypatch) -> None:
    from michael_bubblai.bootstrap import detect_best_gpu_index, detect_gpu_name

    monkeypatch.setattr("shutil.which", lambda _: "/usr/bin/nvidia-smi")

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "name" in " ".join(cmd):
            out = "0, 12282, NVIDIA GeForce RTX 4070\n1, 24564, NVIDIA RTX A5000\n"
        else:
            out = "0, 12282\n1, 24564\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert detect_best_gpu_index() == "1"
    assert detect_gpu_name() == "NVIDIA RTX A5000"
