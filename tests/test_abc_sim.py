"""ABC-Sim adapter and ABC-DiT trainer: what can be checked without the simulator or a GPU."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.controller import ctl  # noqa: E402
from benchmarks import scenes as scene_io  # noqa: E402
from benchmarks.abc_sim import collect, common, prepare_abc  # noqa: E402
from benchmarks.abc_sim import eval as abc_eval  # noqa: E402
from policies.abc import train as abc_train  # noqa: E402
from scripts import eval as eval_script  # noqa: E402


def episode(folder: Path, split: str, index: int, steps: int = 40, seed: int = 3_000_000) -> Path:
    out = folder / "abc" / split / f"episode_{index:06d}"
    prepare_abc.write_episode(out, np.zeros((steps, 14)), np.ones((steps, 14)), seed=seed + index, index=index)
    return out


def test_heldout_scenes_belong_to_their_split(tmp_path):
    scenes = abc_eval.load_scenes(scene_io.default_path("abc_sim_sweep_dit"), 0, 200, "heldout")
    assert list(scenes) == common.split_seeds("heldout", 200, 200)
    with pytest.raises(ValueError, match="split"):
        abc_eval.load_scenes(scene_io.default_path("abc_sim_sweep_dit"), 0, 1, "dev")
    path = scene_io.save(tmp_path / "s.npz", [2_000_000], {"benchmark": "abc_sim", "task": common.TASK, "split": "heldout"},
                         randomizations=np.array(['{"seed": 2000001}']))
    with pytest.raises(ValueError, match="seed"):
        abc_eval.load_scenes(path, 0, 1, "heldout")
    with pytest.raises(ValueError):
        common.split_seeds("dev", 999_999, 2)


@pytest.mark.parametrize("options", (["--seed-start", "2100184"], ["--check", "--seeds", "2000010"], ["--horizon", "4000"]))
def test_collection_refuses_evaluation_seeds_and_longer_episodes(tmp_path, monkeypatch, options):
    (tmp_path / "workflow").mkdir()
    (tmp_path / "workflow" / "workflow.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["collect.py", common.TASK, str(tmp_path), "1", str(tmp_path / "demo.hdf5"), *options])
    with pytest.raises(SystemExit):
        collect.main()


def test_prepared_episode_layout(tmp_path):
    out = episode(tmp_path, "train_sim", 0)
    data = np.fromfile(out / "states_actions.bin").reshape(-1, 28)
    assert data.shape == (40, 28) and data[:, :14].max() == 0 and data[:, 14:].min() == 1
    images = {c: np.full((3, 168, 224), 50 * (i + 1), np.uint8) for i, c in enumerate(common.CAMERAS)}
    frame = prepare_abc.stack_cameras(images)
    assert frame.shape == (672, 224, 3)
    for i in range(3):   # 28 black rows above and below each camera
        view = frame[224 * i:224 * (i + 1)]
        assert view[:28].max() == view[196:].max() == 0 and (view[28:196] == 50 * (i + 1)).all()
    assert len(prepare_abc.split_train_val(1800)) == 90 and len(prepare_abc.split_train_val(2)) == 1


def test_training_cache_accepts_only_demonstrations(tmp_path):
    good, model = tmp_path / "good", tmp_path / "model.pt"
    episode(good, "train_sim", 0)
    with pytest.raises(ValueError, match="val_sim"):
        abc_train.link_cache([good], tmp_path / "c0", model, model.name)
    episode(good, "val_sim", 1)
    assert abc_train.link_cache([good], tmp_path / "c1", model, model.name) == {"train_sim": 1, "val_sim": 1}
    for name, kwargs in (("long", {"steps": common.HORIZON + 1}), ("heldout", {"seed": 2_000_000})):
        episode(tmp_path / name, "train_sim", 0, **kwargs)
        with pytest.raises(ValueError):
            abc_train.link_cache([good, tmp_path / name], tmp_path / f"c_{name}", model, model.name)


def test_training_command_follows_the_recipe(tmp_path):
    def command(steps=60_000, **opts):
        return abc_train.build_command(abc_train.load_recipe(), opts, tmp_path / "cache", tmp_path / "out", steps, 101)

    value = lambda cmd, flag: cmd[cmd.index(flag) + 1]  # noqa: E731
    cmd = command(_num_processes="6", _save_freq="2500")
    assert (value(cmd, "--batch-size"), value(cmd, "--ckpt-every"), value(cmd, "--optim.lr-warmup-steps")) == ("30", "2500", "1000")
    assert value(command(steps=5000), "--optim.lr-warmup-steps") == "250" and 3000 % int(value(command(steps=3000), "--ckpt-every")) == 0
    for opts in ({"_num_processes": "8"}, {"learning_rate": "1"}):
        with pytest.raises(ValueError):
            command(**opts)


def test_checkpoint_average(tmp_path):
    torch = pytest.importorskip("torch")
    for i, w in enumerate(([1.0, 3.0], [3.0, 7.0])):
        torch.save({"model": {"w": torch.tensor(w), "n": torch.tensor(5)}, "optimizer": {}, "norm_stats": 1}, tmp_path / f"{i}.pt")
    abc_train.average_checkpoints([tmp_path / "0.pt", tmp_path / "1.pt"], tmp_path / "swa.pt")
    out = torch.load(tmp_path / "swa.pt", weights_only=False)
    assert out["model"]["w"].tolist() == [2.0, 5.0] and int(out["model"]["n"]) == 5
    assert out["model"]["w"].dtype == torch.float32 and out["norm_stats"] == 1 and "optimizer" not in out


def test_controller_finds_checkpoints_progress_and_seeds(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "r1"
    (run / "checkpoints").mkdir(parents=True)
    for name in ("5000", "10000", "last", "swa"):
        (run / "checkpoints" / f"{name}.pt").touch()
    for step, name in (("last", "last"), ("swa", "swa"), (5000, "5000")):
        assert eval_script.checkpoint("abc_dit", run, step, 101) == run / "checkpoints" / f"{name}.pt"
    monkeypatch.setattr(ctl, "ROOT", tmp_path)
    (tmp_path / "run.json").write_text(json.dumps({"task_meta": {"stock_steps": 20000, "steps_per_epoch": 1}}))
    assert list(ctl.checkpoints("r1")) == [5000, 10000]
    (run / "train.log").write_text("step     20 loss 0.4321 lr 2.00e-06\nstep   1500 loss 0.1234 lr 1.00e-04\n")
    assert ctl.steps_done({"output": "runs/r1", "charge": {"steps": 20000}}) == 1500

    cfg = {**json.loads((ROOT / "agent/controller/runs/abc_sim_sweep_dit.json").read_text()), "python": "python", "code": "/code"}
    monkeypatch.setattr(ctl, "code_dir", lambda graph: "/program")
    ledger = {**cfg["budget"], "demos_used": 0, "collect_blocks": 0}
    ctl.build_collect(cfg, cfg["task_meta"], cfg["seeds"], {"graph": "base", "name": "demo", "n": 500}, ledger)
    assert ledger["demo_seed_next"] >= 5000   # collect.py tries up to 10 seeds per demonstration
