"""Unit tests for the ABC-Sim benchmark, ABC-DiT trainer wrapper, controller wiring, and privileged scene (no GPU/sim needed)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import scenes as scene_io  # noqa: E402
from benchmarks.abc_sim import common as abc_common  # noqa: E402
from benchmarks.abc_sim import collect, prepare_abc  # noqa: E402
from benchmarks.abc_sim import eval as abc_eval  # noqa: E402
from benchmarks.abc_sim.collect import Spec  # noqa: E402
from benchmarks.abc_sim.prepare_abc import letterbox_pad_rgb, split_train_val, write_abc_episode  # noqa: E402
from benchmarks.abc_sim.select_episodes import select_abc_episodes  # noqa: E402
from policies.abc import train as abc_train  # noqa: E402
from scripts import eval as eval_script  # noqa: E402
from scripts.settings import SETTINGS  # noqa: E402
from sim_adapters.backends.abc_sim.privileged import AbcSimScene  # noqa: E402


def test_task_registry_and_prompts():
    dish = abc_common.resolve_task("dishrack")
    assert dish["abc_task"] == "load_plates_into_dish_rack"
    assert dish["dataset_task_name"] == "sim_load_the_plates_into_the_dish_rack"
    assert dish["prompt"] == "sim load the plates into the dish rack"

    # Canonical names and aliases for all 5 ABC-Sim tasks
    for alias, canon in (
        ("load_plates", "load_plates_into_dish_rack"),
        ("bottles", "put_plastic_bottles_in_bin"),
        ("mug_flip", "turn_mug_right_side_up"),
        ("mug_tree", "hang_mug_on_mug_rack"),
        ("sweep", "sweep_away_paper_scraps_from_table"),
    ):
        assert abc_common.resolve_task(alias)["abc_task"] == canon
        assert abc_common.resolve_task(canon)["prompt"].startswith("sim ")

    assert abc_common.split_seeds("dev", 0, 3) == [1_000_000, 1_000_001, 1_000_002]
    assert abc_common.split_seeds("heldout", 5, 2) == [2_000_005, 2_000_006]


def test_perturb_spec_parsing():
    s = Spec("pick.grasp:hand:20:side:12")
    assert s.what == "hand_right" and s.is_hand and s.mm == 20.0 and s.steps == 12
    assert s.matches("pick.grasp") and not s.matches("place.release")
    assert Spec("grasp:hand:20").matches("pick.grasp")
    assert Spec("pick:hand:20").matches("pick.grasp")
    obj = Spec("reach:plate_0:15:any")
    assert not obj.is_hand and obj.what == "plate_0" and obj.dir == "any"


def test_collection_isolates_graph_writes_and_reports_initial_size(tmp_path, monkeypatch):
    code = tmp_path / "code"
    (code / "workflow").mkdir(parents=True)
    (code / "workflow/workflow.json").write_text("{}")
    out = tmp_path / "demo.hdf5"

    def fake_episode(task, program, seed, *args):
        assert (program / "workflow/workflow.json").is_file()
        (program / "workflow/node_data").mkdir()
        return dict(seed=seed, success=True, drawn=False, acted=False, num_samples=12)

    monkeypatch.setattr(collect, "_run_one", fake_episode)
    monkeypatch.setattr(collect, "_write_episode", lambda g, ep: None)
    monkeypatch.setattr(sys, "argv", ["collect.py", "sweep", str(code), "2", str(out), "--workers", "1"])
    assert collect.main() == 0
    assert not (code / "workflow/node_data").exists()
    stats = json.loads((tmp_path / "demo_stats.json").read_text())
    assert stats["num_demos"] == 2 and stats["num_frames"] == 24


def test_collection_rejects_evaluation_seeds_and_extended_horizon(tmp_path, monkeypatch):
    (tmp_path / "workflow.json").write_text("{}")
    for opts in (["--seed-start", "2100184"], ["--check", "--seeds", "2000010"], ["--horizon", "4000"]):
        monkeypatch.setattr(sys, "argv", ["collect.py", "sweep", str(tmp_path), "1", str(tmp_path / "demo.hdf5"),
                                         "--workers", "1", *opts])
        with pytest.raises(SystemExit):
            collect.main()


def test_preparation_never_removes_input(tmp_path, monkeypatch):
    (tmp_path / "demo.hdf5").write_bytes(b"input")
    monkeypatch.setattr(sys, "argv", ["prepare_abc.py", str(tmp_path), "--out", str(tmp_path)])
    with pytest.raises(SystemExit, match="output"):
        prepare_abc.main()
    assert (tmp_path / "demo.hdf5").read_bytes() == b"input"


def test_frozen_eval_checks_all_rows_and_preserves_adjacent_files(tmp_path, monkeypatch):
    task = "sweep_away_paper_scraps_from_table"
    ckpt = tmp_path / "20000.pt"
    ckpt.touch()
    rows = tmp_path / "rows_other.jsonl"
    rows.write_text("other job")
    path, out = tmp_path / "frozen.npz", tmp_path / "eval.json"
    scene_io.save(path, [2_000_000], {"benchmark": "abc_sim", "task": task, "split": "heldout"},
                  randomizations=np.array(['{"seed":2000000}']))
    monkeypatch.setattr(sys, "argv", ["eval.py", "--ckpt", str(ckpt), "--n", "1", "--scenes", str(path),
                                     "--out", str(out)])
    monkeypatch.setattr(abc_eval, "visible_gpu_ids", lambda: [])
    row = dict(seed=2_000_000, used_seed=2_000_000, scene_match=False, success=True, max_reward=1)
    monkeypatch.setattr(abc_eval, "_rollout_worker", lambda job: [row])
    with pytest.raises(RuntimeError, match="replay"):
        abc_eval.main()
    assert not out.exists()
    row["scene_match"] = True
    assert abc_eval.main() == 0
    assert json.loads(out.read_text())["scene_mismatches"] == 0 and rows.read_text() == "other job"


def test_letterbox_pad_preserves_aspect_168x224_to_224x224():
    img = np.full((168, 224, 3), 200, dtype=np.uint8)
    out = letterbox_pad_rgb(img, 224, 224)
    assert out.shape == (224, 224, 3)
    # 28 px black letterbox bars top and bottom, untouched 168x224 interior
    assert int(out[:28].sum()) == 0
    assert int(out[28 + 168 :].sum()) == 0
    assert int(out[28:196].min()) == 200 and int(out[28:196].max()) == 200


def test_write_episode_and_select_episodes(tmp_path):
    abc_dir = tmp_path / "src" / "abc"
    tr, va = split_train_val(list(range(6)), val_frac=0.2)
    assert len(tr) == 5 and len(va) == 1

    # Single-episode edge case keeps both splits non-empty
    tr1, va1 = split_train_val([0], val_frac=0.05)
    assert tr1 == [0] and va1 == [0]

    for i in range(6):
        split = "val_sim" if i in va else "train_sim"
        states = np.arange(40 * 14, dtype=np.float64).reshape(40, 14) + i
        actions = states + 0.5
        ep_dir = write_abc_episode(
            abc_dir / split / f"episode_{i:06d}",
            states=states,
            actions=actions,
            frames_by_cam=None,
            task_name="sim_sweep_away_paper_scraps_from_the_table",
            instruction="sim sweep away paper scraps from the table",
            seed=3_000_000 + i,
            demo_index=i,
            randomization={"seed": 3_000_000 + i, "object_states": {}},
            skip_video=True,
        )
        raw = np.fromfile(ep_dir / "states_actions.bin", dtype=np.float64).reshape(-1, 28)
        assert raw.shape == (40, 28)
        assert np.allclose(raw[:, :14], states) and np.allclose(raw[:, 14:], actions)
        meta = json.loads((ep_dir / "episode_metadata.json").read_text())
        assert meta["task_name"] == "sim_sweep_away_paper_scraps_from_the_table"
        assert meta["cameras"] == ["top", "left", "right"]
        assert meta["num_steps"] == 40

    dst_abc = tmp_path / "selected" / "abc"
    stats = select_abc_episodes(abc_dir, dst_abc, [0, 2, 4])
    assert stats["num_demos"] == 3 and stats["num_frames"] == 120
    assert stats["train_episodes"] >= 1 and stats["val_episodes"] >= 1
    assert any((dst_abc / "train_sim").iterdir()) and any((dst_abc / "val_sim").iterdir())


def test_scene_npz_roundtrip(tmp_path):
    seeds = [2_000_000, 2_000_001]
    rands = [
        json.dumps({"seed": 2_000_000, "object_states": {"trash_1_jnt": {"pos": [0.5, 0.0, 0.76], "quat": [1, 0, 0, 0]}}}),
        json.dumps({"seed": 2_000_001, "object_states": {"trash_1_jnt": {"pos": [0.52, -0.1, 0.76], "quat": [1, 0, 0, 0]}}}),
    ]
    out = scene_io.save(
        tmp_path / "abc_sim_sweep_dit.npz",
        seeds,
        {"benchmark": "abc_sim", "task": "sweep_away_paper_scraps_from_table"},
        randomizations=np.array(rands, dtype=str),
    )
    loaded = scene_io.load(out)
    assert loaded["seeds"].tolist() == seeds
    assert json.loads(str(loaded["randomizations"][0]))["seed"] == 2_000_000


def test_parent_and_finetune_use_distinct_prompts():
    task = "load_plates_into_dish_rack"
    assert abc_eval.evaluation_prompt(task, Path("abc_dit_xl_200k_model.pt")) == "sim load plates into tabletop dish rack"
    assert abc_eval.evaluation_prompt("sweep", Path("25000.pt")) == "sim sweep away paper scraps from the table"


def test_eval_refuses_split_leakage_and_missing_fixed_scenes(tmp_path, monkeypatch):
    task = "sweep_away_paper_scraps_from_table"
    path = tmp_path / "frozen.npz"
    meta = {"benchmark": "abc_sim", "task": task, "split": "heldout"}
    scene_io.save(path, [2_000_000], meta, randomizations=np.array(['{"seed":2000000}']))
    with pytest.raises(ValueError, match="split"):
        abc_eval._load_stored_scenes(path, 0, 1, task=task, split="dev")
    with pytest.raises(ValueError, match="task"):
        abc_eval._load_stored_scenes(path, 0, 1, task="pour", split="heldout")
    with pytest.raises(ValueError, match="split"):
        abc_common.split_seeds("dev", 999_999, 2)
    monkeypatch.setattr(scene_io, "DIR", tmp_path)
    ckpt = tmp_path / "5000.pt"
    ckpt.touch()
    monkeypatch.setattr(sys, "argv", ["eval.py", "--ckpt", str(ckpt), "--split", "heldout",
                                     "--out", str(tmp_path / "eval.json")])
    with pytest.raises(SystemExit, match="scene"):
        abc_eval.main()


def test_rtc_chunk_bounds_and_constant_control_budget():
    assert abc_eval.chunk_budget(15, 4, None) == 236
    assert abc_eval.chunk_budget(20, 4, None) == 177
    assert abc_eval.chunk_budget(15, 4, 2) == 2
    for k in (3, 27):
        with pytest.raises(ValueError, match="prefix"):
            abc_eval.chunk_budget(k, 4, None)


def test_selection_indices_follow_current_hdf5_not_source_metadata(tmp_path):
    src = tmp_path / "src"
    for i in range(5):
        write_abc_episode(src / "train_sim" / f"episode_{i:06d}", states=np.zeros((32, 14)),
                          actions=np.zeros((32, 14)), frames_by_cam=None, task_name="plates",
                          instruction="plates", demo_index=i, seed=100 + i, skip_video=True)
    select_abc_episodes(src, tmp_path / "subset", [1, 3, 4])
    select_abc_episodes(tmp_path / "subset", tmp_path / "again", [1])
    meta = tmp_path / "again/train_sim/episode_000000/episode_metadata.json"
    assert json.loads(meta.read_text())["seed"] == 103


def test_training_never_rounds_or_overrides_global_batch(tmp_path):
    args = dict(abc_repo=tmp_path, cache_dir=tmp_path, ckpt_dir=tmp_path, steps=20_000,
                seed=101, recipe=abc_train.load_recipe())
    cmd = abc_train.build_command(**args, nproc=6, opts={"compile": "false"})
    assert cmd[cmd.index("--batch-size") + 1] == "30"
    assert cmd[cmd.index("--flow.prefix-noise-scale") + 1] == "0.05"
    with pytest.raises(ValueError, match="prefix_noise_scale"):
        abc_train.build_command(**args, nproc=6, opts={"prefix_noise_scale": "0"})
    with pytest.raises(ValueError, match="batch"):
        abc_train.build_command(**args, nproc=8, opts={})
    with pytest.raises(ValueError, match="batch"):
        abc_train.build_command(**args, nproc=6, opts={"global_batch_size": "240"})
    with pytest.raises(ValueError, match="load_pretrained"):
        abc_train.build_command(**args, nproc=6, opts={"load_pretrained": "false"})


def test_prepared_cache_cannot_bypass_teacher_horizon(tmp_path):
    src = tmp_path / "source"
    write_abc_episode(src / "train_sim/episode_000000", states=np.zeros((3541, 14)), actions=np.zeros((3541, 14)),
                      frames_by_cam=None, task_name="sim_sweep_away_paper_scraps_from_the_table",
                      instruction="sweep", seed=3_000_001, skip_video=True)
    with pytest.raises(ValueError, match="3540"):
        abc_train.stage_cache([src], tmp_path / "cache", tmp_path / "model.pt", "model.pt")


def test_abc_trainer_staging_and_command(tmp_path):
    # Create two synthetic ABC datasets
    d1 = tmp_path / "d1" / "abc"
    d2 = tmp_path / "d2" / "abc"
    for d, offset in ((d1, 0), (d2, 10), (d2, 11)):
        write_abc_episode(
            d / ("val_sim" if offset == 11 else "train_sim") / f"episode_{offset:06d}",
            states=np.zeros((35, 14)),
            actions=np.zeros((35, 14)),
            frames_by_cam=None,
            task_name="sim_sweep_away_paper_scraps_from_the_table",
            instruction="sim sweep away paper scraps from the table",
            skip_video=True,
        )
    fake_ckpt = tmp_path / "abc_dit_xl_200k_model.pt"
    fake_ckpt.write_bytes(b"stub")
    cache = tmp_path / "run" / "_cache"
    counts = abc_train.stage_cache([d1, d2], cache, fake_ckpt, "abc_dit_xl_200k_model.pt")
    assert counts == {"train_episodes": 2, "val_episodes": 1}
    assert (cache / "abc_dit_xl_200k_model.pt").is_symlink()

    # Check ckpt_every divides steps and warmup scales for probes
    assert abc_train.choose_ckpt_every(20_000, 5000) == 5000
    assert abc_train.choose_ckpt_every(5000, 5000) == 5000
    assert 3000 % abc_train.choose_ckpt_every(3000, 5000) == 0
    assert abc_train.scaled_warmup(5000, 20_000, 1000) == 250
    assert abc_train.scaled_warmup(20_000, 20_000, 1000) == 1000
    assert abc_train.scaled_warmup(40_000, 20_000, 1000) == 1000

    recipe = abc_train.load_recipe()
    cmd = abc_train.build_command(
        abc_repo=tmp_path / "abc",
        cache_dir=cache,
        ckpt_dir=tmp_path / "run" / "checkpoints",
        steps=5000,
        seed=101,
        nproc=2,
        recipe=recipe,
        opts={},
    )
    assert "--nproc-per-node" in cmd and cmd[cmd.index("--nproc-per-node") + 1] == "2"
    assert cmd[cmd.index("--batch-size") + 1] == "90"  # 180 / 2
    assert cmd[cmd.index("--optim.lr-warmup-steps") + 1] == "250"
    assert "--load-pretrained" in cmd and "--inherit-ckpt-norm-stats" in cmd


def test_validation_does_not_reuse_training_episodes_across_sources(tmp_path):
    src, other = tmp_path / "src", tmp_path / "other"
    first = src / "train_sim/episode_000000"
    for path, seed in ((first, 3000000), (other / "train_sim/episode_000001", 3000001)):
        write_abc_episode(path, states=np.zeros((35, 14)), actions=np.zeros((35, 14)),
                          frames_by_cam=None, task_name="sim_sweep_away_paper_scraps_from_the_table",
                          instruction="sweep", seed=seed, skip_video=True)
    ckpt = tmp_path / "model.pt"
    with pytest.raises(ValueError, match="validation"):
        abc_train.stage_cache([src, other], tmp_path / "missing", ckpt, ckpt.name)
    (other / "val_sim").mkdir()
    (other / "val_sim/episode_000002").symlink_to(first)
    with pytest.raises(ValueError, match="validation"):
        abc_train.stage_cache([src, other], tmp_path / "overlap", ckpt, ckpt.name)
    # Only the explicit one-demo smoke case may share an episode.
    (src / "val_sim").mkdir()
    (src / "val_sim/episode_000000").symlink_to(first)
    assert abc_train.stage_cache([src], tmp_path / "smoke", ckpt, ckpt.name)["val_episodes"] == 1


def test_settings_eval_and_controller_wiring(tmp_path):
    assert "abc_sim_sweep_dit" in SETTINGS
    s = SETTINGS["abc_sim_sweep_dit"]
    assert s["bench"] == "abc_sim" and s["policy"] == "abc_dit" and s["train_input"] == "abc"
    assert s["task"] == "sweep_away_paper_scraps_from_table" and s["checkpoint"] == "swa"

    run_dir = tmp_path / "runs" / "r1"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "policy.json").write_text("{}")
    (run_dir / "checkpoints" / "5000.pt").write_bytes(b"a")
    (run_dir / "checkpoints" / "10000.pt").write_bytes(b"b")
    (run_dir / "checkpoints" / "last.pt").write_bytes(b"b")
    (run_dir / "checkpoints" / "swa.pt").write_bytes(b"c")

    assert eval_script.checkpoint("abc_dit", run_dir, "last", 101) == run_dir / "checkpoints" / "last.pt"
    assert eval_script.checkpoint("abc_dit", run_dir, "swa", 101) == run_dir / "checkpoints" / "swa.pt"
    assert eval_script.checkpoint("abc_dit", run_dir, 5000, 101) == run_dir / "checkpoints" / "5000.pt"

    sys.path.insert(0, str(ROOT / "agent" / "controller"))
    import ctl  # noqa: E402

    assert "abc_dit" in ctl.CHUNKED
    old_root = ctl.ROOT
    try:
        ctl.ROOT = tmp_path
        (tmp_path / "run.json").write_text(json.dumps({"task_meta": {"stock_steps": 20000, "steps_per_epoch": 1}}))
        cks = ctl.checkpoints("r1")
        assert list(cks.keys()) == [5000, 10000]

        (run_dir / "train.log").write_text(
            "step     20 loss 0.4321 lr 2.00e-06 gnorm 1.234 5.10 it/s peak 40.0 GiB\n"
            "step   1500 loss 0.1234 lr 1.00e-04 gnorm 0.456 5.20 it/s peak 40.2 GiB\n"
        )
        assert ctl.steps_done({"output": "runs/r1", "charge": {"steps": 20000}}) == 1500
    finally:
        ctl.ROOT = old_root


def test_fx_uses_sim_interpreter_and_disjoint_collection_ranges(tmp_path, monkeypatch):
    from agent.controller import ctl

    cfg = json.loads((ROOT / "agent/controller/runs/abc_sim_sweep_dit.json").read_text())
    cfg.update(python="sim-python", code="/code")
    monkeypatch.setattr(ctl, "ROOT", tmp_path)
    data = tmp_path / "data/initial"
    data.mkdir(parents=True)
    (data / "demo.hdf5").touch()
    body, _, _, _ = ctl.build_visibility(cfg, cfg["task_meta"], dict(name="view", data="initial"))
    assert "sim-python /code/agent/visibility/run.py" in body
    monkeypatch.setattr(ctl, "code_dir", lambda graph: "/program")
    ledger = dict(cfg["budget"], demos_used=0, collect_blocks=0)
    ctl.build_collect(cfg, cfg["task_meta"], cfg["seeds"], dict(graph="base", name="demo", n=500), ledger)
    assert ledger["demo_seed_next"] >= 5000  # ABC attempts up to 10*n seeds


def test_privileged_scene_refreshes_on_model_reload():
    """AbcSimScene re-reads body/geom maps automatically when env.model_generation increments."""
    fake_mj = SimpleNamespace(
        mjtObj=SimpleNamespace(mjOBJ_GEOM=1, mjOBJ_BODY=2),
        mjtJoint=SimpleNamespace(mjJNT_FREE=0),
        mjtGeom=SimpleNamespace(mjGEOM_MESH=7, mjGEOM_BOX=6, mjGEOM_SPHERE=2, mjGEOM_CAPSULE=3, mjGEOM_CYLINDER=5),
        mj_id2name=lambda m, kind, idx: m.geom_names[idx] if kind == 1 else f"b{idx}",
    )

    def make_model(n_plates: int):
        # body 0=world, 1=robot_hand, 2=fL, 3=fR, 4..4+n_plates-1=plates
        nbody = 4 + n_plates
        parent = [0, 0, 1, 1] + [0] * n_plates
        geom_body = [2, 3] + list(range(4, 4 + n_plates))
        geom_names = ["finger_l", "finger_r"] + [f"plate_{i}_geom" for i in range(n_plates)]
        return SimpleNamespace(
            nbody=nbody,
            ngeom=len(geom_body),
            njnt=n_plates,
            body_parentid=parent,
            geom_bodyid=geom_body,
            geom_names=geom_names,
            jnt_type=[0] * n_plates,
            jnt_bodyid=list(range(4, 4 + n_plates)),
        )

    env = SimpleNamespace(
        model_generation=1,
        model=make_model(1),
        data=SimpleNamespace(ncon=0, contact=[], xpos=np.zeros((10, 3)), xquat=np.tile([1, 0, 0, 0], (10, 1))),
        object_body={"plate_0": 4},
        robot_bodies={1, 2, 3},
        finger_bodies=[{2, 3}, set()],
        finger_geoms=[{0, 1}, set()],
        task_completed=lambda: False,
        _sim_step_count=0,
        success_detail=lambda: {"ever_success": False},
    )
    scene = AbcSimScene(env, mj=fake_mj)
    assert scene.names() == ["plate_0"] and scene.movable("plate_0")

    # Simulate DishRackRandomizer reloading XML with 2 plates!
    env.model = make_model(2)
    env.object_body = {"plate_0": 4, "plate_1": 5}
    env.model_generation = 2
    assert scene.names() == ["plate_0", "plate_1"]
    assert scene.features("plate_1") == ["plate_1_geom"]


def test_sweep_step_reads_native_result_once():
    result = {"success": False, "ever_success": True, "reward": 0.5}
    seen = []

    def step(action, *, render_obs):
        seen.append((action.dtype, render_obs))
        return None, 0.5, False, False, {"task_eval": result}

    sim = SimpleNamespace(env=SimpleNamespace(step=step))
    assert abc_eval._sweep_step(sim, np.ones(14)) is result
    assert seen == [(np.float32, False)]


def test_render_balancing_and_packed_camera_pixels():
    lengths = [900, 100, 800, 100, 700, 100]
    items = [(i, f"demo_{i}", str(i % 2)) for i in range(len(lengths))]
    groups = prepare_abc._balance_jobs(items, lengths, 2)
    assert sorted(item for group in groups for item in group) == items
    assert max(sum(lengths[i] for i, *_ in group) for group in groups) <= 1600

    rng = np.random.default_rng(101)
    for shape in [(168, 224), (224, 224)]:
        views = [rng.integers(0, 256, (*shape, 3), dtype=np.uint8) for _ in prepare_abc.CAMERAS]
        expected = np.concatenate([letterbox_pad_rgb(img) for img in views])
        np.testing.assert_array_equal(prepare_abc._stack_frame(views), expected)


def test_eval_episode_iterator_supports_static_and_queue():
    from queue import Queue

    static = [(10, True), (11, False)]
    assert list(abc_eval._iter_episodes({"episodes": static})) == static
    q = Queue()
    for item in static:
        q.put(item)
    q.put(None)
    assert list(abc_eval._iter_episodes({"episodes": [], "queue": q})) == static


def test_swa_average_checkpoints_and_norm_guard(tmp_path):
    torch = pytest.importorskip("torch")
    from policies.abc.train import average_checkpoints

    ns = {"state": {"mean": np.array([1.0, 2.0]), "std": np.array([0.5, 0.5])}}
    p1, p2, out = tmp_path / "1.pt", tmp_path / "2.pt", tmp_path / "swa.pt"
    torch.save({"model": {"w": torch.tensor([1.0, 3.0]), "step": torch.tensor(5)}, "norm_stats": ns}, p1)
    torch.save({"model": {"w": torch.tensor([3.0, 7.0]), "step": torch.tensor(6)}, "norm_stats": ns}, p2)
    average_checkpoints([p1, p2], out)
    got = torch.load(out, map_location="cpu", weights_only=False)
    torch.testing.assert_close(got["model"]["w"], torch.tensor([2.0, 5.0]))
    assert int(got["model"]["step"]) == 5 and len(got["swa_sources"]) == 2

    p_bad = tmp_path / "bad.pt"
    bad_ns = {"state": {"mean": np.array([9.0, 2.0]), "std": np.array([0.5, 0.5])}}
    torch.save({"model": {"w": torch.tensor([3.0, 7.0]), "step": torch.tensor(6)}, "norm_stats": bad_ns}, p_bad)
    with pytest.raises(ValueError, match="norm_stats"):
        average_checkpoints([p1, p_bad], tmp_path / "fail.pt")
