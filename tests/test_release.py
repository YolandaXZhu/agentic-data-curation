"""Consistency of the released tables, manifests, settings and the starter example (no simulator needed)."""
import csv
import filecmp
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.settings import SETTINGS  # noqa: E402

MANIFEST = json.loads((ROOT / "evaluation" / "results" / "manifest.json").read_text())
UPLOAD = json.loads((ROOT / "scripts" / "release" / "upload_manifest.json").read_text())
ROWS = list(csv.DictReader((ROOT / "evaluation" / "results" / "table_single_task.csv").open()))
MULTI = ("libero_long_smolvla", "robotwin_5task_pi05")


def test_single_task_table_is_table_2():
    tasks, mean = ROWS[:-1], ROWS[-1]
    assert len(tasks) == 11 and mean["setting"] == "single_task_mean"
    assert (mean["benchmark_data"], mean["final_code_data"]) == ("39.7", "98.0")
    # tasks without benchmark data have delta N/A; the benchmark-data and delta means are over the other tasks
    final = [float(r["final_code_data"]) for r in tasks]
    initial = [float(r["initial_code_data"]) for r in tasks]
    assert round(sum(final) / 11 + 1e-9, 1) == 98.0 and round(sum(initial) / 11 + 1e-9, 1) == float(mean["initial_code_data"])
    with_bm = [r for r in tasks if r["benchmark_data"] != "N/A"]
    assert len(with_bm) == 9 and all(r["delta"] == "N/A" for r in tasks if r["benchmark_data"] == "N/A")
    bm = [float(r["benchmark_data"]) for r in with_bm]
    assert round(sum(bm) / 9 + 1e-9, 1) == 39.7
    for r in with_bm:
        assert abs(float(r["delta"]) - (float(r["final_code_data"]) - float(r["benchmark_data"]))) < 1e-6, r["setting"]
    assert round(sum(float(r["delta"]) for r in with_bm) / 9 + 1e-9, 1) == float(mean["delta"])


def test_manifest_matches_table_and_settings():
    listed = {s["setting"]: s for s in MANIFEST["settings"]}
    assert [r["setting"] for r in ROWS[:-1]] == [s for s in listed if s not in MULTI]
    for r in ROWS[:-1]:
        res = listed[r["setting"]]["results"]
        assert float(r["final_code_data"]) == res["final_code_data"]
        assert float(r["initial_code_data"]) == res["initial_code_data"]
        assert (None if r["benchmark_data"] == "N/A" else float(r["benchmark_data"])) == res["benchmark_data"]
    for name, s in listed.items():
        assert name in SETTINGS
        for key in ("initial", "final", "changes"):
            assert (ROOT / s["programs"][key]).exists(), s["programs"][key]


def test_upload_manifest_covers_the_manifest():
    paths = {i["path_in_repo"] for i in UPLOAD["items"]}
    settings = {i["id"].split("/")[0] for i in UPLOAD["items"]}
    assert settings == {s["setting"] for s in MANIFEST["settings"]}
    for s in MANIFEST["settings"]:
        for column, where in s["checkpoints"].items():
            if where and " " not in where:
                assert where in paths, where


def test_heldout_scene_files():
    for s in MANIFEST["settings"]:
        if s["benchmark"] in ("robosimstudio", "robomimic", "mimicgen", "aloha", "maniskill", "libero"):
            assert (ROOT / "evaluation" / "heldout_scenes" / f"{s['setting']}.npz").exists(), s["setting"]


def test_starter_example_is_the_initial_code():
    a = ROOT / "examples" / "mimicgen_coffee" / "privileged_code"
    b = ROOT / "privileged_code" / "mimicgen_coffee_act" / "initial"

    def same(x: Path, y: Path) -> bool:
        c = filecmp.dircmp(x, y, ignore=["README.md", "__pycache__"])
        return not (c.left_only or c.right_only or c.diff_files) and all(same(x / d, y / d) for d in c.common_dirs)

    assert same(a, b)


def test_demo_counts_and_staged_items():
    for s in MANIFEST["settings"]:
        final = [d for d in s["demos"]["final_code"] if not d["large_images"]]
        if s["setting"] == "libero_long_smolvla":   # every part is used in full
            assert sum(d["demos"] for d in final) == s["recipe"]["demos"] == 3099
            assert [d["demos"] for d in s["demos"]["initial_code"]] == [379, 379]
    frames = sum(i["frames"] for i in UPLOAD["items"] if i["id"].startswith("libero_long_smolvla/demos/final_code/"))
    assert frames == 728478
    for i in UPLOAD["items"]:
        if i.get("staged"):
            assert i["bytes"] and (i.get("sha256") or (i.get("tree_sha256") and i.get("file_count"))), i["id"]
        for want in i.get("staged_files", {}).values():
            assert want["bytes"] and len(want["sha256"]) == 64, i["id"]


def test_pinned_policy_sensor_model():
    """The RoboSimStudio policy sensor model is pinned by sha256 (benchmarks/robosimstudio/common.py) and must stay
    byte for byte the file the released policies were trained and evaluated with."""
    import hashlib
    import re
    common = (ROOT / "benchmarks" / "robosimstudio" / "common.py").read_text()
    pins = set(re.findall(r'sensors=\("([^"]+)",\s*"([0-9a-f]{64})"', common))
    assert pins
    for rel, sha in pins:
        f = ROOT / "benchmarks" / "robosimstudio" / "twin_tasks" / rel
        assert hashlib.sha256(f.read_bytes()).hexdigest() == sha, rel


def test_new_tasks_are_complete():
    """The new tasks: run configuration, prompt, failure analysis and authoring task."""
    from scripts.write_initial_code import TASKS
    new = [n for n in SETTINGS if n not in {s["setting"] for s in MANIFEST["settings"]}]
    assert len(new) == 6
    for s in new:
        run = json.loads((ROOT / "agent" / "controller" / "runs" / f"{s}.json").read_text())
        assert (run["bench"], run["task"], run["arch"]) == tuple(SETTINGS[s][k] for k in ("bench", "task", "policy"))
        for f in (f"prompt/tasks/{s}.md", f"prompt/generated/{s}.md", f"prompt/reference/{s}/privileged_code_graph.md",
                  f"failure_analysis/tasks/{s}/scene.py", f"failure_analysis/tasks/{s}/task.json"):
            assert (ROOT / "agent" / f).exists(), f
        task = json.loads((ROOT / "sim_adapters" / "tasks" / TASKS[s][0]).read_text())["environment"]
        assert (task["benchmark_package"], task["benchmark_task"], task["setting"]) == (run["bench"], run["task"], s)


def test_agent_run_configs_name_existing_code():
    """Every module (-m) and repository file ({code}/...) a run config's commands name exists."""
    import re
    for f in sorted((ROOT / "agent" / "controller" / "runs").glob("*.json")):
        text = f.read_text()
        for mod in re.findall(r"-m ((?:benchmarks|policies|sim_adapters|agent|scripts)(?:\.\w+)+)", text):
            p = ROOT / mod.replace(".", "/")
            assert p.with_suffix(".py").exists() or p.is_dir(), (f.name, mod)
        for rel in re.findall(r"\{code\}/([\w./-]+\.py)", text):
            assert (ROOT / rel).exists(), (f.name, rel)
