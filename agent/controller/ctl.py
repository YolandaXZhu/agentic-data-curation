#!/usr/bin/env python3
"""Job controller of one agent run on its GPU machine: budget ledger, job queue, results. Benchmark-agnostic.

The agent's `tools/fx` calls this (over ssh when the GPU machine is another host); nothing else spends the run's
budget. The machine's scheduler (sched.py, one per machine, serving every run there) starts queued jobs when GPU
slots and CPUs are free and calls `ctl.py finish` when one ends. Every job runs a benchmark adapter
(benchmarks/<bench>/collect.py, eval.py), the policy trainer (policies/train.py) or a helper next to this file, all
from the run's frozen code snapshot ROOT/code (a copy of this repository).

ROOT layout: run.json (what this run is, see README.md), ledger.json, lock, jobs/<id>/{job.json,run.sh,log,exitcode},
privileged_code/<name>/ (uploaded code versions), data/<name>/, runs/<name>/, evals/<name>/, checks/<job>/,
videos/, failure_analysis/, visibility/, heldout/ (official submissions, never synced to the agent), tmp/.

  ctl.py [--root ROOT] submit <type> '<json args>'   prints the job id, or "REFUSED: <reason>"
  ctl.py [--root ROOT] status | ledger | kill <id> | finish <id> | checkpoints <run>
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shlex
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("FX_ROOT") or HERE.parents[2])     # ROOT/code/agent/controller/ctl.py
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
PERTURB = re.compile(r"^[A-Za-z0-9_.-]+:(hand|object|hand_left|hand_right):[0-9]+(\.[0-9]+)?(:(side|up|down|any)?(:[0-9]+)?)?$")
RT10_TASKS = ("click_bell", "place_mouse_pad", "turn_switch", "stamp_seal", "move_can_pot", "move_pillbottle_pad",
              "pick_dual_bottles", "handover_block", "place_bread_basket", "blocks_ranking_size")   # multi-task RoboTwin
CHUNKED = ("act", "act_official", "smolvla", "pi05", "dp", "dp_robotwin", "abc_dit")   # policies whose actions per chunk may be set
JOB_TYPES = ("code_check", "collect", "select", "prepare", "train", "eval", "submit", "video", "failure_analysis",
             "visibility")


class Refused(Exception):
    pass


# ---------------------------------------------------------------- state
def read(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1) + "\n")
    tmp.replace(path)


def run_cfg() -> dict:
    return read(ROOT / "run.json")


def heldout_seeds() -> tuple[int, int]:
    lo, hi = run_cfg().get("heldout_seeds", [2_000_000, 2_000_500])
    return int(lo), int(hi)


def locked(fn):
    def wrap(*a, **k):
        with open(ROOT / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return fn(*a, **k)
    return wrap


def ledger() -> dict:
    return read(ROOT / "ledger.json")


def jobs() -> list[dict]:
    out = [read(p / "job.json") for p in sorted((ROOT / "jobs").glob("*")) if (p / "job.json").exists()]
    return [j for j in out if j]


def name_ok(kind: str, name) -> str:
    if not NAME.match(str(name)):
        raise Refused(f"{kind} name {name!r}: use letters, digits, _ . - (max 64)")
    return str(name)


def taken(folder: str, name: str) -> bool:
    """A name is taken by an output that exists or is being made; an output left by a failed or killed job is not
    (its job body starts with rm -rf of the output)."""
    mine = [j for j in jobs() if j.get("output") == f"{folder}/{name}"]
    if any(j["status"] in ("queued", "running", "done") for j in mine):
        return True
    return (ROOT / folder / name).exists() and not mine


def q(x) -> str:
    return shlex.quote(str(x))


# ---------------------------------------------------------------- checkpoints (ids are training steps)
def checkpoints(run: str) -> dict[int, Path]:
    """training step -> checkpoint of runs/RUN, whatever trainer wrote it: robomimic (model_epoch_E.pth, E epochs of
    steps_per_epoch steps), policies/train.py's checkpoints/epoch_E.pth links, LeRobot train/checkpoints/<step>/,
    RoboTwin DP <epoch>.ckpt, official ACT policy_epoch_E_seed_S.ckpt."""
    d = ROOT / "runs" / name_ok("run", run)
    tm = run_cfg()["task_meta"]
    spe = int((tm.get("recipe") or {}).get("steps_per_epoch", tm.get("steps_per_epoch", 100)))
    found: dict[int, Path] = {}
    for pat in ("checkpoints/epoch_*.pth", "robomimic/*/*/models/model_epoch_*.pth", "train/model_epoch_*.pt"):
        for f in d.glob(pat):
            m = re.search(r"(\d+)\.pth?$", f.name)
            if m:
                found.setdefault(int(m.group(1)) * spe, f)
    for f in d.glob("train/checkpoints/*/pretrained_model"):
        if f.parent.name.isdigit():
            found.setdefault(int(f.parent.name), f)
    for f in d.glob("dp/policy/DP/checkpoints/*/*.ckpt"):          # RoboTwin DP: <epoch>.ckpt
        if f.stem.isdigit():
            found.setdefault(int(f.stem), f)
    for f in d.glob("policy_epoch_*_seed_*.ckpt"):                   # official ACT: epoch = step; every 100th epoch
        m = re.match(r"policy_epoch_(\d+)_seed_\d+\.ckpt$", f.name)   # and the lowest-validation-loss epoch
        if m:
            found.setdefault(int(m.group(1)), f)
    if (d / "policy_last.ckpt").exists() and (d / "fx_train.json").exists():   # official ACT: the final epoch
        argv = read(d / "fx_train.json", {}).get("argv") or []
        if "--num_epochs" in argv:
            found[int(argv[argv.index("--num_epochs") + 1])] = d / "policy_last.ckpt"
    if (d / "ckpt" / "policy_last.ckpt").exists():                  # RoboTwin ACT: eval takes the folder (last)
        found.setdefault(int(tm.get("stock_steps", 1)), d / "ckpt")
    for f in d.glob("checkpoints/*.pt"):                            # ABC-DiT: checkpoints/<step>.pt
        if f.stem.isdigit():
            found.setdefault(int(f.stem), f)
    return dict(sorted(found.items()))


def ckpt(run: str, step) -> Path:
    found = checkpoints(run)
    if not found:
        raise Refused(f"run {run} has no checkpoints (yet)")
    if str(step) == "last":
        return found[max(found)]
    if int(step) not in found:
        raise Refused(f"run {run} has no checkpoint at step {step}; it has {sorted(found)}")
    return found[int(step)]


def source_run(run: str) -> dict:
    return next((j for j in jobs() if j["type"] == "train" and j.get("output") == f"runs/{run}"), {})


# ---------------------------------------------------------------- helpers for job bodies
def env_line(cfg: dict) -> str:
    src = f"source {cfg['env_source']} && " if cfg.get("env_source") else ""
    # TMPDIR goes through a short /tmp symlink: multiprocessing puts AF_UNIX sockets under TMPDIR, and a long run
    # directory path exceeds the 107-byte socket-path limit (DataLoader workers then hang).
    short = "/tmp/fx" + hashlib.md5(str(ROOT).encode()).hexdigest()[:8]
    return (f"{src}cd {ROOT} && mkdir -p {ROOT}/tmp && {{ [ -L {short} ] || ln -sfn {ROOT}/tmp {short}; }} && "
            f"export HDF5_USE_FILE_LOCKING=FALSE MUJOCO_GL=egl OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "
            f"TMPDIR={short} CUDA_VISIBLE_DEVICES=$GPU MUJOCO_EGL_DEVICE_ID=$GPU FX_ROOT={ROOT} "
            f"PYTHONPATH={cfg['code']}${{PYTHONPATH:+:$PYTHONPATH}} "
            # the profile privileged code runs under (sim_adapters.profiles.run_profile)
            + (f"GAP_GRAPH_PROFILE={cfg['graph_profile']} " if cfg.get("graph_profile") else "")
            + cfg.get("env_extra", "")
            + "\n[[ $GPU =~ ^[0-9]+$ ]] || unset MUJOCO_EGL_DEVICE_ID   # a GPU given by UUID: EGL picks its own device")


def adapter(cfg: dict, script: str) -> str:
    return f"{cfg['python']} {cfg['code']}/benchmarks/{cfg['bench']}/{script}"


def helper(cfg: dict, script: str, py: str | None = None) -> str:
    return f"{py or cfg['python']} {cfg['code']}/agent/controller/{script}"


def perturb_flags(a: dict) -> str:
    specs, share = list(a.get("perturb") or []), float(a.get("perturb_share", 1.0))
    if not specs:
        return ""
    bad = [x for x in specs if not PERTURB.match(x) or (":object:" in x and x.count(":") > 3)]
    if bad or not 0.0 < share <= 1.0 or len(specs) > 8:
        raise Refused(f"perturb: STEP:hand|object:MM[:DIR[:STEPS]] (at most 8), share in (0, 1]; got {bad or share}")
    return f" --perturb-share {share} " + " ".join(f"--perturb={q(x)}" for x in specs)


def code_dir(name: str) -> Path:
    d = ROOT / "privileged_code" / name_ok("code version", name)
    if not d.is_dir():
        raise Refused(f"privileged code {name} was not uploaded")
    return d


def gpu_slots(kind: str) -> int:
    """GPU slots of a job; sched.py resolves -1 = a whole GPU, -2 = half of one; 0 = none (still gets a GPU index)."""
    return {"whole": -1, "half": -2, "one": 1, "none": 0}[kind]


def caps(cfg: dict, key: str) -> list:
    return list((cfg.get("caps") or {}).get(key) or [])


def policy_eval_cmd(cfg: dict, path, out_json, split: str, n: int, start: int, record, workers: int,
                     nas) -> str:
    """The benchmark's eval of one checkpoint on N scenes of SPLIT (dev or heldout), writing OUT_JSON."""
    ef = caps(cfg, "eval_flags")
    # a task may set its own default actions per chunk (SmolVLA on LIBERO: 1, as its published checkpoint's config)
    nas = nas or cfg["task_meta"].get("default_n_action_steps")
    opt = (f" --opt n_action_steps={int(nas)}" if "opt" in ef else f" --n-action-steps {int(nas)}"
           if "n-action-steps" in ef else "") if nas else ""
    # CPU policy: hide CUDA (robomimic loads checkpoints onto the GPU they were saved from); recordings still render
    # with EGL, whose device must then be given as the first one
    cpu = ("CUDA_VISIBLE_DEVICES= MUJOCO_EGL_DEVICE_ID=0 "
           if cfg["task_meta"].get("policy_eval_gpu", "none") == "none" else "")
    py = cfg.get("eval_python") or cfg["python"]
    if cfg["arch"] == "pi05":   # multi-task RoboTwin pi0.5: one policy server, the benchmark's eval per task
        return (f"cd {cfg['code']} && python3 -m benchmarks.robotwin.eval --task multitask --arch pi05 "
                f"--ckpt {path} --split {split} --n {n} --start {start} --record {record} --workers {workers} "
                f"--out {out_json}" + (f" --n-action-steps {int(nas)}" if nas else ""))
    cmd = (f"{cpu}{py} {cfg['code']}/benchmarks/{cfg['bench']}/eval.py --task {cfg['task']} --arch {cfg['arch']} "
           f"--ckpt {path} --split {split} --n {n} --start {start} --record {record} --workers {workers} "
           f"--out {out_json}{opt}")
    if not cpu and cfg["task_meta"].get("eval_device"):   # e.g. image policies on MimicGen: --device cuda
        cmd += f" --device {cfg['task_meta']['eval_device']}"
    eval_records = (cfg.get("caps") or {}).get("eval_records")
    # every development eval keeps the low-dimensional record of all its episodes for `fx failure-analysis`; --record K
    # additionally keeps frames of the first K; the held-out split keeps none (submissions are success-only)
    if split == "dev" and eval_records == "robotwin_steps":
        # eval.py writes <out stem>_steps/shard<k>.hdf5 (data/demo_<seed>): the failure analysis reads it as rollouts/
        d = str(out_json).rsplit("/", 1)[0]
        cmd += f" && ln -sfn {str(out_json).rsplit('.', 1)[0].rsplit('/', 1)[1]}_steps {d}/rollouts"
    if split == "dev" and eval_records == "npz":
        # <out stem>_record/seed<S>.npz (+ mp4 of the first K): make rollouts/ for the failure analysis
        cmd += (f" && {helper(cfg, 'npz_to_rollouts.py')} --bench {cfg['bench']} --task {cfg['task']} "
                f"--records {str(out_json).rsplit('.', 1)[0]}_record --eval {out_json}")
    return cmd


def prepare_cmds(cfg: dict, d: Path) -> str:
    """Turn data folder d (demo.hdf5) into what the policy trains on (image policies: rendered images -> LeRobot)."""
    steps = (cfg["task_meta"].get("prepare") or [])
    subs = {"py": cfg["python"], "spy": cfg["policy_python"], "code": cfg["code"], "bench": cfg["bench"], "root": str(ROOT),
            "task": cfg["task"], "d": str(d), "workers": str(cfg["task_meta"].get("prepare_workers", 8))}
    out = []
    for t in steps:
        for k, v in subs.items():
            t = t.replace("{" + k + "}", v)
        out.append(t)
    return " && ".join(out)


# ---------------------------------------------------------------- job builders
def build(kind: str, a: dict, L: dict, J: Path) -> tuple[str, dict, str, dict]:
    """(script body, charge, output, resources {slots, cpus}) for one job; raises Refused."""
    cfg = run_cfg()
    tm = cfg["task_meta"]
    seeds = cfg["seeds"]
    cflags = caps(cfg, "collect_flags")
    if kind in ("code_check", "collect") and float(a.get("action_noise", 0.0)) and cfg.get("action_noise") is False:
        raise Refused("noise injection (--action-noise) is not available for this benchmark's privileged code")
    if kind in ("code_check", "collect") and a.get("perturb") and "perturb" not in cflags:
        raise Refused("state disturbances (--perturb) are not available for this benchmark's privileged code")
    if kind == "code_check":
        return build_check(cfg, tm, seeds, cflags, a, J)
    if kind == "collect":
        return build_collect(cfg, tm, seeds, a, L)
    if kind == "failure_analysis":
        return build_failure_analysis(cfg, tm, a)
    if kind == "select":
        return build_select(cfg, tm, a)
    if kind == "prepare":     # setup: make a data folder trainable for this run's policy; free
        out = ROOT / "data" / name_ok("data", a["name"])
        prep = prepare_cmds(cfg, out)
        if not prep:
            raise Refused("nothing to prepare for this policy")
        return prep, {}, f"data/{a['name']}", {"slots": gpu_slots("one"), "cpus": int(tm.get("prepare_workers", 8))}
    if kind == "train":
        return build_train(cfg, tm, a, L, J)
    if kind in ("eval", "submit"):
        return build_eval(cfg, tm, kind, a, L, J)
    if kind == "video":
        return build_video(cfg, tm, a)
    if kind == "visibility":
        return build_visibility(cfg, tm, a)
    raise Refused(f"unknown job type {kind}")


def build_check(cfg, tm, seeds, cflags, a, J):
    """A code check: the privileged code on N reserved scenes, nothing kept, free."""
    if "check" not in cflags and "check_n" not in cflags and not cfg.get("check_script"):
        raise Refused("code checks are not available for this benchmark")
    g = code_dir(a["graph"])
    n = int(a.get("n", 50))
    if not 1 <= n <= 500:
        raise Refused("code-check n must be 1..500")
    listed = [int(s) for s in (a.get("seeds") or [])]
    if listed and "seeds" not in cflags:
        raise Refused("--seeds is not available for this benchmark")
    lo, hi = heldout_seeds()
    if any(lo <= s < hi for s in listed):
        raise Refused("those are held-out evaluation scenes")
    if seeds.get("reserved"):   # scene seeds of the held-out and development scenes, when they are not a fixed block
        rlo, rhi = seeds["reserved"]
        first = seeds["check"] + int(a.get("start", 0))
        span = listed or [first, first + 3 * n]
        if any(rlo <= s < rhi for s in span) or (min(span) < rlo < max(span)):
            raise Refused(f"those seeds overlap the held-out evaluation / development scenes ({rlo}-{rhi - 1})")
    if listed:
        n = len(listed)
    start, rec = int(a.get("start", 0)), int(a.get("record", 0))
    if rec and "record" not in cflags:
        raise Refused("--record is not available for code checks of this benchmark")
    if not (0 <= rec <= 50 and start >= 0):
        raise Refused("record must be 0..50, start >= 0")
    workers = max(1, min(n, int(tm.get("check_workers", 16))))
    out = ROOT / "checks" / J.name
    res = {"slots": gpu_slots(tm.get("code_gpu", "none")), "cpus": workers}
    if cfg.get("check_script"):
        body = (f"mkdir -p {out} && {adapter(cfg, cfg['check_script'])} {cfg['task']} --n {n} --seed-start "
                f"{seeds['check'] + start} --workers {workers} --code-dir {g} --out {out} "
                f"--action-noise {float(a.get('action_noise', 0.0))}{perturb_flags(a)}"
                + (f" --record {rec} --record-out {out}/check.hdf5" if rec else "")
                + (f" --seeds {','.join(map(str, listed))}" if listed else "")
                + f" 2>&1 | tee {out}/collect.log; "
                f"rc=${{PIPESTATUS[0]}}; {helper(cfg, 'collect_stats.py')} {out}/check.hdf5 {out}/collect.log; exit $rc")
        return body, {}, f"checks/{J.name}", res
    call = (f"{g} --check {n}" if "check_n" in cflags else f"{g} {n} {out}/check.hdf5 --check")
    body = (f"mkdir -p {out} && {adapter(cfg, 'collect.py')} {cfg['task']} {call} "
            f"--seed-start {seeds['check'] + start} --workers {workers} "
            f"--action-noise {float(a.get('action_noise', 0.0))}{perturb_flags(a)}"
            # --record K: failed episodes (up to 50) and the first K, as data/ep_<seed> in checks/JOB/check.hdf5
            + (f" --record {rec} --record-out {out}/check.hdf5" if rec else "")
            + (f" --seeds {','.join(map(str, listed))}" if listed else "")
            + f" 2>&1 | tee {out}/collect.log; rc=${{PIPESTATUS[0]}}; "
            f"{helper(cfg, 'collect_stats.py')} {out}/check.hdf5 {out}/collect.log; exit $rc")
    return body, {}, f"checks/{J.name}", res


def build_collect(cfg, tm, seeds, a, L):
    """N successful demonstrations from a code version, on fresh scenes; charged N, refunded to the kept."""
    name = name_ok("data", a["name"])
    g = code_dir(a["graph"])
    if taken("data", name):
        raise Refused(f"data {name} exists")
    n = int(a["n"])
    if n < 1:
        raise Refused("n must be >= 1")
    left = L["demos_total"] - L["demos_used"]
    if n > left:
        raise Refused(f"demo budget: {n} requested, {left} left")
    pf = perturb_flags(a)
    # demo seeds: each collection takes the next free range of the run's seed span, sized to the request
    # Reserve enough for the adapter's retry limit plus 1,000, rounded up to 1,000.
    start = L.get("demo_seed_next", L["collect_blocks"] * seeds["demo_block"])
    need = -(-(int(seeds.get("attempts_per_demo", 3)) * n + 1000) // 1000) * 1000
    if start + need > seeds.get("demo_span", 10 ** 9):
        raise Refused("this run has used all its demo seeds")
    L["collect_blocks"] += 1
    L["demo_seed_next"] = start + need
    workers = max(1, min(n, int(tm.get("collect_workers", 16))))
    out = ROOT / "data" / name
    prep = prepare_cmds(cfg, out)
    body = (f"rm -rf {out} && mkdir -p {out} && set -o pipefail && {adapter(cfg, 'collect.py')} {cfg['task']} {g} {n} {out}/demo.hdf5 "
            f"--seed-start {seeds['demo0'] + start} --workers {workers} "
            f"--action-noise {float(a.get('action_noise', 0.0))}{pf}"
            + (f" --obs {tm['collect_obs']}" if tm.get("collect_obs") else "")
            + f" 2>&1 | tee {out}/collect.log && "
            f"{helper(cfg, 'collect_stats.py')} {out}/demo.hdf5 {out}/collect.log && "
            f"{helper(cfg, 'demo_qa.py')} {out}/demo.hdf5 --out {out}/demo_qa.json && "
            f"{helper(cfg, 'strip_images.py')} {out}/demo.hdf5" + (f" && {prep}" if prep else ""))
    slots = "one" if prep or tm.get("collect_obs") == "image" or tm.get("code_gpu", "none") != "none" else "none"
    if tm.get("code_gpu") == "whole":
        slots = "whole"
    return body, {"demos": n}, f"data/{name}", {"slots": gpu_slots(slots), "cpus": workers}


def build_failure_analysis(cfg, tm, a):
    """Failure analysis on the GPU machine (simulators that run only there); free. Multi-task: one analysis per task."""
    name = name_ok("failure_analysis", a["name"])
    d = name_ok("data", a["data"])
    evals = [name_ok("eval", e) for e in a["evals"]]
    if not any((ROOT / "data" / d / f).exists() for f in ("demo.hdf5", "demo_lowdim.hdf5")):
        raise Refused(f"data {d} has no demo.hdf5 / demo_lowdim.hdf5 (the failure analysis needs demos with simulator states)")
    for e in evals:
        if not any((ROOT / "evals" / e / "rollouts").glob("*shard*.hdf5")):
            raise Refused(f"eval {e} has no recorded runs (yet: an eval's record appears when it has finished)")
    W = ROOT / "failure_analysis_ws" / name
    if W.exists():
        raise Refused(f"failure analysis {name} exists")
    fw = int(tm.get("failure_analysis_workers", 16))
    py = cfg.get("failure_analysis_python") or cfg["python"]
    tool = f"{cfg['code']}/agent/failure_analysis/run"
    if tm.get("failure_analysis_by_task"):
        body = (f"FAILURE_ANALYSIS_CUDA=$GPU {py} {cfg['code']}/agent/controller/failure_analysis_by_task.py --root {ROOT} --name {name} "
                f"--data {d} " + " ".join(f"--eval {e}" for e in evals) + f" --run {tool} --workers {fw}"
                + (" --rt10" if cfg["arch"] == "pi05" else ""))
        return body, {}, f"failure_analysis/{name}", {"slots": 0, "cpus": fw}
    links = [f"mkdir -p {W}/results/data {W}/results/evals", f"ln -s {ROOT}/data/{d} {W}/results/data/{d}"]
    links += [f"ln -s {ROOT}/evals/{e} {W}/results/evals/{e}" for e in evals]
    ev = " ".join(f"--eval {e}" for e in evals)
    body = (" && ".join(links) + f" && cd {W} && FAILURE_ANALYSIS_CUDA=$GPU {py} {tool} {name} --data {d} {ev} --workers {fw} "
            f"&& mkdir -p {ROOT}/failure_analysis && cp -r {W}/results/failure_analysis/{name} {ROOT}/failure_analysis/")
    return body, {}, f"failure_analysis/{name}", {"slots": 0, "cpus": fw}


def build_select(cfg, tm, a):
    """A data set made of chosen demos of another (links, no copy); free."""
    name, src = name_ok("data", a["name"]), name_ok("data", a["source"])
    if taken("data", name):
        raise Refused(f"data {name} exists")
    idx = sorted(set(int(i) for i in a["episodes"]))
    have = episodes_of(src)
    if not idx or idx[0] < 0 or idx[-1] >= have:
        raise Refused(f"episodes must be indices 0..{have - 1} of {src}")
    out = ROOT / "data" / name
    spec = ",".join(map(str, idx))
    lr_src = ROOT / "data" / src / "lerobot" / "meta" / "info.json"
    tf = tm.get("train_file", "demo.hdf5")
    if tm.get("trainer") == "pi05":   # links to the chosen RoboTwin-layout episodes (+ demo.hdf5)
        body = (f"rm -rf {out} && mkdir -p {out} && python3 {cfg['code']}/agent/controller/rt10_select.py "
                f"{ROOT}/data/{src} {spec} {out}")
        return body, {}, f"data/{name}", {"slots": 0, "cpus": 1}
    if (ROOT / "data" / src / "demo.hdf5").exists() and not (tf == "lerobot" and lr_src.exists()):
        body = f"mkdir -p {out} && {helper(cfg, 'mix.py')} {out}/demo.hdf5 {ROOT}/data/{src}/demo.hdf5@{spec} --stats {out}/demo_stats.json"
        if tf == "abc" and (ROOT / "data" / src / "abc" / "train_sim").is_dir():
            body += (f" && {cfg['python']} -m benchmarks.abc_sim.select_episodes "
                     f"{ROOT}/data/{src}/abc {out}/abc --keep {spec} --stats {out}/demo_stats.json")
            prep = ""
        elif tf.endswith(".hdf5") and tf != "demo.hdf5":   # e.g. the rendered images: the same demos, no re-render
            body += f" && {helper(cfg, 'mix.py')} {out}/{tf} {ROOT}/data/{src}/{tf}@{spec}"
            prep = ""
        else:
            prep = prepare_cmds(cfg, out)
            body += f" && {prep}" if prep else ""
        return body, {}, f"data/{name}", {"slots": gpu_slots("one" if prep else "none"), "cpus": 2}
    if tm.get("trainer") == "robotwin":   # a folder of links to the chosen native episodes
        body = (f"rm -rf {out} && mkdir -p {out} && {helper(cfg, 'rt_select.py')} {ROOT}/data/{src}/native {spec} "
                f"{out}/native {cfg['task']}")
        return body, {}, f"data/{name}", {"slots": 0, "cpus": 1}
    if lr_src.exists():   # e.g. the official LeRobot data
        body = (f"mkdir -p {out} && {helper(cfg, 'lerobot_select.py', cfg['policy_python'])} "
                f"{ROOT}/data/{src}/lerobot {out}/lerobot --keep {spec} --stats {out}/demo_stats.json")
        return body, {}, f"data/{name}", {"slots": 0, "cpus": 2}
    raise Refused(f"data {src} has nothing to select from")


def parse_data(items) -> list[tuple[str, int]]:
    """["D1", "D2:500"] -> [(D1, 0), (D2, 500)]: a data name, optionally with how many of its demos to use (first N)."""
    out = []
    for it in items:
        n, _, k = str(it).partition(":")
        if k and not k.isdigit():
            raise Refused(f"data item {it!r}: NAME or NAME:N (the first N demos)")
        out.append((name_ok("data", n), int(k or 0)))
    return out


def episodes_of(d: str) -> int:
    """Number of demos in data set D: its demo_stats.json (collect / select / setup) or its LeRobot meta."""
    s = read(ROOT / "data" / d / "demo_stats.json", {})
    if s.get("num_demos") is not None:
        return int(s["num_demos"])
    info = read(ROOT / "data" / d / "lerobot" / "meta" / "info.json", {})
    if info.get("total_episodes") is not None:
        return int(info["total_episodes"])
    raise Refused(f"the size of data set {d} is not known (yet)")


def frames_of(d: str):
    s = read(ROOT / "data" / d / "demo_stats.json", {})
    if s.get("num_frames") is not None:
        return int(s["num_frames"])
    info = read(ROOT / "data" / d / "lerobot" / "meta" / "info.json", {})
    return info.get("total_frames")


def build_train(cfg: dict, tm: dict, a: dict, L: dict, J: Path):
    """Train the run's policy: the benchmark's official recipe on the chosen data mix, at the official length or,
    with --probe, at any length S up to max_len_mult times it (every step-based schedule set to S). Charged its steps."""
    name = name_ok("run", a["name"])
    if taken("runs", name):
        raise Refused(f"run {name} exists")
    if a.get("options") or a.get("from") or (a.get("steps") and not a.get("probe")):
        raise Refused("the policy network and its training recipe are fixed in this run: train takes only --data, "
                      "--seed, and --probe [--steps S]")
    rt_tasks = {}
    if tm.get("trainer") == "pi05":   # multi-task RoboTwin: D[:N][@task1+task2] (N = first N per task)
        items = []
        for it in a.get("data") or []:
            base, _, tl = str(it).partition("@")
            tl = [t for t in tl.split("+") if t]
            bad = [t for t in tl if t not in RT10_TASKS]
            if bad:
                raise Refused(f"data item {it!r}: unknown tasks {bad} (tasks: {', '.join(RT10_TASKS)})")
            items.append(base)
            rt_tasks[base.partition(":")[0]] = tl
        data = parse_data(items)
    else:
        data = parse_data(a.get("data") or [])
    if not data:
        raise Refused("--data is needed")
    file = tm.get("train_file", "demo.hdf5")
    for d, _ in data:
        if not (ROOT / "data" / d / file).exists():
            raise Refused(f"data {d} has no {file} (yet)")
    total = 0
    for d, k in data:
        have = episodes_of(d)
        if k > have:
            raise Refused(f"data {d} has only {have} demos ({d}:{k} asked)")
        total += k or have
    cap = int(cfg.get("max_train_demos") or 0)
    if cap and total > cap:
        raise Refused(f"a training uses at most {cap} demonstrations; this mix has {total}. "
                      "Choose which to keep with D:N (the first N of D) or `fx select`.")
    a["episodes"] = total
    fr = [frames_of(d) if not k else None for d, k in data]
    if all(f is not None for f in fr):
        a["frames"] = int(sum(fr))
    stock = int(tm["stock_steps"])
    probe = bool(a.get("probe"))
    spe = int(tm.get("steps_per_epoch", 1))
    if probe:   # the official recipe with its length set to S steps, charged S
        steps = int(a.get("steps") or round(stock * float(tm.get("probe_frac", 0.25)) / spe) * spe)
        mult = int(cfg.get("max_len_mult") or 5)
        if not 0 < steps <= mult * stock:
            raise Refused(f"training length must be 1..{mult * stock} steps ({mult}x the official {stock})")
    else:
        steps = stock
    if steps < spe or steps % spe:
        raise Refused(f"steps must be a positive multiple of {spe}")
    left = L["steps_total"] - L["steps_used"]
    if steps > left:
        raise Refused(f"training budget: {steps} steps needed, {left} left")
    out = ROOT / "runs" / name
    seed = int(a.get("seed", 101))
    charge, output = {"steps": steps}, f"runs/{name}"
    if tm.get("trainer") == "pi05":
        specs = [str(ROOT / "data" / d) + (f":{k}" if k else "") + ("@" + "+".join(rt_tasks[d]) if rt_tasks.get(d) else "")
                 for d, k in data]
        train = (f"{cfg['policy_python']} {cfg['code']}/policies/train.py --policy pi05 --data {q(','.join(specs))} "
                 f"--out {out} --steps {steps} --seed {seed}")
        res = {"slots": gpu_slots(tm.get("train_slots", "whole")), "cpus": int(tm.get("train_cpus", 2))}
        return f"rm -rf {out} && mkdir -p {out} && {train} > {out}/train.log 2>&1", charge, output, res
    hdf5 = file.endswith(".hdf5")
    pre = ""
    if any(k for _, k in data) and not hdf5 and tm.get("trainer") != "robotwin":
        # D:N on the other formats (LeRobot sets, ACT episode folders): the first N demos of D become a data set of
        # their own, made in this job exactly as `fx select NEW --from D --episodes 0-(N-1)` makes it (an existing
        # D.firstN is reused; otherwise D.firstN.RUN, so trainings never race on it)
        subs = []
        for d, k in data:
            if not k:
                subs.append((d, 0))
                continue
            sub = f"{d}.first{k}"
            if not (NAME.match(sub) and (ROOT / "data" / sub / file).exists()
                    and read(ROOT / "data" / sub / "demo_stats.json", {}).get("num_demos") == k):
                sub = f"{d}.first{k}.{name}"
                if not NAME.match(sub):
                    raise Refused(f"{d}:{k}: names too long for the subset data set; use `fx select` first")
                if (ROOT / "data" / sub).exists():   # left by an earlier, failed training of this name
                    import shutil
                    shutil.rmtree(ROOT / "data" / sub, ignore_errors=True)
                sel = build_select(cfg, tm, {"name": sub, "source": d, "episodes": list(range(k))})[0]
                pre += f"rm -rf {ROOT / 'data' / sub} && {{ {sel}; }} && "
            subs.append((sub, 0))
        data = subs
    if tm.get("always_with") and hdf5:
        raise Refused("always_with (fixed extra training data) is implemented for LeRobot data sets only")
    if not hdf5 or (len(data) == 1 and not data[0][1]):
        # always_with: official data trained alongside the agent's in every run
        dataset, mix = ",".join([str(ROOT / "data" / d / file) for d, _ in data] + list(tm.get("always_with") or [])), pre
        dataset = tm.get("data_prefix", "") + dataset
    else:
        dataset = out / "mix.hdf5"
        mix = (f"{helper(cfg, 'mix.py')} {dataset} "
               + " ".join(f"{ROOT / 'data' / d / file}" + (f":{k}" if k else "") for d, k in data) + " && ")
    every, n_auto = int(a.get("eval_every") or 0), int(a.get("eval_n") if a.get("eval_n") is not None else 50)
    if tm.get("auto_eval") is False:   # a training that holds every GPU: evaluate saved checkpoints with fx eval
        every, n_auto = 0, 0
    if not 0 <= n_auto <= 200:
        raise Refused("eval_n must be 0..200")
    o = " ".join(f"--opt {q(f'{k}={v}')}" for k, v in (tm.get("recipe") or {}).items())
    if tm.get("trainer") == "robotwin":
        specs = [str(ROOT / "data" / d / "native") + (f":0-{k - 1}" if k else "") for d, k in data]
        if probe and steps % 2:
            raise Refused("RoboTwin probes run an even number of epochs")
        train = (f"CUDA_VISIBLE_DEVICES=$GPU {cfg['policy_python']} {cfg['code']}/policies/dp_robotwin/train.py "
                 f"--task {cfg['task']} --data {q(','.join(specs))} --out {out} --seed {seed} "
                 f"--expect {total}" + (f" --epochs {steps}" if probe else ""))
        res = {"slots": gpu_slots(tm.get("train_slots", "one")), "cpus": int(tm.get("train_cpus", 6))}
        if not n_auto:
            return f"rm -rf {out} && mkdir -p {out} && {train} > {out}/train.log 2>&1", charge, output, res
        # automatic evals as for every other trainer: the last checkpoint and, with --eval-every, each saved one at a
        # multiple of it (RoboTwin DP saves every 300 epochs; steps are epochs here)
        return autoeval_body(cfg, tm, J, out, name, "", train, steps, every, n_auto), charge, output, res
    train = (f"{cfg['policy_python']} {cfg['code']}/policies/train.py --policy {cfg['arch']} --data {dataset} --out {out} "
             f"--steps {steps} --seed {seed} {o} {tm.get('train_args', '')}")
    tnp = str(cfg.get("train_num_processes", 1) or 1)   # N or "auto" (= the GPUs of the slot the job gets)
    if tnp == "auto" or int(tnp) > 1:   # one training on several GPUs (data parallel; same effective batch)
        train += f" --opt _num_processes={tnp}"
    res = {"slots": gpu_slots(tm.get("train_slots", "one")), "cpus": int(tm.get("train_cpus", 2))}
    out.parent.mkdir(parents=True, exist_ok=True)
    if not n_auto:
        return f"rm -rf {out} && mkdir -p {out} && {mix}{train} > {out}/train.log 2>&1", charge, output, res
    return autoeval_body(cfg, tm, J, out, name, mix, train, steps, every, n_auto), charge, output, res


def autoeval_body(cfg: dict, tm: dict, J: Path, out: Path, name: str, mix: str, train: str, steps: int, every: int,
                  n_auto: int) -> str:
    """The training command with autoeval.py beside it: each checkpoint it should evaluate goes through eval_one.sh."""
    workers = int(tm.get("auto_eval_workers", 8))
    # automatic evals are not reserved for the whole training: they last minutes and use the machine's headroom
    J.mkdir(parents=True, exist_ok=True)
    (J / "eval_one.sh").write_text(
        # REC ($3): episodes that also keep frames (autoeval.py: the last checkpoint's first 50, 0 for --eval-every ones);
        # every automatic eval keeps the low-dimensional record of all its episodes
        f"#!/usr/bin/env bash\nset -o pipefail\nCK=$1; OUT=$2; REC=${{3:-0}}\n{env_line(cfg)}\nmkdir -p $OUT\n"
        + policy_eval_cmd(cfg, "$CK", "$OUT/eval.json", "dev", n_auto, 0, "$REC", workers, None) + "\n")
    return (f"rm -rf {out} && mkdir -p {out} && {mix}{{ {train} > {out}/train.log 2>&1 & TP=$!; "
            f"python3 {cfg['code']}/agent/controller/autoeval.py --root {ROOT} --run {name} --pid $TP "
            f"--every {every or 0} --last {steps} --record {min(n_auto, 50)} --script {J}/eval_one.sh --name auto_{name} > {J}/autoeval.log 2>&1; "
            f"wait $TP; }}")


def build_eval(cfg, tm, kind, a, L, J):
    """A development evaluation (free) or an official submission on the hidden held-out scenes (one of the budget's)."""
    if kind == "submit":
        # any saved checkpoint of any training the agent ran (full or probe) may be submitted
        src = source_run(a["run"])
        if str(a.get("step", "last")) == "last" and src and src.get("status") != "done":
            raise Refused(f"run {a['run']} has not finished: name a saved step instead of last")
        if str(a.get("step", "last")) != "last" and int(a["step"]) not in (checkpoints(a["run"]) or []):
            raise Refused(f"run {a['run']} has no checkpoint at step {a['step']}")
    if a.get("n_action_steps") is not None and cfg["arch"] not in CHUNKED:
        raise Refused(f"--n-action-steps applies to action-chunking policies only (not {cfg['arch']})")
    path = ckpt(a["run"], a.get("step", "last"))
    nas = a.get("n_action_steps")
    min_k, max_k = int(tm.get("min_n_action_steps", 1)), int(tm.get("max_n_action_steps", 200))
    if nas is not None and not min_k <= int(nas) <= max_k:
        raise Refused(f"n_action_steps must be {min_k}..{max_k}")
    if nas is not None and not {"opt", "n-action-steps"} & set(caps(cfg, "eval_flags")):
        raise Refused("--n-action-steps is not available for this benchmark's eval")
    res = {"slots": gpu_slots(tm.get("submit_gpu" if kind == "submit" else "policy_eval_gpu",
                                      tm.get("policy_eval_gpu", "none"))), "cpus": 0}
    if kind == "eval":
        name = name_ok("eval", a["name"])
        if name.startswith("auto_"):
            raise Refused("eval names starting with auto_ are the automatic evals'")
        if taken("evals", name):
            raise Refused(f"eval {name} exists")
        n, start, rec = int(a.get("n", 100)), int(a.get("start", 0)), int(a.get("record", 0))
        if not (1 <= n <= 2000 and 0 <= start and 0 <= rec <= min(n, 500)):
            raise Refused("eval needs 1 <= n <= 2000, start >= 0, 0 <= record <= min(n, 500)")
        out = ROOT / "evals" / name
        workers = max(1, min(n, int(tm.get("eval_workers", 16))))
        res["cpus"] = workers
        cmd = policy_eval_cmd(cfg, path, f"{out}/eval.json", "dev", n, start, rec, workers, nas)
        return f"rm -rf {out} && mkdir -p {out} && " + cmd, {}, f"evals/{name}", res
    if L["submissions_used"] >= L["submissions_total"]:
        raise Refused("no evaluation submissions left")
    L["submissions_used"] += 1
    out = ROOT / "heldout" / J.name
    workers = int(tm.get("submit_workers", tm.get("eval_workers", 16)))
    res["cpus"] = workers
    cmd = policy_eval_cmd(cfg, path, f"{out}/eval.json", cfg.get("heldout_split", "heldout"), int(cfg.get("heldout_n", 200)),
                           0, 0, workers, nas)
    # heldout stays success-only: whatever an adapter may have recorded is removed (eval.json is all heldout/JOB keeps)
    clean = f"rm -rf {out}/rollouts {out}/eval_steps {out}/eval_record {out}/eval_videos {out}/frames*"
    return f"mkdir -p {out} && {{ {cmd}; RC=$?; {clean}; exit $RC; }}", {"submissions": 1}, f"heldout/{J.name}", res


def build_video(cfg, tm, a):
    """Stills (a contact sheet and key frames, viewable as images) and an mp4 of one recorded episode; free."""
    name = name_ok("video", a["name"])
    src, labels = a["source"], ""
    if src.startswith("evals/"):
        h5, key, kind_src = ROOT / "evals" / name_ok("eval", src[6:]) / "rollouts", f"ep_{int(a['seed'])}", "eval"
        if (cfg.get("caps") or {}).get("eval_records") == "robotwin_steps":
            key = f"data/demo_{int(a['seed'])}"
    elif src.startswith("data/"):
        dd, k = ROOT / "data" / name_ok("data", src[5:]), int(a["index"])
        h5, key, kind_src = dd / "demo.hdf5", f"data/demo_{k}", "demo"
        if (dd / "rt_raw" / "index.json").exists():   # multi-task RoboTwin: demo K = rt_raw/index.json[K], a native
            index = read(dd / "rt_raw" / "index.json", [])   # RoboTwin episode with its camera frames
            if not 0 <= k < len(index):
                raise Refused(f"data {src[5:]} has demos 0..{len(index) - 1}")
            t_, _, i_ = index[k]
            labels = f" --labels {dd}/demo.hdf5:data/demo_{k}" if (dd / "demo.hdf5").exists() else ""
            h5, key = dd / "rt_raw" / t_ / "demo_clean" / "data" / f"episode{int(i_)}.hdf5", "/"
        elif tm.get("train_file") == "lerobot" and (dd / "lerobot" / "meta" / "info.json").exists():
            h5, key = dd / "lerobot", None   # LeRobot demos (SimScale): episode K's frames from the set's videos
        elif tm.get("demo_videos") is False:
            raise Refused("videos of demos are not available for this benchmark (videos of evaluations are)")
    elif src.startswith("checks/"):
        h5, key, kind_src = ROOT / "checks" / name_ok("check", src[7:]) / "check.hdf5", f"data/ep_{int(a['seed'])}", "demo"
    else:
        raise Refused("video source must be data/<name>, evals/<name> or checks/<job>")
    if not h5.exists():
        raise Refused(f"{h5.relative_to(ROOT)} not found (record the episodes first)")
    frames = ",".join(str(int(x)) for x in (a.get("frames") or []))
    opts = (f" --stride {int(a.get('stride', 2))}" + (f" --frames {frames}" if frames else "")
            + (f" --every {int(a['every'])}" if a.get("every") else ""))
    sv = tm.get("stills") or {}
    how = sv.get(kind_src) or sv.get("demo") or "render"
    if how == "render":   # MuJoCo episodes: the policy's cameras at their training size + a third-person view
        view = (f" --render {sv.get('cameras', 'agentview:256,robot0_eye_in_hand:256')} --third {sv.get('third', 'frontview:384')}"
                + (f" --assets {sv['assets']}" if sv.get("assets") else ""))
    else:                 # stored frames, e.g. "images:head_camera,left_camera,right_camera|front_camera"
        keys, _, third = how.partition(":")[2].partition("|")
        view = f" --images {keys}" + (f" --third-key {third}" if third else "")
    what = (f"--lerobot {h5} --episode {int(a['index'])}" if src.startswith("data/") and key is None
            else f"--h5 {h5} --key {key}{labels}")
    body = (f"mkdir -p {ROOT}/videos && {cfg['python']} {cfg['code']}/agent/controller/stills.py {what} "
            f"--out {ROOT}/videos/{name}{view}{opts}")
    return body, {}, f"videos/{name}", {"slots": gpu_slots("one"), "cpus": 1}


def build_visibility(cfg, tm, a):
    """Visibility report (agent/visibility/run.py): per policy camera and object, pixels, share hidden and in-view
    rate, rendered from the recorded states of demos, a recorded evaluation or a recorded code check; free.
    run.json task_meta.visibility: setting, backend, cameras ("cam:SIZE,..."), and optionally opts {key: value}, frame_keys
    {cam: path}, python, gpu (GPU slots: none | one), workers."""
    vc = tm.get("visibility") or {}
    if not all(vc.get(k) for k in ("setting", "backend", "cameras")):
        raise Refused("the visibility report is not available for this benchmark")
    name = name_ok("visibility", a["name"])
    if taken("visibility", name):
        raise Refused(f"visibility {name} exists")
    if a.get("data"):
        d = ROOT / "data" / name_ok("data", a["data"])
        if not any((d / f).exists() for f in ("demo.hdf5", "demo_lowdim.hdf5")):
            raise Refused(f"data {a['data']} has no demo.hdf5 / demo_lowdim.hdf5")
        src = f"--data {d}"
    elif a.get("eval"):
        d = ROOT / "evals" / name_ok("eval", a["eval"]) / "rollouts"
        if not any(d.glob("*shard*.hdf5")):
            raise Refused(f"eval {a['eval']} has no recorded runs (yet: an eval's record appears when it has finished)")
        src = f"--eval {d}"
    elif a.get("check"):
        f = ROOT / "checks" / name_ok("check", a["check"]) / "check.hdf5"
        if not f.exists():
            raise Refused(f"code check {a['check']} has no recorded episodes (run it with --record K)")
        src = f"--check {f}"
    else:
        raise Refused("visibility needs --data D, --eval E or --check JOB")
    out = ROOT / "visibility" / name
    workers = max(1, int(vc.get("workers", 4)))
    opts = ("".join(f" --{k.replace('_', '-')} {int(a[k])}" for k in ("stride", "episodes") if a.get(k) is not None)
            + (f" --seeds {','.join(str(int(x)) for x in a['seeds'])}" if a.get("seeds") else "")
            + (f" --objects {q(a['objects'])}" if a.get("objects") else "")
            + "".join(f" --opt {q(f'{k}={v}')}" for k, v in (vc.get("opts") or {}).items())
            + "".join(f" --frame-key {q(f'{k}={v}')}" for k, v in (vc.get("frame_keys") or {}).items()))
    py = vc.get("python") or cfg.get("failure_analysis_python") or cfg["python"]
    body = (f"rm -rf {out} && mkdir -p {out} && {py} {cfg['code']}/agent/visibility/run.py --setting {q(vc['setting'])} "
            f"--backend {q(vc['backend'])} --cams {q(vc['cameras'])} {src} --name {name} --workers {workers} --out {out}{opts}")
    return body, {}, f"visibility/{name}", {"slots": gpu_slots(vc.get("gpu", "none")), "cpus": workers}


# ---------------------------------------------------------------- commands
@locked
def submit(kind: str, args: dict) -> str:
    if kind not in JOB_TYPES:
        raise Refused(f"unknown job type {kind}")
    L = ledger()
    jid = f"{len(list((ROOT / 'jobs').glob('*'))) + 1:04d}_{kind}"
    J = ROOT / "jobs" / jid
    body, charge, output, res = build(kind, args, L, J)
    cfg = run_cfg()
    if cfg.get("renderer_jobs") and kind in ("code_check", "collect", "eval", "submit", "failure_analysis", "video",
                                             "visibility"):
        res["renderers"] = max(1, int(res.get("cpus") or 1))   # one renderer per simulation process
    if cfg.get("gpus"):
        res["gpus"] = list(cfg["gpus"])
    L["demos_used"] += charge.get("demos", 0)
    L["steps_used"] += charge.get("steps", 0)
    J.mkdir(parents=True, exist_ok=True)
    (J / "run.sh").write_text(f"#!/usr/bin/env bash\nset -o pipefail\n{env_line(cfg)}\n{body}\n")
    write(J / "job.json", {"id": jid, "type": kind, "args": args, "charge": charge, "output": output,
                           "resources": res, "status": "queued", "created": time.time()})
    write(ROOT / "ledger.json", L)
    return jid


@locked
def kill(jid: str) -> str:
    J = ROOT / "jobs" / jid
    job = read(J / "job.json")
    if not job:
        return f"no job {jid}"
    if job["status"] == "queued":
        job["status"] = "killed"
        job["ended"] = time.time()
        refund(job)
    elif job["status"] == "running":
        try:
            os.killpg(int(job["pid"]), signal.SIGTERM)
        except (ProcessLookupError, KeyError, PermissionError):
            pass
        job["kill_requested"] = True
    else:
        return f"{jid} already {job['status']}"
    write(J / "job.json", job)
    return f"{jid}: {job['status']}{' (stopping)' if job.get('kill_requested') else ''}"


def steps_done(job: dict) -> int:
    """Training steps a train job has run, from its trainer's log (robomimic: "Train Epoch E"; LeRobot: "step:12K")."""
    log = ROOT / job["output"] / "train.log"
    if not log.exists():
        return 0
    text = log.read_text(errors="ignore")
    spe = int(run_cfg()["task_meta"].get("steps_per_epoch", 100))
    rm = [int(x) for x in re.findall(r"^Train Epoch (\d+)", text, re.M)]
    if rm or "robomimic" in text[:20000]:
        # robomimic prints "Train Epoch E" after each epoch; inside an epoch, a progress bar "| s/spe ["
        tail = text[text.rfind("Train Epoch"):] if rm else text
        bar = [int(x) for x, n in re.findall(r"\|\s*(\d+)/(\d+) \[", tail) if int(n) == spe]
        return (max(rm) if rm else 0) * spe + (max(bar) if bar else 0)
    lr = []
    for num, k in re.findall(r"step:\s*(\d+(?:\.\d+)?)([KM]?)", text):
        lr.append(int(float(num) * {"": 1, "K": 1000, "M": 1_000_000}[k]))
    if not lr:   # LeRobot's progress bar: "Training: 85%|...| 17/20 ["
        lr = [int(x) for x in re.findall(r"Training:[^|]*\|[^|]*\|\s*(\d+)/\d+", text)]
    if not lr and int(job["charge"].get("steps", 0)):   # ACT epoch loops (tqdm over the charged epochs: "| 134/6000 [")
        total = int(job["charge"]["steps"])
        lr = [int(x) for x, n in re.findall(r"\|\s*(\d+)/(\d+) \[", text) if int(n) == total]
    if not lr:   # openpi's progress log: "Progress on: 2.33kit/60.0kit"
        for num, k in re.findall(r"Progress on: ([\d.]+)(k?)it/[\d.]+k?it", text):
            lr.append(int(float(num) * (1000 if k else 1)))
    if not lr:   # ABC-DiT's progress log: "step   1000 loss 0.1234 ..."
        lr = [int(x) for x in re.findall(r"^step\s+(\d+)\s+loss\s+", text, re.M)]
    return min(max(lr), int(job["charge"].get("steps", 0)) or max(lr)) if lr else 0


def refund(job: dict) -> None:
    """Give back what a job did not use: a train's unrun steps, a collect's unwritten demos, an unscored submission."""
    L = ledger()
    c = job.get("charge", {})
    if job["type"] == "train" and c.get("steps"):
        back = max(0, c["steps"] - steps_done(job))
        L["steps_used"] -= back
        job["refund"] = {"steps": back}
    if job["type"] == "collect" and c.get("demos"):
        stats = read(ROOT / job["output"] / "demo_stats.json", {})
        back = max(0, c["demos"] - int(stats.get("num_demos", 0)))   # only kept demos are charged
        L["demos_used"] -= back
        job["refund"] = {"demos": back}
    if job["type"] == "submit" and job["status"] != "done":
        L["submissions_used"] -= 1
        job["refund"] = {"submissions": 1}
    write(ROOT / "ledger.json", L)


def auto_evals(job: dict) -> list[tuple[int, str]]:
    name = job["output"].split("/", 1)[1]
    out = []
    for p in (ROOT / "evals").glob(f"auto_{name}_s*/eval.json"):
        r = read(p, {})
        if r.get("n"):
            out.append((int(p.parent.name.rsplit("_s", 1)[1]), f"{r['successes']}/{r['n']}"))
    return sorted(out)


def heldout_result(s: dict, sf: str | None, task: str) -> dict:
    """What an official submission returns to the agent, the same on every benchmark: the totals and
    the success of every held-out episode by its index (0..n-1, in the held-out set's order) and task, per task too. Never
    the hidden held-out seeds, nor recordings, states, actions, lengths or failure reasons. sf: the run's success_field
    (ALOHA: "strict"), which then decides success."""
    rows = s.get("per_episode") or s.get("episodes") or []
    rows = [e for e in rows if isinstance(e, dict)]
    def name(e: dict) -> str:   # the task as dev evals name it: its name, else its id (LIBERO "0".."9"), else the run's
        return str(e["task"]) if isinstance(e.get("task"), str) else str(e["task_id"]) if "task_id" in e else task
    if rows and all("seed" in e for e in rows):   # held-out order: task by task (as first listed), each in seed order
        first: dict = {}
        for e in rows:
            first.setdefault(name(e), len(first))
        rows = sorted(rows, key=lambda e: (first[name(e)], int(e["seed"])))
    eps = [{"episode": i, "task": name(e), "success": bool(e.get(sf, e.get("success")) if sf else e.get("success"))}
           for i, e in enumerate(rows)]
    n = s.get("n", s.get("num_trials"))
    k = s.get(f"{sf}_successes") if sf else s.get("successes", s.get("num_success"))
    if n is None:
        n = len(eps)
    if k is None:
        k = sum(e["success"] for e in eps)
    per_task: dict = {}
    for e in eps:
        pt = per_task.setdefault(e["task"], {"n": 0, "successes": 0})
        pt["n"] += 1
        pt["successes"] += int(e["success"])
    if not eps:
        per_task = {task: {"n": n, "successes": k}}
    return {"n": n, "successes": k, "success_rate": round(k / n, 4) if n else 0.0, "per_task": per_task,
            "per_episode": eps}


def result(job: dict) -> dict:
    out = ROOT / job["output"]
    if job["type"] in ("code_check", "collect"):
        s = read(out / ("check_stats.json" if job["type"] == "code_check" else "demo_stats.json"), {})
        r = {k: s.get(k) for k in ("num_demos", "num_frames", "attempts", "successes", "success_rate", "failure_counts",
                                   "failed_steps", "recorded_episodes", "perturbed_attempts", "perturbed_successes",
                                   "summary")
             if k in s}
        qa = read(out / "demo_qa.json")
        if qa:
            r["qa"] = qa.get("summary")
        return r
    if job["type"] == "train":
        cks = checkpoints(job["output"].split("/", 1)[1]) if out.exists() else {}
        r = {"checkpoints": sorted(cks), "episodes": job["args"].get("episodes")}
        log = ROOT / "jobs" / job["id"] / "log"
        m = re.findall(r"mixed (\d+) demos, (\d+) frames", log.read_text(errors="ignore") if log.exists() else "")
        if m:
            r["frames"] = int(m[-1][1])
        elif job["args"].get("frames") is not None:
            r["frames"] = job["args"]["frames"]
        elif len(job["args"].get("data") or []) == 1 and ":" not in str(job["args"]["data"][0]):
            r["frames"] = frames_of(str(job["args"]["data"][0]))
        auto = auto_evals(job)
        if auto:
            r["auto_evals"] = {str(s): v for s, v in auto}
        return r
    if job["type"] == "submit":   # result.json in the agent's results/heldout/JOB/ (fx status writes it)
        cfg = run_cfg()
        s = read(out / "eval.json", {})
        r = heldout_result(s, cfg.get("success_field"), str(cfg.get("task")))
        if "summary" in s:
            r["summary"] = s["summary"]
        return dict(r, num_trials=r["n"], num_success=r["successes"])   # + the names the drivers read
    if job["type"] in ("eval", "submit"):
        s = read(out / "eval.json", {})
        r = {"num_trials": s.get("n", s.get("num_trials")), "num_success": s.get("successes", s.get("num_success")),
             "success_rate": s.get("success", s.get("success_rate"))}
        sf = run_cfg().get("success_field")   # e.g. ALOHA: the strict check (completed and held at the end) is the goal
        if sf:
            r["official_num_success"] = r["num_success"]
            r["num_success"] = s.get(f"{sf}_successes")
            r["success_rate"] = s.get(f"{sf}_success")
        if job["type"] == "eval" and s.get("by_furthest_stage"):
            r["by_furthest_stage"] = s.get("by_furthest_stage")
        if "summary" in s:
            r["summary"] = s["summary"]
        return r
    if job["type"] == "video":
        return {"video": job["output"], "exists": out.exists()}
    if job["type"] == "visibility":
        s = read(out / "summary.json", {})
        return {"visibility": job["output"], "episodes": len(s.get("episodes") or []), "flags": len(s.get("flags") or [])}
    return {}


@locked
def finish(jid: str) -> str:
    """Called by sched.py when a running job's process has ended (exitcode file or gone)."""
    J = ROOT / "jobs" / jid
    job = read(J / "job.json")
    if not job or job["status"] != "running":
        return "not running"
    code = (J / "exitcode").read_text().strip() if (J / "exitcode").exists() else ""
    job["exitcode"] = int(code) if code.lstrip("-").isdigit() else -1
    job["status"] = "killed" if job.get("kill_requested") else ("done" if job["exitcode"] == 0 else "failed")
    job["ended"] = time.time()
    try:
        job["result"] = result(job)
    except Exception as e:  # noqa: BLE001
        job["result"] = {"error": f"{type(e).__name__}: {e}"}
    if job["status"] != "done" or job["type"] == "collect":   # a collect is charged only for the demos it kept
        refund(job)
    write(J / "job.json", job)
    return job["status"]


def progress(job: dict) -> str:
    J = ROOT / "jobs" / job["id"]
    if job["type"] == "train":
        auto = auto_evals(job)
        return (f"{steps_done(job)}/{job['charge']['steps']} steps"
                + ("; auto evals " + ", ".join(f"{s // 1000 if s >= 1000 else s}{'k' if s >= 1000 else ''} {r}" for s, r in auto) if auto else ""))
    if job["type"] in ("eval", "submit"):
        rows = sum(sum(1 for _ in p.open()) for p in (ROOT / job["output"]).glob("rows_*.jsonl"))
        return f"{rows} episodes"
    if job["type"] in ("collect", "code_check", "prepare"):
        log = J / "log"
        last = [l for l in log.read_text(errors="ignore").splitlines() if l.strip()][-1:] if log.exists() else []
        return (last[0][:120] if last else "")
    return ""


def status() -> dict:
    out = []
    for j in jobs():
        row = {k: j.get(k) for k in ("id", "type", "status", "gpu", "output", "args", "charge", "resources",
                                     "refund", "created", "started", "ended", "exitcode", "result")}
        if j["status"] == "running":
            try:
                row["progress"] = progress(j)
            except Exception:  # noqa: BLE001
                row["progress"] = ""
        out.append(row)
    cfg = run_cfg()
    return {"ledger": ledger(), "jobs": out, "run": {k: cfg.get(k) for k in ("run_id", "bench", "task", "arch")},
            "train_episodes": cfg["task_meta"].get("train_episodes"), "max_train_demos": cfg.get("max_train_demos"),
            "stopped": (ROOT / "STOPPED").exists()}


def main() -> None:
    global ROOT
    argv = sys.argv[1:]
    if argv[:1] == ["--root"]:
        ROOT = Path(argv[1])
        argv = argv[2:]
    cmd = argv[0]
    try:
        if cmd == "submit":
            if (ROOT / "STOPPED").exists():
                raise Refused("this run has ended")
            print(submit(argv[1], json.loads(argv[2])))
        elif cmd == "kill":
            print(kill(argv[1]))
        elif cmd == "finish":
            print(finish(argv[1]))
        elif cmd == "status":
            print(json.dumps(status(), indent=1))
        elif cmd == "ledger":
            print(json.dumps(ledger(), indent=1))
        elif cmd == "checkpoints":
            print(json.dumps({str(k): str(v.relative_to(ROOT)) for k, v in checkpoints(argv[1]).items()}))
        else:
            raise SystemExit(f"unknown command {cmd}")
    except Refused as e:
        print(f"REFUSED: {e}")
        raise SystemExit(2)
    except (KeyError, ValueError, TypeError, IndexError) as e:
        print(f"REFUSED: bad arguments ({type(e).__name__}: {e})")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
