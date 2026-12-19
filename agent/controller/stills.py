#!/usr/bin/env python3
"""Viewable stills (and an mp4) of one recorded episode, for agents that can open images but not play videos.

    stills.py --h5 FILE_OR_DIR --key KEY --out DIR [--frames t1,t2,...] [--every K] [--sheet 16] [--stride 2]
              (--render "cam:size,..." [--third cam:size] | --images key[,key...] [--third-key key])
              [--labels FILE:KEY]
    stills.py --lerobot DATASET_DIR --episode K --images cam[,cam...] [--third-key cam] --out DIR [same options]

Writes into DIR:
  sheet.png                 a contact sheet: --sheet frames evenly spaced over the episode (default 16, 4x4), each tile
                            the policy's camera view(s) side by side, labelled with the step (and demonstrator step)
  frames/t<step>_<cam>.png  key frames: every --every K steps and/or the --frames steps, each camera at its own
                            resolution (the policy's cameras at their training resolution; the third-person view larger)
  video.mp4                 the whole episode (every --stride steps), for people
Sources:
  --render   MuJoCo episodes (robosuite family): the episode's own model (`model_file`), states [time, qpos, qvel],
             rendered with the official-matching convention (collision geoms hidden, geomgroup[0] = 0), upright
  --images   stored frames: uint8 arrays (T, H, W, 3) under obs/<key>, or JPEG bytes (T,) (RoboTwin eval steps);
             a key may be a path inside the episode (RoboTwin native episodes: observation/head_camera/rgb)
  --lerobot  a LeRobot v3 data set (videos/observation.images.<cam>/...mp4): episode K's frames, decoded with PyAV
             (SimScale and other LeRobot-format demos)
KEY: data/demo_K, data/ep_SEED or ep_SEED / data/demo_SEED, or / (the file itself) (FILE_OR_DIR may be a folder of
shard files). --labels FILE:KEY reads step_names / step_index from another episode (e.g. demo.hdf5's data/demo_K for a
RoboTwin native episode file).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import h5py  # noqa: E402
import numpy as np  # noqa: E402


def find(h5: Path, key: str):
    for f in (sorted(h5.glob("*.hdf5")) if h5.is_dir() else [h5]):
        handle = h5py.File(f, "r")
        for k in (key, f"data/{key}", key.replace("data/", "")):
            if k in handle:
                return handle, handle[k]
        handle.close()
    raise SystemExit(f"{key} not found in {h5}")


def parse_cams(spec: str) -> list[tuple[str, int]]:
    out = []
    for item in [x for x in (spec or "").split(",") if x]:
        cam, _, size = item.partition(":")
        if "x" in size:   # WxH (e.g. ALOHA's 640x480 top camera)
            w, h = (int(v) for v in size.split("x"))
            out.append((cam, (w, h)))
        else:
            out.append((cam, int(size or 256)))
    return out


class Renderer:
    """MuJoCo renders of a recorded episode, one camera at a time at its own size."""

    def __init__(self, g, assets=""):
        import mujoco
        import re
        self.mj = mujoco
        task_attr = g.attrs.get("task")
        if isinstance(task_attr, bytes):
            task_attr = task_attr.decode()
        abc = False
        if "randomization_json" in g.attrs and task_attr:
            from benchmarks.abc_sim.common import TASKS as ABC_TASKS
            abc = task_attr in ABC_TASKS
        xml = None if abc else g.attrs["model_file"]
        if isinstance(xml, bytes):
            xml = xml.decode()
        self.opt = mujoco.MjvOption()
        if abc:
            from benchmarks.abc_sim.common import recorded_model
            self.model = recorded_model(g.attrs)
            self.opt.sitegroup[:] = 0
        elif not xml.lstrip().startswith("<"):   # a model file name (ALOHA: the ACT repo / gym-aloha asset XML in --assets)
            self.model = mujoco.MjModel.from_xml_path(os.path.join(assets, xml))
        else:
            assets = assets or os.environ.get("ROBOSUITE_ASSETS", "")   # e.g. the run's env_extra (LIBERO rows)
            if assets:   # mesh paths of the recording machine -> this machine's robosuite assets
                xml = re.sub(r'"[^"]*?/robosuite/models/assets/', f'"{assets}/', xml)
            if os.environ.get("LIBERO_ASSETS"):   # LIBERO scene meshes of the recording machine (e.g. ~/.cache/libero/assets)
                xml = re.sub(r'"[^"]*?/libero/assets/', f'"{os.environ["LIBERO_ASSETS"]}/', xml)
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from agent.failure_analysis.recorded_scene import local_assets
            self.model = mujoco.MjModel.from_xml_string(local_assets(xml))
            self.opt.geomgroup[0] = 0            # collision meshes hidden, as in the official robosuite frames
        # offscreen framebuffer must hold the largest render (LIBERO models ship 480 px; the third view asks 512)
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, 1024)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, 1024)
        self.data = mujoco.MjData(self.model)
        self.states = g["states"][()]
        self.renderers = {}

    def __len__(self):
        return len(self.states)

    def has(self, cam):
        return self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_CAMERA, cam) >= 0

    def frame(self, t, cam, size):
        m, d, s = self.model, self.data, self.states[t]
        d.time = s[0]
        d.qpos[:] = s[1:1 + m.nq]
        d.qvel[:] = s[1 + m.nq:1 + m.nq + m.nv]
        self.mj.mj_forward(m, d)
        w, h = size if isinstance(size, tuple) else (size, size)
        r = self.renderers.get((w, h)) or self.renderers.setdefault((w, h), self.mj.Renderer(m, h, w))
        r.update_scene(d, camera=cam, scene_option=self.opt)
        return r.render()


class Stored:
    """Frames stored in the episode: (T, H, W, 3) uint8 arrays or JPEG bytes."""

    def __init__(self, g):
        self.g = g
        self.obs = g["obs"] if "obs" in g else g

    def __len__(self):
        k = next(iter(self.obs))
        return len(self.obs[k])

    def has(self, key):
        return key in self.obs

    def frame(self, t, key, size=None):
        import cv2
        x = self.obs[key][t]
        if self.obs[key].dtype == object or self.obs[key].dtype.kind == "S" or x.ndim == 1:   # JPEG bytes
            img = cv2.imdecode(np.frombuffer(bytes(x), np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
        else:
            img = np.asarray(x)
        return np.ascontiguousarray(img)


class LeRobotEpisode:
    """Episode K of a LeRobot v3 data set: each camera's frames decoded from its mp4 between the episode's from/to
    timestamps (meta/episodes/*.parquet)."""

    def __init__(self, root: Path, episode: int):
        import pyarrow.parquet as pq
        rows = [r for f in sorted((root / "meta" / "episodes").glob("*/*.parquet"))
                for r in pq.read_table(f).to_pylist() if int(r["episode_index"]) == int(episode)]
        if not rows:
            raise SystemExit(f"episode {episode} not found in {root}")
        self.row, self.root = rows[0], root
        self.info = json.loads((root / "meta" / "info.json").read_text())
        self.fps = float(self.info["fps"])
        self.n = int(self.row["length"])
        self.cache: dict[str, list] = {}
        self.attrs = {}

    def __len__(self):
        return self.n

    def key(self, cam):
        return cam if cam.startswith("observation.images.") else f"observation.images.{cam}"

    def has(self, cam):
        return f"videos/{self.key(cam)}/from_timestamp" in self.row

    def _decode(self, cam):
        import av
        k = self.key(cam)
        path = self.root / self.info["video_path"].format(video_key=k, chunk_index=int(self.row[f"videos/{k}/chunk_index"]),
                                                          file_index=int(self.row[f"videos/{k}/file_index"]))
        t0 = float(self.row[f"videos/{k}/from_timestamp"])
        frames = []
        with av.open(str(path)) as c:
            st = c.streams.video[0]
            c.seek(int(t0 / st.time_base), stream=st, backward=True, any_frame=False)
            for fr in c.decode(st):
                t = float(fr.pts * st.time_base)
                if t < t0 - 0.5 / self.fps:
                    continue
                frames.append(fr.to_ndarray(format="rgb24"))
                if len(frames) >= self.n:
                    break
        while len(frames) < self.n:   # a short video tail: repeat the last frame
            frames.append(frames[-1])
        return frames

    def frame(self, t, cam, size=None):
        if cam not in self.cache:
            self.cache[cam] = self._decode(cam)
        return np.ascontiguousarray(self.cache[cam][t])


def cam_name(key: str) -> str:
    """A file-name-safe camera name: observation/head_camera/rgb -> head_camera."""
    parts = [p for p in key.split("/") if p]
    if len(parts) > 1 and parts[-1] in ("rgb", "image", "images"):
        parts = parts[:-1]
    return parts[-1].replace("observation.images.", "") if parts else key


def label(img, text):
    import cv2
    img = np.ascontiguousarray(img.copy())
    scale = max(0.35, img.shape[0] / 600)
    cv2.putText(img, text, (4, int(16 * scale / 0.4)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3)
    cv2.putText(img, text, (4, int(16 * scale / 0.4)), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1)
    return img


def side_by_side(imgs, h):
    import cv2
    return np.hstack([cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in imgs])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5", type=Path); p.add_argument("--key", default="")
    p.add_argument("--lerobot", type=Path); p.add_argument("--episode", type=int, default=0)
    p.add_argument("--labels", default="", help="FILE:KEY of an episode holding step_names / step_index")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", default=""); p.add_argument("--every", type=int, default=0)
    p.add_argument("--sheet", type=int, default=16); p.add_argument("--stride", type=int, default=2)
    p.add_argument("--render", default=""); p.add_argument("--third", default="")
    p.add_argument("--images", default=""); p.add_argument("--third-key", default="")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--assets", default="", help="robosuite models/assets folder to load recorded models' meshes from")
    a = p.parse_args()
    import cv2
    if a.lerobot:
        handle, g = None, None
        src = LeRobotEpisode(a.lerobot, a.episode)
    else:
        handle, g = find(a.h5, a.key)
    if a.lerobot:
        cams = [(k, 0) for k in a.images.split(",") if k and src.has(k)]
        third = [(k, 0) for k in a.third_key.split(",") if k and src.has(k)]
    elif a.render:
        src = Renderer(g, a.assets)
        cams = [(c, s) for c, s in parse_cams(a.render) if src.has(c)]
        third = [(c, s) for c, s in parse_cams(a.third) if src.has(c)]
    else:
        src = Stored(g)
        cams = [(k, 0) for k in a.images.split(",") if k and src.has(k)]
        third = [(k, 0) for k in a.third_key.split(",") if k and src.has(k)]
    if not cams:
        raise SystemExit("none of the requested cameras/images exist in this episode (an evaluation keeps camera frames "
                         "only for its first --record K episodes)")
    T = len(src)
    names, lab_handle, lg = None, None, g
    if a.labels:
        lf, _, lk = a.labels.rpartition(":")
        lab_handle, lg = find(Path(lf), lk)
    for an in ("step_names", "node_names"):
        if lg is not None and an in lg.attrs:
            names = json.loads(lg.attrs[an])
    idx = (lg["step_index"][()] if names and "step_index" in lg else (lg["node_index"][()] if names and "node_index" in lg
           else None)) if lg is not None else None

    def tag(t):
        s = f"t={t}"
        if idx is not None and t < len(idx) and idx[t] >= 0:
            s += f" {names[int(idx[t])]}"
        return s

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "frames").mkdir(exist_ok=True)
    picks = sorted({int(x) for x in a.frames.split(",") if x.strip().isdigit() and int(x) < T}
                   | (set(range(0, T, a.every)) if a.every else set()) | {T - 1})
    for t in picks:
        for c, s in cams + third:
            cv2.imwrite(str(a.out / "frames" / f"t{t:04d}_{cam_name(c)}.png"), cv2.cvtColor(src.frame(t, c, s), cv2.COLOR_RGB2BGR))
    n = max(1, min(a.sheet, T))
    ts = sorted({int(round(x)) for x in np.linspace(0, T - 1, n)})
    tiles = [label(side_by_side([src.frame(t, c, s) for c, s in cams], 224), tag(t)) for t in ts]
    cols = int(np.ceil(np.sqrt(len(tiles))))
    blank = np.zeros_like(tiles[0])
    rows = [np.hstack(tiles[r * cols:(r + 1) * cols] + [blank] * (cols - len(tiles[r * cols:(r + 1) * cols])))
            for r in range(int(np.ceil(len(tiles) / cols)))]
    cv2.imwrite(str(a.out / "sheet.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    if not a.no_video:
        first = side_by_side([src.frame(0, c, s) for c, s in third + cams], 256)
        vw = cv2.VideoWriter(str(a.out / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), max(1, 20 // a.stride),
                             (first.shape[1], first.shape[0]))
        for t in range(0, T, a.stride):
            vw.write(cv2.cvtColor(label(side_by_side([src.frame(t, c, s) for c, s in third + cams], 256), tag(t)),
                                  cv2.COLOR_RGB2BGR))
        vw.release()
    ok = g.attrs.get("success") if g is not None else None
    for h in (handle, lab_handle):
        if h is not None:
            h.close()
    print(f"{a.out}: sheet.png ({len(ts)} frames), {len(picks)} key frames x {len(cams) + len(third)} cameras, "
          f"{T} steps, success {ok}")


if __name__ == "__main__":
    main()
