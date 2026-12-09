"""Output names for the fencing recording scripts, so a re-run never overwrites an earlier video.

    ckpt_tag("output/HumanoidIm/fencing_drills_v26/Humanoid.pth")           -> "v26"
    ckpt_tag("output/HumanoidIm/fencing_drills_v26/Humanoid_00158000.pth")  -> "v26_e158000"
    ckpt_tag("output/HumanoidIm/paper_drills_s1/Humanoid.pth")              -> "v24_s1"
    unique_video_path(DRILLS_DIR, "dodge_eval_v26")
        -> output/renderings/drills/dodge_eval_v26.mp4, then dodge_eval_v26_2.mp4, _3, ...
"""
import os
import re


def ckpt_tag(path):
    """Short version tag for a checkpoint: the run's vNN (or its folder name), plus the epoch for
    numbered snapshots such as Humanoid_00158000.pth."""
    folder = os.path.basename(os.path.dirname(os.path.normpath(path)))
    m = re.search(r"v(\d+)$", folder)
    p = re.fullmatch(r"paper_drills_s(\d+)", folder)  # the CVIS paper runs are the drills-v24 recipe
    tag = f"v{m.group(1)}" if m else f"v24_s{p.group(1)}" if p else (folder or "ckpt")
    e = re.search(r"_(\d+)(?:_op)?\.pth$", os.path.basename(path))
    if e:
        tag += f"_e{int(e.group(1))}"
    return tag


DRILLS_DIR = os.path.join("output", "renderings", "drills")
STRATEGY_DIR = os.path.join("output", "renderings", "strategy")


def route_raw_recording(task, out_dir):
    """Send the env's own timestamped recording (base_task, <exp_name>-<date>.mp4) to out_dir too."""
    if hasattr(task, "_video_path"):
        os.makedirs(out_dir, exist_ok=True)
        task._video_path = os.path.join(out_dir, os.path.basename(task._video_path))


def unique_video_path(out_dir, stem, ext=".mp4"):
    """out_dir/stem.mp4 if it is free, else the first free out_dir/stem_N.mp4 (N = 2, 3, ...)."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, stem + ext)
    n = 2
    while os.path.exists(path):
        path = os.path.join(out_dir, f"{stem}_{n}{ext}")
        n += 1
    return path
