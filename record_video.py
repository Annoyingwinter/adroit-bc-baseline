"""Record a <=10 s video of a trained BC policy.

    python record_video.py --task door
    python record_video.py --task pen --checkpoint checkpoints/pen_human_seed2_best.pt --out results/pen_best.mp4

Without --checkpoint the script uses checkpoints/<task>_<data>_seed<seed>_best.pt
(data defaults to expert, seed to 0). Rendering goes through rgb_array with
MUJOCO_GL=egl; if the mp4 encoder is missing, a gif of the same frames is
written next to it. train_bc.py calls the same routine after a run that
matches its task's best recorded success rate.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import adroit_common as C
import train_bc


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Record a short video of a BC checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--task", choices=C.TASKS, required=True)
    parser.add_argument("--checkpoint", default=None, help="path to a *_best.pt checkpoint")
    parser.add_argument("--data", choices=C.DATA_KINDS, default="expert",
                        help="used only to build the default checkpoint path")
    parser.add_argument("--seed", type=int, default=0,
                        help="used only to build the default checkpoint path")
    parser.add_argument("--out", default=None, help="default: results/<task>_best.mp4")
    parser.add_argument("--seconds", type=float, default=10.0, help="maximum clip length")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--episodes", type=int, default=3,
                        help="attempts at a successful episode before keeping the longest one")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mujoco-gl", default=C.MUJOCO_GL)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ["MUJOCO_GL"] = args.mujoco_gl

    checkpoint = Path(args.checkpoint) if args.checkpoint else (
        C.CHECKPOINT_DIR / f"{args.task}_{args.data}_seed{args.seed}_best.pt"
    )
    if not checkpoint.exists():
        print(f"[video] checkpoint not found: {checkpoint}")
        print("Train the policy, or pass --checkpoint explicitly.")
        return 1

    out = Path(args.out) if args.out else (C.RESULTS_DIR / f"{args.task}_best.mp4")
    device = train_bc.pick_device(args.device)
    try:
        path, success = train_bc.record_video_for_checkpoint(
            args.task, checkpoint, out, seconds=args.seconds, fps=args.fps,
            max_episodes=args.episodes, device=device,
        )
    except Exception as exc:
        print(f"[video] failed for {args.task}: {type(exc).__name__}: {exc}")
        print(f"Rendering needs MUJOCO_GL={args.mujoco_gl};"
              " try --mujoco-gl osmesa if egl is unavailable.")
        return 1
    print(f"[video] {path} ({args.seconds:.0f} s max, {args.fps} fps,"
          f" episode success={success}, checkpoint={checkpoint.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
