"""Behaviour cloning (MLP) on the four Adroit hand tasks.

One run (this is the whole reproduction command):

    python train_bc.py --task door --data expert --seed 0

All 24 combinations (4 tasks x expert/human x seeds 0/1/2):

    python train_bc.py --all

Defaults follow configs/bc_mlp.yaml: three hidden layers of 256 units,
MSE loss, Adam with lr 1e-3, 50000 gradient steps, 50 evaluation episodes
every 5000 steps. Every evaluation appends one row (task, data, seed, step,
success_rate) to results/results.csv; rows already there are never rewritten.

The best checkpoint of a run is kept in checkpoints/. When a run matches the
best success rate recorded for its task in results.csv, a <=10 s mp4 of that
policy is written to results/<task>_best.mp4.

Budget guard: a single task/data/seed run that passes --max-hours (default
1 hour) stops itself and reports; rows already written stay in the csv.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import adroit_common as C

DEFAULT_HIDDEN = [256, 256, 256]


class MLP(nn.Module):
    """Observation vector -> action vector, three hidden layers of 256 with ReLU."""

    def __init__(self, obs_dim: int, act_dim: int, hidden=DEFAULT_HIDDEN):
        super().__init__()
        layers = []
        width = obs_dim
        for hidden_units in hidden:
            layers.append(nn.Linear(width, int(hidden_units)))
            layers.append(nn.ReLU())
            width = int(hidden_units)
        layers.append(nn.Linear(width, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPPolicy:
    """Inference wrapper: standardise the observation, run the MLP, clip the action."""

    def __init__(self, model: MLP, obs_mean, obs_std, action_low, action_high, device="cpu"):
        self.model = model
        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        self.device = device

    def __call__(self, obs_vec) -> np.ndarray:
        x = (np.asarray(obs_vec, dtype=np.float32) - self.obs_mean) / self.obs_std
        with torch.no_grad():
            tensor = torch.as_tensor(x[None], dtype=torch.float32, device=self.device)
            action = self.model(tensor).cpu().numpy()[0]
        return np.clip(action, self.action_low, self.action_high).astype(np.float32)


def save_checkpoint(path, model: MLP, obs_mean, obs_std, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "obs_dim": int(meta["obs_dim"]),
        "act_dim": int(meta["act_dim"]),
        "hidden": list(meta["hidden"]),
        "obs_mean": np.asarray(obs_mean, dtype=np.float64),
        "obs_std": np.asarray(obs_std, dtype=np.float64),
        "meta": meta,
    }, path)
    return path


def load_checkpoint(path, device="cpu"):
    """Return (model, checkpoint). weights_only stays off: means/stds are numpy arrays."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # torch < 2.0 has no weights_only argument
        checkpoint = torch.load(path, map_location=device)
    model = MLP(int(checkpoint["obs_dim"]), int(checkpoint["act_dim"]), checkpoint["hidden"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def best_bc_row(task: str, csv_path) -> dict | None:
    rows = [r for r in C.read_result_rows(csv_path)
            if r["task"] == task and r["data"] in C.DATA_KINDS]
    if not rows:
        return None
    return max(rows, key=lambda r: r["success_rate"])


def record_video_for_checkpoint(task: str, checkpoint_path, out_path, seconds: float = 10.0,
                                fps: int = 30, max_episodes: int = 3, device: str = "cpu",
                                seed: int = 0):
    """Roll out the checkpoint with rgb_array rendering and write a <=10 s video."""
    env = C.make_env(task, render_mode="rgb_array")
    try:
        success_key, _ = C.detect_success_key(env)
        model, checkpoint = load_checkpoint(checkpoint_path, device=device)
        adapter = C.build_obs_adapter(env, int(checkpoint["obs_dim"]))
        policy = MLPPolicy(
            model, checkpoint["obs_mean"], checkpoint["obs_std"],
            env.action_space.low, env.action_space.high, device=device,
        )
        frames, success = [], False
        for attempt in range(max_episodes):
            result = C.run_episode(
                env, adapter, policy, seed=seed + attempt, success_key=success_key, render=True,
            )
            if result["success"]:
                frames, success = result["frames"], True
                break
            if len(result["frames"]) > len(frames):
                frames = result["frames"]
        if not frames:
            raise RuntimeError("no frames rendered; check MUJOCO_GL")
        frames = C.downsample_frames(frames, max(1, int(seconds * fps)))
        return C.save_video(frames, out_path, fps=fps), success
    finally:
        env.close()


def train_one(task: str, data: str, seed: int, args) -> dict:
    """Create the eval env, run one task/data/seed, always close the env."""
    env = C.make_env(task)
    try:
        return _train_with_env(env, task, data, seed, args)
    finally:
        env.close()


def _train_with_env(env, task: str, data: str, seed: int, args) -> dict:
    started = time.time()
    deadline = started + args.max_hours * 3600.0
    C.set_seed(seed)
    print(f"[cmd] python train_bc.py --task {task} --data {data} --seed {seed}")

    dataset, dataset_id, dataset_source = C.load_minari_dataset(task, data, args.dataset_id)
    arrays = C.load_dataset_arrays(dataset)
    observations = arrays["observations"]
    actions = arrays["actions"]
    obs_dim, act_dim = observations.shape[1], actions.shape[1]
    print(f"[train] task={task} data={data} seed={seed} dataset={dataset_id}"
          f" ({dataset_source}, {arrays['n_episodes']} episodes,"
          f" {arrays['n_transitions']} transitions, obs_dim={obs_dim}, act_dim={act_dim}")

    success_key, success_note = C.detect_success_key(env)
    adapter = C.build_obs_adapter(env, obs_dim)
    C.ensure_full_env_record()
    C.update_env_facts(**{
        "dataset_ids": {f"{task}/{data}": f"{dataset_id} | {dataset_source} |"
                                      f" episodes={arrays['n_episodes']}"},
        "success_keys": {task: f"{success_key} ({success_note})"},
        "obs_mapping": {task: adapter.describe()},
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "not set"),
        "mujoco_gl": C.MUJOCO_GL,
    })
    print(f"[env] {C.ENV_IDS[task]} success_key={success_key} obs={adapter.describe()}")

    obs_mean = observations.mean(axis=0)
    obs_std = observations.std(axis=0)
    obs_std[obs_std < 1e-6] = 1.0
    normalised = (observations - obs_mean) / obs_std

    device = pick_device(args.device)
    model = MLP(obs_dim, act_dim, args.hidden).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    x_all = torch.as_tensor(normalised, dtype=torch.float32, device=device)
    y_all = torch.as_tensor(actions, dtype=torch.float32, device=device)
    n_rows = x_all.shape[0]

    policy = MLPPolicy(model, obs_mean, obs_std, env.action_space.low,
                       env.action_space.high, device=device)
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_last = ckpt_dir / f"{task}_{data}_seed{seed}_last.pt"
    ckpt_best = ckpt_dir / f"{task}_{data}_seed{seed}_best.pt"

    meta = {"task": task, "data": data, "seed": seed, "dataset_id": dataset_id,
            "obs_dim": obs_dim, "act_dim": act_dim, "hidden": list(args.hidden)}

    best_rate = None
    best_step = None
    stopped_early = False
    eval_seed_base = 1000 + 100 * seed

    for step in range(1, args.steps + 1):
        batch = torch.randint(0, n_rows, (args.batch_size,), device=device)
        loss = loss_fn(model(x_all[batch]), y_all[batch])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        if step % 1000 == 0:
            print(f"  step {step}/{args.steps} loss={loss.item():.4f}"
                  f" elapsed={C.elapsed(started)}")

        if step % args.eval_every == 0:
            rate, flags = C.evaluate_policy(
                env, adapter, policy, args.eval_episodes,
                seed_base=eval_seed_base, success_key=success_key,
                max_steps=args.max_steps, stop_check=lambda: time.time() > deadline,
            )
            print(f"[eval] task={task} data={data} seed={seed} step={step}"
                  f" success_rate={rate:.4f} ({sum(flags)}/{len(flags)})")
            if flags:  # never write a row without a measurement behind it
                C.append_result_row(task, data, seed, step, rate, args.csv)
            save_checkpoint(ckpt_last, model, obs_mean, obs_std,
                            dict(meta, step=step, success_rate=rate))
            if best_rate is None or rate > best_rate:
                best_rate, best_step = rate, step
                save_checkpoint(ckpt_best, model, obs_mean, obs_std,
                                dict(meta, step=step, success_rate=rate))
            if time.time() > deadline:
                stopped_early = True
                print(f"[stop] task={task} data={data} seed={seed} passed the"
                      f" {args.max_hours:.1f} h budget at step {step}; stopping this run."
                      " Rows already written stay in results.csv.")
                C.update_env_facts(stop_notes={
                    f"{task}/{data}/seed{seed}": f"stopped after {args.max_hours:.1f} h at"
                                                 f" step {step} (best {best_rate:.4f})",
                })
                break

    if best_rate is None:
        print(f"[warn] task={task} data={data} seed={seed} finished with no evaluation")
        return {"task": task, "data": data, "seed": seed, "best": None, "stopped": stopped_early}

    print(f"[done] task={task} data={data} seed={seed} best={best_rate:.4f} at step {best_step}"
          f" total={C.elapsed(started)}")

    if not args.no_video:
        best = best_bc_row(task, args.csv)
        # the csv keeps 4 decimals, so compare at that precision
        if best is not None and abs(best["success_rate"] - round(best_rate, 4)) < 1e-12:
            out = C.RESULTS_DIR / f"{task}_best.mp4"
            try:
                path, video_success = record_video_for_checkpoint(
                    task, ckpt_best, out, seconds=args.video_seconds, fps=args.fps,
                    device=device, seed=eval_seed_base,
                )
                print(f"[video] {path.relative_to(C.REPO_ROOT)}"
                      f" (task best, run data={data} seed={seed} step={best_step},"
                      f" episode success={video_success})")
            except Exception as exc:
                print(f"[video] skipped for {task}: {type(exc).__name__}: {exc}")

    return {"task": task, "data": data, "seed": seed, "best": best_rate,
            "stopped": stopped_early}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="BC-MLP on Adroit (door/pen/hammer/relocate), expert and human data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--task", choices=C.TASKS, help="task to run (omit with --all)")
    parser.add_argument("--data", choices=C.DATA_KINDS, help="demonstration set (omit with --all)")
    parser.add_argument("--seed", type=int, help="seed for this run (omit with --all)")
    parser.add_argument("--all", action="store_true",
                        help="run all 24 task/data/seed combinations")
    parser.add_argument("--steps", type=int, default=50000, help="gradient steps")
    parser.add_argument("--eval-every", type=int, default=5000, help="evaluation interval in steps")
    parser.add_argument("--eval-episodes", type=int, default=50, help="episodes per evaluation")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", default=",".join(str(h) for h in DEFAULT_HIDDEN),
                        help="hidden layer widths, comma separated")
    parser.add_argument("--max-hours", type=float, default=1.0,
                        help="per-run budget; the run stops itself when exceeded")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="optional episode step cap during evaluation")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--csv", default=str(C.DEFAULT_CSV), help="results csv path")
    parser.add_argument("--checkpoint-dir", default=str(C.CHECKPOINT_DIR))
    parser.add_argument("--video-seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no-video", action="store_true", help="skip the per-task video")
    parser.add_argument("--mujoco-gl", default=C.MUJOCO_GL, help="egl or osmesa")
    parser.add_argument("--dataset-id", default=None,
                        help="override the dataset id (default: ask Minari, see env.txt)")
    args = parser.parse_args(argv)

    if args.all:
        if args.task or args.data or args.seed is not None:
            parser.error("--all runs every combination; do not pass --task/--data/--seed")
    else:
        missing = [name for name, value in
                   (("--task", args.task), ("--data", args.data), ("--seed", args.seed))
                   if value is None]
        if missing:
            parser.error(f"missing {', '.join(missing)} (or pass --all)")

    args.hidden = [int(part) for part in str(args.hidden).split(",") if part.strip()]
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    os.environ["MUJOCO_GL"] = args.mujoco_gl

    active_env = os.environ.get("CONDA_DEFAULT_ENV")
    if active_env and active_env != "dexhand":
        print(f"[note] conda env is {active_env!r}; these runs belong in the dexhand env"
              " (python 3.10). Continuing anyway.")

    if args.all:
        runs = [(task, data, seed) for task in C.TASKS for data in C.DATA_KINDS for seed in C.SEEDS]
    else:
        runs = [(args.task, args.data, args.seed)]

    print(f"[plan] {len(runs)} run(s), {args.steps} steps each,"
          f" eval {args.eval_episodes} episodes every {args.eval_every} steps,"
          f" device={pick_device(args.device)}")

    summaries, failures = [], []
    for task, data, seed in runs:
        try:
            summaries.append(train_one(task, data, seed, args))
        except Exception as exc:
            failures.append((task, data, seed, f"{type(exc).__name__}: {exc}"))
            print(f"[error] task={task} data={data} seed={seed}: {type(exc).__name__}: {exc}")
            if not args.all:
                raise

    print("\n[summary]")
    for item in summaries:
        best = "—" if item["best"] is None else f"{item['best']:.4f}"
        note = " (stopped at budget)" if item["stopped"] else ""
        print(f"  {item['task']:<9} {item['data']:<6} seed={item['seed']} best={best}{note}")
    for task, data, seed, message in failures:
        print(f"  {task:<9} {data:<6} seed={seed} FAILED: {message}")
    print(f"  rows in {Path(args.csv).name}: {len(C.read_result_rows(args.csv))}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
