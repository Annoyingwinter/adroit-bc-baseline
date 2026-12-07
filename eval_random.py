"""Random-policy baseline on the four Adroit tasks.

    python eval_random.py --task door
    python eval_random.py --all --episodes 50

Prints the success rate per task and appends one row per task to
results/results.csv with data="random", seed=<--seed>, step=0. Actions are
sampled uniformly inside the env's action bounds with a seeded generator, so
re-running the same command reproduces the same number.
"""

from __future__ import annotations

import argparse

import numpy as np

import adroit_common as C


class UniformPolicy:
    """Uniform random actions inside the action bounds, from a seeded generator."""

    def __init__(self, action_space, seed: int):
        low = np.asarray(action_space.low, dtype=np.float32)
        high = np.asarray(action_space.high, dtype=np.float32)
        # guard against unbounded dimensions so the baseline stays defined
        self.low = np.where(np.isfinite(low), low, -1.0).astype(np.float32)
        self.high = np.where(np.isfinite(high), high, 1.0).astype(np.float32)
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs_vec) -> np.ndarray:
        return self.rng.uniform(self.low, self.high).astype(np.float32)


def eval_task(task: str, args) -> dict:
    env = C.make_env(task)
    try:
        success_key, success_note = C.detect_success_key(env)
        adapter = C.build_obs_adapter(env, C.env_obs_dim(env))
        policy = UniformPolicy(env.action_space, seed=args.seed)
        rate, flags = C.evaluate_policy(
            env, adapter, policy, args.episodes, seed_base=args.seed * 1000,
            success_key=success_key, max_steps=args.max_steps,
        )
        print(f"[random] task={task} episodes={len(flags)} successes={sum(flags)}"
              f" success_rate={rate:.4f} success_key={success_key} ({success_note})")
        C.ensure_full_env_record()
        C.update_env_facts(**{
            "success_keys": {task: f"{success_key} ({success_note})"},
            "env_obs_dims": {task: f"{C.env_obs_dim(env)} dims via {adapter.describe()}"},
        })
        if flags:
            C.append_result_row(task, C.RANDOM_LABEL, args.seed, 0, rate, args.csv)
        return {"task": task, "rate": rate, "episodes": len(flags)}
    finally:
        env.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Uniform random-policy baseline on Adroit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--task", choices=C.TASKS, help="task to evaluate (omit with --all)")
    parser.add_argument("--all", action="store_true", help="evaluate all four tasks")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0, help="seed of the action generator")
    parser.add_argument("--max-steps", type=int, default=None, help="optional episode step cap")
    parser.add_argument("--csv", default=str(C.DEFAULT_CSV))
    parser.add_argument("--mujoco-gl", default=C.MUJOCO_GL)
    args = parser.parse_args(argv)
    if not args.all and args.task is None:
        parser.error("pass --task or --all")
    if args.all and args.task:
        parser.error("pass either --task or --all, not both")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    tasks = C.TASKS if args.all else [args.task]
    results = [eval_task(task, args) for task in tasks]
    print("\n[summary] random policy")
    for item in results:
        print(f"  {item['task']:<9} {item['rate']:.4f} ({item['episodes']} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
