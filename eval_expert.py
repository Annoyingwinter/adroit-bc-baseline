"""Expert replay: success rate of the demonstrations stored in the dataset.

    python eval_expert.py --task door
    python eval_expert.py --all --replay

Two readings of "success rate of expert trajectories":

  * dataset infos (default when available): the success flag each stored
    trajectory carries, i.e. what the demonstrations themselves achieved while
    they were recorded. This is the number used for the upper-bound column.
  * env replay (--replay): the stored actions are pushed through a freshly
    reset env. The env starts from its own random initial state, so this can
    differ from the stored flags; it is printed as a cross-check.

The reported success rate is appended to results/results.csv with
data="expert_replay", step=0.
"""

from __future__ import annotations

import argparse

import numpy as np

import adroit_common as C


def episodes_of(dataset, limit: int):
    """Yield (index, episode) up to ``limit`` episodes (0 = all)."""
    for index, episode in enumerate(C.iterate_episodes(dataset)):
        if limit and index >= limit:
            return
        yield index, episode


def replay_in_env(task: str, dataset, args):
    """Push stored actions through the env; return (successes, episodes, key, note, adapter)."""
    env = C.make_env(task)
    try:
        success_key, success_note = C.detect_success_key(env)
        adapter = C.build_obs_adapter(env, C.env_obs_dim(env))
        successes, episodes = 0, 0
        for index, episode in episodes_of(dataset, args.episodes):
            actions = np.asarray(C.episode_field(episode, "actions"), dtype=np.float64)
            if actions.ndim == 1:
                actions = actions[None]
            obs, info = env.reset(seed=args.seed + index)
            success = C.info_success(info, success_key)
            for step, action in enumerate(actions, start=1):
                obs, _, terminated, truncated, info = env.step(C.clip_action(action, env))
                success = success or C.info_success(info, success_key)
                if terminated or truncated or (args.max_steps and step >= args.max_steps):
                    break
            successes += int(success)
            episodes += 1
        return successes, episodes, success_key, success_note, adapter
    finally:
        env.close()


def eval_task(task: str, args) -> dict:
    dataset, dataset_id, dataset_source = C.load_minari_dataset(
        task, args.data, args.dataset_id)
    arrays = C.load_dataset_arrays(dataset)
    stored_rate, stored_key, _ = C.dataset_success_rate(dataset, arrays)

    need_env = args.replay or stored_rate is None
    env_result = None
    if need_env:
        env_result = replay_in_env(task, dataset, args)

    if stored_rate is not None:
        rate = stored_rate
        source = f"dataset infos (key={stored_key})"
        episodes = arrays["n_episodes"]
    else:
        successes, episodes, key, note, _ = env_result
        rate = successes / episodes if episodes else float("nan")
        source = f"env replay (key={key}, {note}; dataset infos carry no success flag)"

    print(f"[expert_replay] task={task} data={args.data} dataset={dataset_id} ({dataset_source})"
          f" episodes={episodes} success_rate={rate:.4f} source={source}")
    if stored_rate is not None and env_result is not None:
        successes, episodes_env, key, note, _ = env_result
        env_rate = successes / episodes_env if episodes_env else float("nan")
        print(f"[expert_replay] task={task} env replay cross-check:"
              f" success_rate={env_rate:.4f} ({successes}/{episodes_env}, key={key}, {note})")

    C.ensure_full_env_record()
    C.update_env_facts(**{
        "dataset_ids": {f"{task}/{args.data}": f"{dataset_id} | {dataset_source} |"
                                             f" episodes={arrays['n_episodes']}"},
        "dataset_success_key": {task: stored_key or "not present in dataset infos"},
    })
    if episodes:
        C.append_result_row(task, C.EXPERT_REPLAY_LABEL, args.seed, 0, rate, args.csv)
    return {"task": task, "rate": rate, "episodes": episodes, "source": source}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Success rate of the stored demonstrations (expert replay upper bound).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--task", choices=C.TASKS, help="task to evaluate (omit with --all)")
    parser.add_argument("--all", action="store_true", help="evaluate all four tasks")
    parser.add_argument("--data", choices=C.DATA_KINDS, default="expert")
    parser.add_argument("--episodes", type=int, default=0, help="0 replays every stored episode")
    parser.add_argument("--seed", type=int, default=0, help="base seed for env replay")
    parser.add_argument("--replay", action="store_true",
                        help="also replay the stored actions in the env")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--csv", default=str(C.DEFAULT_CSV))
    parser.add_argument("--dataset-id", default=None)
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
    print("\n[summary] expert replay")
    for item in results:
        print(f"  {item['task']:<9} {item['rate']:.4f} ({item['episodes']} episodes,"
              f" {item['source']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
