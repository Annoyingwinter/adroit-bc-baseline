"""Shared helpers for the Adroit BC baseline scripts.

Why this module exists: train_bc.py, eval_random.py, eval_expert.py,
plot_curves.py and record_video.py all need the same pieces -- the env id
table, the minari dataset lookup, the observation layout, the success-key
name, the results.csv writer. Keeping them in one place means the runtime
facts recorded in env.txt can never disagree between scripts.

Third-party packages (numpy, gymnasium, minari, imageio) are imported inside
the functions that use them. That keeps this module importable on a machine
where the training environment is not installed, which is what the py_compile
check needs.

Conventions:
  * success rate is a fraction in [0, 1], written to results.csv with 4
    decimals; no value is written unless an evaluation actually ran.
  * env.txt holds the facts the installed versions reported at runtime
    (dataset ids, success key, observation layout). The same facts are kept
    in .env_facts.json so that separate script invocations can merge instead
    of overwriting each other.
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

TASKS = ["door", "pen", "hammer", "relocate"]
DATA_KINDS = ["expert", "human"]
SEEDS = [0, 1, 2]

ENV_IDS = {
    "door": "AdroitHandDoor-v1",
    "pen": "AdroitHandPen-v1",
    "hammer": "AdroitHandHammer-v1",
    "relocate": "AdroitHandRelocate-v1",
}

# Dataset ids expected from the published D4RL mirror on Minari. The scripts
# still verify these at runtime (minari list remote) and fall back to whatever
# the installed Minari version actually offers.
EXPECTED_DATASET_IDS = {
    (task, kind): f"D4RL/{task}/{kind}-v2" for task in TASKS for kind in DATA_KINDS
}

SUCCESS_KEY_CANDIDATES = ("success", "is_success", "goal_achieved")

CSV_HEADER = ["task", "data", "seed", "step", "success_rate"]

REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_CSV = RESULTS_DIR / "results.csv"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
ENV_TXT = REPO_ROOT / "env.txt"
ENV_FACTS_JSON = REPO_ROOT / ".env_facts.json"

# Data labels used in results.csv for the two non-BC baselines.
RANDOM_LABEL = "random"
EXPERT_REPLAY_LABEL = "expert_replay"


# ---------------------------------------------------------------------------
# muJoCo rendering backend
# ---------------------------------------------------------------------------

def _argv_value(name: str, default=None):
    """Read ``--name value`` or ``--name=value`` from sys.argv before argparse runs."""
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok == name and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(name + "="):
            return tok.split("=", 1)[1]
    return default


# MUJOCO_GL has to be set before mujoco is imported anywhere in the process,
# so it is resolved here at import time (argparse has not run yet).
MUJOCO_GL = _argv_value("--mujoco-gl") or os.environ.get("MUJOCO_GL") or "egl"
os.environ["MUJOCO_GL"] = MUJOCO_GL


def elapsed(start_time: float) -> str:
    seconds = time.time() - start_time
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, sec = divmod(int(seconds), 60)
    return f"{minutes}m{sec:02d}s"


# ---------------------------------------------------------------------------
# seeding
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (torch is imported here, not at module top)."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------

def make_env(task: str, render_mode: str | None = None):
    """Create the Adroit env for ``task``. ``render_mode='rgb_array'`` for video."""
    import gymnasium as gym

    import gymnasium_robotics  # noqa: F401  (registers AdroitHand*-v1)

    if hasattr(gym, "register_envs"):
        try:
            gym.register_envs(gymnasium_robotics)
        except Exception:  # older gymnasium without this helper
            pass

    if task not in ENV_IDS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")

    if render_mode is None:
        return gym.make(ENV_IDS[task])
    return gym.make(ENV_IDS[task], render_mode=render_mode)


def detect_success_key(env, seed: int = 0):
    """Return (key_name, source_note) for the success flag reported in info.

    Adroit envs in gymnasium_robotics report ``info['success']``; older or
    repackaged builds may use ``is_success`` or ``goal_achieved``. The env is
    stepped once with a zero action so the info dict is actually populated.
    """
    import numpy as np

    key = None
    note = "not found in info; assuming 'success'"
    try:
        obs, info = env.reset(seed=seed)
        action = np.zeros(env.action_space.shape, dtype=np.float32)
        _, _, _, _, info = env.step(action)
    except Exception as exc:  # do not fail the whole script on a probe
        return "success", f"probe failed ({type(exc).__name__}); assuming 'success'"

    if isinstance(info, dict):
        for candidate in SUCCESS_KEY_CANDIDATES:
            if candidate in info:
                key = candidate
                note = f"detected in info after one step ({type(info[candidate]).__name__})"
                break
    return key or "success", note


def info_success(info, key: str | None) -> bool:
    """Read the success flag from an info dict, tolerating bool/array/scalar."""
    if not key or not isinstance(info, dict) or key not in info:
        return False
    import numpy as np

    value = np.asarray(info[key]).reshape(-1)
    return bool(value[0]) if value.size else False


def clip_action(action, env):
    import numpy as np

    low = np.asarray(env.action_space.low, dtype=np.float32)
    high = np.asarray(env.action_space.high, dtype=np.float32)
    return np.clip(np.asarray(action, dtype=np.float32).reshape(low.shape), low, high)


class ObsAdapter:
    """Turns an env observation (dict or flat array) into the dataset's flat vector."""

    def __init__(self, mode: str, keys=(), dim: int | None = None, source: str = ""):
        self.mode = mode  # "flat" | "key" | "concat"
        self.keys = list(keys)
        self.dim = dim  # truncate to this width when set
        self.source = source

    def describe(self) -> str:
        if self.dim is None:
            return self.source
        return f"{self.source}, truncated to {self.dim} dims"

    def convert(self, obs):
        import numpy as np

        if isinstance(obs, dict):
            if self.mode == "key":
                vec = obs[self.keys[0]]
            else:
                vec = np.concatenate([np.asarray(obs[k]).reshape(-1) for k in self.keys])
        else:
            vec = obs
        vec = np.asarray(vec, dtype=np.float64).reshape(-1)
        if self.dim is not None:
            if vec.shape[0] < self.dim:
                raise ValueError(
                    f"observation has {vec.shape[0]} dims but the dataset has {self.dim}"
                )
            vec = vec[: self.dim]
        return vec


def env_obs_dim(env) -> int:
    """Width of the env's own observation vector: the 'observation' key for Dict spaces."""
    import numpy as np

    space = env.observation_space
    if hasattr(space, "spaces") and isinstance(space.spaces, dict):
        if "observation" in space.spaces:
            return int(np.prod(space.spaces["observation"].shape))
        return int(sum(np.prod(sub.shape) for sub in space.spaces.values()))
    return int(np.prod(space.shape))


def build_obs_adapter(env, target_dim: int) -> ObsAdapter:
    """Pick the observation layout that matches the width stored in the dataset.

    The env exposes a Dict space in current gymnasium_robotics while the D4RL
    datasets store flat vectors, so the key whose width matches the dataset is
    used. Order of preference: 'observation' key, any single key, all keys
    concatenated, then the same candidates truncated to the dataset width.
    """
    import numpy as np

    space = env.observation_space
    if hasattr(space, "spaces") and isinstance(space.spaces, dict):
        keys = list(space.spaces.keys())
        dims = {k: int(np.prod(space.spaces[k].shape)) for k in keys}
        if "observation" in dims and dims["observation"] == target_dim:
            return ObsAdapter("key", ["observation"], source=f"dict['observation'] ({target_dim} dims)")
        for key, dim in dims.items():
            if dim == target_dim:
                return ObsAdapter("key", [key], source=f"dict[{key!r}] ({target_dim} dims)")
        total = sum(dims.values())
        if total == target_dim:
            return ObsAdapter("concat", keys, source=f"dict keys concatenated ({total} dims)")
        if dims.get("observation", 0) > target_dim:
            return ObsAdapter(
                "key", ["observation"], dim=target_dim,
                source=f"dict['observation'] ({dims['observation']} dims) truncated",
            )
        if total > target_dim:
            return ObsAdapter(
                "concat", keys, dim=target_dim,
                source=f"dict keys concatenated ({total} dims) truncated",
            )
        raise ValueError(
            f"no observation layout matches the dataset width {target_dim}; "
            f"env space has {dims} (concatenated {total})"
        )

    dim = int(np.prod(space.shape))
    if dim == target_dim:
        return ObsAdapter("flat", source=f"flat Box ({dim} dims)")
    if dim > target_dim:
        return ObsAdapter("flat", dim=target_dim, source=f"flat Box ({dim} dims) truncated")
    raise ValueError(
        f"env observation has {dim} dims but the dataset has {target_dim}"
    )


# ---------------------------------------------------------------------------
# rollouts
# ---------------------------------------------------------------------------

def run_episode(env, adapter: ObsAdapter, policy, seed: int, success_key: str | None,
                render: bool = False, max_steps: int | None = None) -> dict:
    """Roll out one episode.

    ``policy`` is a callable taking the flat observation vector and returning
    an action. Success counts if any step of the episode reports it, which
    covers envs that only set the flag on termination.
    """
    import numpy as np

    obs, info = env.reset(seed=seed)
    success = info_success(info, success_key)
    frames = []
    total_reward = 0.0
    steps = 0
    done = False

    while not done:
        if render:
            frame = env.render()
            if frame is not None:
                frames.append(np.asarray(frame, dtype=np.uint8))
        action = clip_action(policy(adapter.convert(obs)), env)
        obs, reward, terminated, truncated, info = env.step(action)
        success = success or info_success(info, success_key)
        total_reward += float(reward)
        steps += 1
        done = bool(terminated or truncated)
        if max_steps is not None and steps >= max_steps:
            done = True

    return {"success": success, "steps": steps, "return": total_reward, "frames": frames}


def evaluate_policy(env, adapter: ObsAdapter, policy, episodes: int, seed_base: int,
                    success_key: str | None, max_steps: int | None = None,
                    stop_check=None) -> tuple[float, list]:
    """Run ``episodes`` rollouts and return (success rate, per-episode flags)."""
    flags = []
    for i in range(episodes):
        result = run_episode(
            env, adapter, policy, seed=seed_base + i,
            success_key=success_key, max_steps=max_steps,
        )
        flags.append(bool(result["success"]))
        if stop_check is not None and stop_check():
            break
    if not flags:
        return float("nan"), flags
    return sum(flags) / len(flags), flags


# ---------------------------------------------------------------------------
# minari
# ---------------------------------------------------------------------------

_DATASET_CACHE: dict = {}


def _remote_dataset_names() -> list[str]:
    """Names from ``minari list remote``, via the API so no subprocess is needed."""
    import minari

    try:
        listing = minari.list_remote_datasets()
    except Exception:
        return []
    if hasattr(listing, "keys"):
        return sorted(str(name) for name in listing.keys())
    if listing is None:
        return []
    return sorted(str(name) for name in listing)


def _match_remote_name(names: list[str], task: str, kind: str):
    """Best remote dataset name for task/kind: prefer d4rl, then -v2, then shortest."""
    candidates = []
    for name in names:
        low = name.lower()
        if task not in low or kind not in low:
            continue
        # "human" also appears in dataset descriptions, so require the exact
        # folder segment when the name follows the D4RL/<task>/<kind> layout.
        if f"/{kind}" not in low and f"-{kind}" not in low:
            continue
        score = 0
        if "d4rl" in low:
            score -= 4
        if "-v2" in low:
            score -= 2
        elif "-v1" in low:
            score -= 1
        candidates.append((score, len(name), name))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def _minari_load(dataset_id: str):
    """minari.load_dataset, tolerating versions without the `download` keyword."""
    import minari

    try:
        return minari.load_dataset(dataset_id, download=True)
    except TypeError:
        return minari.load_dataset(dataset_id)


def load_minari_dataset(task: str, kind: str, dataset_id: str | None = None,
                        verbose: bool = True):
    """Load the dataset, verifying the id against the installed Minari version.

    Returns (dataset, dataset_id, source_note). An explicit ``dataset_id`` is
    tried as-is. Otherwise the expected id is tried; if that fails, the remote
    listing is searched for an id naming the same task and data kind, and the
    actual id is reported so it lands in env.txt instead of the expected one.
    """
    cache_key = (task, kind, dataset_id)
    if cache_key in _DATASET_CACHE:
        return _DATASET_CACHE[cache_key]

    import minari

    expected = dataset_id or EXPECTED_DATASET_IDS[(task, kind)]
    source = "id from --dataset-id" if dataset_id else "expected id"
    failures = []

    try:
        dataset = _minari_load(expected)
        result = (dataset, expected, source)
        _DATASET_CACHE[cache_key] = result
        if verbose:
            print(f"[data] {expected} loaded ({source})")
        return result
    except Exception as exc:
        failures.append(f"{expected}: {type(exc).__name__}: {exc}")

    if dataset_id:  # explicit override failed: report it rather than guessing
        raise RuntimeError(
            f"could not load dataset id {dataset_id!r} for task={task} data={kind}: "
            + " | ".join(failures)
        )

    actual = _match_remote_name(_remote_dataset_names(), task, kind)
    if actual and actual != expected:
        try:
            dataset = _minari_load(actual)
            result = (dataset, actual, "id from `minari list remote`")
            _DATASET_CACHE[cache_key] = result
            if verbose:
                print(f"[data] {expected} unavailable, using {actual} from the remote listing")
            return result
        except Exception as exc:
            failures.append(f"{actual}: {type(exc).__name__}: {exc}")

    raise RuntimeError(
        "could not load a dataset for "
        f"task={task} data={kind}. Run `minari list remote | grep -i -E "
        f"\"{task}|pen|hammer|relocate|door\"` and pass --dataset-id. "
        "Tried: " + " | ".join(failures)
    )


def episode_field(episode, name: str):
    """Read observations/actions/infos from an episode object of any Minari age."""
    if hasattr(episode, name):
        return getattr(episode, name)
    if isinstance(episode, dict):
        return episode[name]
    index = {"observations": 0, "actions": 1, "rewards": 2,
             "terminations": 3, "truncations": 4, "infos": 5}[name]
    return episode[index]


def iterate_episodes(dataset):
    if hasattr(dataset, "iterate_episodes"):
        return dataset.iterate_episodes()
    return iter(dataset)


def load_dataset_arrays(dataset) -> dict:
    """Stack all episodes into flat arrays of (observation, action) pairs.

    Rows are aligned step by step: episode observations are trimmed to the
    action length, so row i is (obs before action i, action i).
    """
    import numpy as np

    obs_parts, act_parts, episode_flags = [], [], []
    n_episodes = 0
    success_key = None
    for episode in iterate_episodes(dataset):
        obs = np.asarray(episode_field(episode, "observations"), dtype=np.float64)
        act = np.asarray(episode_field(episode, "actions"), dtype=np.float64)
        if obs.ndim == 1:
            obs = obs[None]
        if act.ndim == 1:
            act = act[None]
        steps = min(len(obs), len(act))
        if steps == 0:
            continue
        obs_parts.append(obs[:steps])
        act_parts.append(act[:steps])
        n_episodes += 1

        try:
            flags, key_name = episode_success_flags(episode_field(episode, "infos"))
        except Exception:
            flags, key_name = None, None
        episode_flags.append(flags)
        if key_name and success_key is None:
            success_key = key_name

    if not obs_parts:
        raise RuntimeError("dataset has no usable episodes")

    observations = np.concatenate(obs_parts, axis=0)
    actions = np.concatenate(act_parts, axis=0)
    return {
        "observations": observations,
        "actions": actions,
        "n_episodes": n_episodes,
        "n_transitions": int(observations.shape[0]),
        "episode_success_flags": episode_flags,
        "success_key": success_key,
    }


def episode_success_flags(infos):
    """Return (per-step bool list, key name) or (None, None) when no flag exists."""
    import numpy as np

    if infos is None:
        return None, None
    if isinstance(infos, dict):  # column-wise infos: {'success': array}
        for key in SUCCESS_KEY_CANDIDATES:
            if key in infos:
                values = np.asarray(infos[key]).reshape(-1)
                return [bool(v) for v in values], key
        return None, None

    sequence = list(infos)
    if not sequence:
        return None, None
    if isinstance(sequence[0], dict):
        for key in SUCCESS_KEY_CANDIDATES:
            if key in sequence[0]:
                return [bool(step.get(key, False)) for step in sequence], key
    return None, None


def dataset_success_rate(dataset, arrays: dict | None = None):
    """Success rate of the stored trajectories, read from their step infos.

    Returns (rate or None, key or None, number of successful episodes). A
    trajectory counts as successful when any of its steps reports success.
    Returns None when the dataset carries no success flag at all.
    """
    arrays = arrays or load_dataset_arrays(dataset)
    per_episode = arrays["episode_success_flags"]
    if not per_episode or any(flags is None for flags in per_episode):
        return None, arrays.get("success_key"), 0
    successes = sum(1 for flags in per_episode if any(flags))
    return successes / len(per_episode), arrays.get("success_key"), successes


# ---------------------------------------------------------------------------
# results.csv
# ---------------------------------------------------------------------------

def _format_rate(rate) -> str:
    if rate is None:
        return ""
    return f"{float(rate):.4f}"


def append_result_row(task: str, data: str, seed: int, step: int, success_rate,
                      csv_path=None) -> Path:
    """Append one row, writing the header if the file is missing or empty.

    Existing rows are never rewritten; open mode is always append.
    """
    path = Path(csv_path) if csv_path else DEFAULT_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = (not path.exists()) or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if needs_header:
            writer.writerow(CSV_HEADER)
        writer.writerow([task, data, int(seed), int(step), _format_rate(success_rate)])
        handle.flush()
    return path


def read_result_rows(csv_path=None) -> list[dict]:
    """Read results.csv into dicts with float fields; malformed rows are skipped."""
    path = Path(csv_path) if csv_path else DEFAULT_CSV
    if not path.exists():
        return []
    rows = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return []
        for raw in reader:
            try:
                task = str(raw["task"]).strip()
                kind = str(raw["data"]).strip()
                seed = int(float(raw["seed"]))
                step = int(float(raw["step"]))
                rate = float(raw["success_rate"])
            except (KeyError, TypeError, ValueError):
                continue
            if not math.isfinite(rate):  # em dash or empty cell: not a measurement
                continue
            rows.append({"task": task, "data": kind, "seed": seed,
                         "step": step, "success_rate": rate})
    return rows


# ---------------------------------------------------------------------------
# env.txt / runtime facts
# ---------------------------------------------------------------------------

def _package_version(name: str) -> str | None:
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:
        return None


def collect_runtime_facts() -> dict:
    """Facts about the machine, recorded once and merged into env.txt."""
    facts = {
        "recorded_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV", "not set"),
        "mujoco_gl": os.environ.get("MUJOCO_GL", "not set"),
    }
    versions = {}
    for package in ("gymnasium", "gymnasium-robotics", "minari", "mujoco", "torch",
                    "imageio", "matplotlib", "pandas", "numpy"):
        version = _package_version(package)
        versions[package] = version or "not installed"
    facts["packages"] = versions

    gpu = _run_quiet(["nvidia-smi"])
    if gpu:
        facts["nvidia_smi"] = gpu
    return facts


def _run_quiet(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except Exception:
        return None
    if completed.returncode != 0:
        return None
    return (completed.stdout or "").rstrip() or None


def pip_freeze() -> str | None:
    return _run_quiet([sys.executable, "-m", "pip", "freeze"])


def _merge_facts(store: dict, facts: dict) -> dict:
    for key, value in facts.items():
        if isinstance(value, dict) and isinstance(store.get(key), dict):
            store[key].update(value)
        else:
            store[key] = value
    return store


def _is_block(value) -> bool:
    """A value that needs its own indented block: a nested dict or a multiline string."""
    return isinstance(value, dict) or (isinstance(value, str) and "\n" in value)


def _render_block(value, indent: int) -> list[str]:
    pad = " " * indent
    if isinstance(value, dict):
        lines = []
        for key in sorted(value, key=str):
            sub = value[key]
            if _is_block(sub):
                lines.append(f"{pad}{key}:")
                lines.extend(_render_block(sub, indent + 2))
            else:
                lines.append(f"{pad}{key}: {sub}")
        return lines
    if isinstance(value, (list, tuple)):
        return [f"{pad}- {item}" for item in value]
    return [f"{pad}| {line}" for line in str(value).splitlines()]


def write_env_txt(store: dict) -> Path:
    """Render the merged facts into env.txt at the repo root."""
    lines = [
        "# env.txt - runtime facts for the Adroit BC baseline",
        "# Written by the scripts from what the installed versions reported:",
        "# dataset ids exactly as loaded, the success key found in info, the",
        "# observation layout that was used.",
        "",
    ]
    for key in sorted(store, key=str):
        value = store[key]
        if _is_block(value):
            lines.append(f"{key}:")
            lines.extend(_render_block(value, 2))
        else:
            lines.append(f"{key}: {value}")
        lines.append("")
    ENV_TXT.write_text("\n".join(lines))
    return ENV_TXT


def update_env_facts(**facts) -> Path:
    """Merge facts into .env_facts.json and rewrite env.txt from it."""
    store = {}
    if ENV_FACTS_JSON.exists():
        try:
            store = json.loads(ENV_FACTS_JSON.read_text())
        except Exception:
            store = {}
    store["updated_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    _merge_facts(store, facts)
    ENV_FACTS_JSON.write_text(json.dumps(store, indent=2, sort_keys=True, default=str))
    return write_env_txt(store)


def ensure_full_env_record() -> None:
    """Add machine/package facts and pip freeze once; later runs only merge."""
    if not ENV_FACTS_JSON.exists():
        update_env_facts(**collect_runtime_facts())
        freeze = pip_freeze()
        if freeze:
            update_env_facts(pip_freeze=freeze)
        return

    store = json.loads(ENV_FACTS_JSON.read_text())
    if "packages" not in store:
        update_env_facts(**collect_runtime_facts())
    if "pip_freeze" not in store:
        freeze = pip_freeze()
        if freeze:
            update_env_facts(pip_freeze=freeze)


# ---------------------------------------------------------------------------
# video
# ---------------------------------------------------------------------------

def downsample_frames(frames: list, max_frames: int) -> list:
    if max_frames <= 0 or len(frames) <= max_frames:
        return frames
    stride = math.ceil(len(frames) / max_frames)
    return frames[::stride][:max_frames]


def save_video(frames: list, path, fps: int = 30) -> Path:
    """Write mp4 through imageio's ffmpeg plugin, falling back to gif."""
    import imageio.v2 as imageio

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        imageio.mimsave(out, frames, fps=fps)
        return out
    except Exception as exc:
        fallback = out.with_suffix(".gif")
        imageio.mimsave(fallback, frames, duration=1.0 / fps, loop=0)
        print(f"[video] mp4 write failed ({type(exc).__name__}: {exc}); wrote {fallback.name}")
        return fallback
