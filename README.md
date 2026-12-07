# adroit-bc-baseline

Behaviour-cloning baseline on the Adroit 24-DoF dexterous hand (MuJoCo), 4 tasks: door / pen / hammer / relocate. Expert and human demonstrations from D4RL/Minari, 3 seeds each. This is a reproduction of a public benchmark baseline, not a research result.

## Results

Numbers only from real runs. A cell with `—` has not been run yet; nothing here is estimated.

| task | random | expert replay | BC (expert) | BC (human) |
|---|---|---|---|---|
| door | 0.0000 | 0.9794 | 1.0000 ± 0.0000 | 0.1600 ± 0.0693 |
| pen | 0.1000 | 0.8330 | 0.8800 ± 0.0000 | 0.6867 ± 0.0306 |
| hammer | 0.0000 | 0.7752 | 1.0000 ± 0.0000 | 0.1400 ± 0.0200 |
| relocate | 0.0000 | 0.9868 | 1.0000 ± 0.0000 | 0.0200 ± 0.0000 |

BC numbers in the table are the mean ± sample std of the **best checkpoint** over seeds 0/1/2 (each seed's best of its 10 evals at 50 episodes each); see `results/results.csv` for the per-seed rows. For reference, the **final checkpoint** (step 50000) means are lower on human data: door expert 1.0000 / human 0.0400, pen expert 0.8333 / human 0.6000, hammer expert 1.0000 / human 0.1067, relocate expert 0.9933 / human 0.0000.

Demonstration data size (episodes, from `env.txt`): expert — door 5000, pen 4958, hammer 5000, relocate 5000; human — 25 episodes on every task. Random is 50 episodes; expert replay is the dataset trajectories.

Success rate = fraction of evaluation episodes with `info["success"]` (key name as found in the installed version).

## Curves

`results/curves.png` — success rate vs training step, 4 subplots (one per task). Generated from `results/results.csv` (248 rows).

## Videos

Best-policy rollouts, ≤10 s each, recorded in MuJoCo (`render_mode='rgb_array'`, for viewing only — the policy itself takes the state vector, not video): `results/door_best.mp4`, `results/pen_best.mp4`, `results/hammer_best.mp4`, `results/relocate_best.mp4`.

## Observations

- Expert data beats human data on every task, by a lot on door (1.00 vs 0.16), hammer (1.00 vs 0.14) and relocate (1.00 vs 0.02); the gap is smallest on pen (0.88 vs 0.69).
- BC with expert data matches or beats expert replay on door, hammer and relocate (1.00 vs 0.98, 0.78, 0.99), and is close on pen (0.88 vs 0.83).
- Hardest task for BC-human is relocate (0.02), then hammer (0.14) and door (0.16); pen-human is the only human run above 0.5.

## Reproduce

Hardware: Kaggle free GPU, 2× Tesla T4 (15GB each). Budget: no paid compute. Full training took 1h 35m 52s (20:51–22:27, 2026-12-07); GPU quota used 02:13 / 30h that week. The 4060 workstation was the original plan, but its pip install ran at ~36 kB/s and its Tailscale tunnel was down that morning, so training moved to Kaggle per the user's choice.

```bash
conda create -n dexhand python=3.10 -y && conda activate dexhand
pip install "gymnasium-robotics>=1.2" "minari[all]" mujoco torch imageio[ffmpeg] matplotlib pandas
export MUJOCO_GL=egl
python train_bc.py --task door --data expert --seed 0
python eval_random.py --task door
```

Environment and dataset IDs are whatever the installed versions report — run `minari list remote | grep -i -E "door|pen|hammer|relocate"` first and record the actual IDs in `env.txt`. Expected names: `D4RL/door/expert-v2`, `D4RL/door/human-v2`, etc.

## Next steps

ACT / Diffusion Policy on door, tactile sensing, Isaac Lab. (Only if time allows; not part of this baseline.)

## Pre-run predictions

See `results/prediction.md` — the author's own predictions, recorded before training.
