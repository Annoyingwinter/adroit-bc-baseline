# Brief for Doubao (InstaBox) — write train_bc.py + eval_random.py

Standing rule (2026-12-01): code is written and comprehensively checked by
Doubao CLI on the InstaBox instance first; flexing verifies and delivers.
Do NOT write the training code by hand in chat.

## Spec source

`~/workspace/user/files/handoff-muse-dexhand_0_pjk8.md`, section 2 (task 2),
plus the repo skeleton in this directory (README.md, configs/bc_mlp.yaml,
results/results.csv header, results/prediction.md).

## What to build

- `train_bc.py`: BC-MLP (obs -> action, 3x256, MSE, Adam 1e-3), 50k steps,
  eval 50 episodes every 5k steps, per task x data (expert/human) x seed
  (0/1/2). Appends rows (task, data, seed, step, success_rate) to
  results/results.csv. One command must reproduce a run.
- `eval_random.py`: random-policy baseline, 50 episodes per task.
- Expert-replay upper bound: success rate of expert trajectories in the dataset.
- Curve-plot script: results/curves.png, 4 subplots from results.csv.
- Each task: record a <=10s GIF/MP4 of the best policy.

## Rules from the handoff

- New conda env `dexhand`, python 3.10; never touch the LIBERO env.
- Confirm env/dataset IDs at runtime (`minari list remote | grep -i -E
  "door|pen|hammer|relocate"`); write the actual IDs in the README/env.txt.
- Numbers only from real runs; unrun cells stay `—`. No "first / SOTA /
  proposed" language anywhere. Do not mix in the LIBERO 96% — separate work.
- Stop and report if one task-seed exceeds 1 hour.
- Budget: 4060 only, no paid compute. The 4060 is currently OFF — write and
  smoke-check the code only; do not start the 24 training runs until the
  route (4060 / Kaggle / L40S) is picked and the user's pre-run predictions
  are recorded in results/prediction.md.

## Blocker note (2026-12-05)

The InstaBox instance itself is currently Stopped (desiredState stopped,
updated 2026-12-05 09:00:41 CST) and its keepalive timer has not logged a
tick since 09:41 CST. Restart the instance / reinstall the keepalive timer
before running Doubao here — see the keepalive fix in
`~/workspace/goals/instabox/files/instabox-external-keepalive.sh`
(HOME export added 2026-12-05; live copy still needs reinstall).
