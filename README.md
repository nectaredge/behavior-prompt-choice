# Does the choice of demonstration matter for the behavior prompting model?

We ran the public models of [What Enables In-Context Behavior Prompting for Manipulation?](https://arxiv.org/abs/2606.30457)
with every demonstration on the same start scenes. The choice of demonstration changes the result.

**[See the results as a page](https://nectaredge.github.io/behavior-prompt-choice/)**, with the drawings and the arm videos (`docs/`).

| Test | Average demonstration | Better | Worse |
| --- | --- | --- | --- |
| DrawAnything-Sim, 43 unseen drawings: error in pixels, lower is better | 4.18 | 3.46 | 5.01 |
| LIBERO-Gen Combination, 10 unseen tasks: success | 77.7% | 80.9% | 68.5% |

- **Drawing:** the better of five demonstrations gives 17.3% lower error than the average one (95% interval 13.7 to 21.4), on
  43 of 43 drawings. Every run is scored against the same five drawings of its task. This score was added after the first
  results; the one fixed before the run gives 16.3% (see below).
- **Simulated arm:** the better of ten demonstrations adds about 3 points and the worse one costs about 9. The effect sits in
  four of the ten tasks, so the intervals (1.0 to 5.9 and 1.1 to 21.0) are approximate.
  Without the most extreme task, the gain is 2.3 points and the loss is 4.0.
- **How better and worse were picked:** on half of the start scenes, then scored on the other half. They were found by running
  all of them, not chosen in advance.
- **Check against the paper:** with the authors' protocol we get an error of 3.58 (paper: 3.43) and 77.0% success (paper:
  79.1%). The paper averages three models, and one is public.

## The drawing test

`run_draw.py` runs the public DrawAnything-Sim model
([code](https://github.com/real-stanford/behavior_prompting), MIT) with every demonstration of each unseen drawing on the
same start scenes, so that demonstrations can be compared with each other.

    python run_draw.py <behavior_prompting clone> <data folder> <output folder>

The data folder holds `drawanything_sim_behavior_prompting.ckpt`
([model](https://huggingface.co/austinpatel/bp_drawanything_sim), revision `e50c719`) and `eval_handmade.zarr`, unpacked from
`eval_handmade.zarr.zip` ([data](https://huggingface.co/datasets/austinpatel/drawanything_sim), revision `e6da885`).
Neither is in this repository.

- Each run is scored twice: `own` against the drawing of its own demonstration, as the authors' evaluation does, and
  `common` against the first demonstration's drawing. Both are the lowest Chamfer distance of the run, in pixels, and `null` if
  the pen never touched the board. `common` favours the first demonstration, whose own drawing it is, and `own` moves the
  target with the demonstration, so every executed action is saved too (`<n>.npz`) and any other target can be scored later.
- Scenes are the authors' seeds, 10000 to 10031. Their evaluation gives scene `10000 + i` the demonstration `i % 5`, so
  the runs with `demo == (scene - 10000) % 5` are the ones to compare with the published error (3.43, three models; one
  is public).
- The simulator is stepped without the scoring and drawing it does on steps where nothing can change. `check_sim.py` (same
  arguments) replays recorded demonstrations and compares observations and best scores with the unmodified simulator
  behind the authors' own wrapper.
- `hashes.py` prints hashes of decoded pictures. With imagecodecs 2023.9.18 on x86: targets `6646a38e7b22`, frames
  `c7f25b94aa3b`. A difference means that another picture decoder version is in use.
- The authors stop a batch early once no cursor has moved for two seconds; this script always runs the 400 steps.
- The checkpoint is read with `weights_only=True` and a short list of allowed types.

`rescore.py` then replays the saved actions and scores every run against all five drawings of its task. `python analyse_draw.py
<output folder>/all-targets` gives the numbers: how much lower the error is with the better demonstration than with the average
one, on the 43 drawings that were not in a small trial, when the demonstration is picked on half of the start scenes and scored
on the other half.

Two versions of that number matter. The one fixed before the run uses `own`, where the target moves with the demonstration, so
an easy drawing can look like a good demonstration. `all5` gives every demonstration the same five targets and does not have
that problem, but it was added after the first results. Report `all5` and say so.

## The simulated arm

    MUJOCO_GL=egl python run_arm.py <behavior_prompting clone, with deps/LIBERO> <data folder> <output folder>

`run_arm.py` asks the same question on the ten unseen tasks of LIBERO-Gen Combination: ten demonstrations of each task, all
on the same 50 start states, scored by success. It uses the authors' own runner and changes which demonstration each
start state gets. The runs with `demo == scene % 10` (round 0) follow the authors' evaluation, with other random noise, to
compare with the published success rate (79.1%, three models; one is public). `python analyse_arm.py <output folder>`
gives the numbers, in the same way as for the drawings. It was committed seven minutes after the full run started, when only
round 0 had been looked at. With ten uneven tasks its intervals are approximate and probably too narrow.

## Results

`results/` holds the scores of all 13,000 runs of 22 December 2026 (`draw-scores.csv.gz`, `arm-scores.csv.gz`), the output of
the two analysis scripts on them, and the package versions. Both scripts also read these files directly.

Limits: one public checkpoint for each test, one run for each demonstration and start scene, and the authors' own
demonstrations. The better demonstration was found by running all of them, not chosen in advance. The intervals resample the
drawings or tasks, not the start scenes.

## Licence

MIT, for the code and the scores (see `LICENSE`). The models, data and simulators belong to their authors.
The demonstration drawings and arm recordings shown on the page (`docs/media/*-shown*`) come from the authors' datasets
[drawanything_sim](https://huggingface.co/datasets/austinpatel/drawanything_sim) and
[libero_gen_spatial_combination_hdf5](https://huggingface.co/datasets/austinpatel/libero_gen_spatial_combination_hdf5),
MIT, Copyright (c) 2026 Austin Patel.
