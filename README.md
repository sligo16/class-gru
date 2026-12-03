# CLASS-GRU

CLASS-GRU predicts 37 magnetic-probe (BP) and 35 flux-loop (FL) signals from a measured history and known subsequent operating and auxiliary heating conditions. It encodes the history once, then predicts and accumulates magnetic increments every millisecond. Inference feeds back the previous prediction.

This standalone release contains the model, training objective, training schedules and prepared-data interface. 
## Install and try the model

Use Python 3.12 or later with PyTorch 2.5 or later. For GPU training, install a CUDA build of PyTorch suited to the machine before installing this package.

```shell
python -m pip install -e .
class-gru demo --strategy free
class-gru demo --strategy long
class-gru demo --strategy ss
```

Each demo generates a small synthetic batch in memory, takes one optimizer step, reloads the weights and checks free-running predictions. The short demo lengths and probabilities are for smoke testing; the training schedules are in [configs/training.json](configs/training.json).

## Train with your prepared data

```shell
class-gru train --config configs/training.json --strategy free --data /path/to/prepared --output runs/free-17 --seed 17 --device cuda
```

Use `--updates 1 --device cpu` to check the input path with one update. The `--output` directory must be new. The CLI records the resolved configuration and per-update loss, and saves the final model for inference as `model.pt`. The time cap is checked before starting each update. This runner starts fresh and does not manage multi-GPU scheduling, validation checkpoint selection or resumption.

The prepared directory is read-only and uses the original effective-interval array layout:

```text
prepared/
  splits.json                   # train/validation lists of shot IDs
  effective_intervals.json      # shot ID -> list of [start, stop] pairs; stop is exclusive
  normalization_active.json     # mean and std arrays of length 109, fitted on training only
  records/<shot>/
    values.npy                  # [N, 109], values before standardization
    status.npy                  # [N, 109], 1 = valid, other codes = unavailable
    time.npy                    # [N], aligned measurement times in seconds
```

Write each interval as a two-element JSON array, e.g. `[0, 10500]` for 10,500 rows. The reader does not align raw records or fit normalization. Provide already aligned 1 kHz records and the corresponding effective intervals. Sampling selects a duration per batch when mixed, a legal shot uniformly, then a legal start uniformly within that shot. History and prediction fit within the same interval. Invalid input values are zeroed after standardization and retain their validity masks.

The 109 columns are ordered as BP (37), FL (35), IP (1), Vloop (1), PF (14), IC (1), NBI (8), LHW (4), ECRH (4), and ICRF (4). The last 37 columns are the conditioning variables; the first 72 are the magnetic outputs.

## Training schedules

| Strategy | Behaviour |
|---|---|
| `free` | Default G0 configuration. Mixes 1,000, 5,000 and 10,000 steps with batch-level probabilities 0.2, 0.4 and 0.4. Uses one initialization per trajectory and prediction feedback from the first update. |
| `long` | Uses 1, 16, 64, 256, 1,024 and 5,000 prediction steps in successive sixths of the wall-time budget. The original teacher-forcing probability goes from 1 to 0 in the first 30% of that budget; replacing the magnetic state changes both feedback and the next increment's integration reference. |
| `short` | Keeps the same teacher-forcing schedule as `long` and always uses 8 prediction steps. |
| `pe` | Keeps mixed trajectory lengths and lengthens the interval between true-history reinitializations in the first half of the trajectory-count quota. The second half is fully free-running. |
| `ss` | Keeps mixed trajectory lengths. The probability of using measured magnetic feedback decays from 0.2 to 0 over the first 15% of the supervised-point quota. Only the input feedback is replaced; the integration reference remains the previous prediction. |

The long and short recipes port the stage-one rollout and teacher-forcing schedules onto the final G0 model and loss. The three loss terms are BP/FL-balanced MSEs on levels, adjacent increments and the running mean residual, weighted 1, 0.1 and 0.1. TBPTT cuts gradients while passing the numerical state forward; the optimizer updates once per batch of trajectories.

## Continuous inference

Supply a NumPy archive containing standardized `history` shaped **[B, 500, 109]** and `condition` shaped **[B, T, 37]**. Optional Boolean `history_mask` and `condition_mask` match the associated shapes. Omit a mask only if every value in that input is valid. All 72 magnetic channels at the last history point must be valid. Conditions start immediately after the history and do not include magnetic target values.

```shell
class-gru predict --checkpoint runs/free-17/model.pt --input /path/to/input.npz --output runs/prediction.npz --device cuda
```

The archive contains `prediction` shaped **[B, T, 72]** in standardized units. To recover the original scale, multiply by the first 72 training standard deviations and add the corresponding means. To continue in chunks in Python, pass the state returned from one call to the next, without reinitializing:

```python
prediction, state = model.rollout(history, condition, history_mask, condition_mask)
continuation, state = model.rollout(None, next_condition, condition_mask=next_mask, state=state)
```

For local checks: `python -m pip install -e ".[test]"` and `python -m pytest -q`.
