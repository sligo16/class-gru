"""Training schedules kept separate from recurrent and loss computations."""

from dataclasses import dataclass
import math


STRATEGIES = ("free", "long", "short", "pe", "ss")


@dataclass(frozen=True)
class Schedule:
    steps: int
    learning_rate_factor: float
    teacher_forcing: float = 0.0
    sampling_probability: float = 0.0
    segment_steps: int | None = None


def schedule(strategy, recipe, *, elapsed_s, points, tapes, rng):
    """Select one tape length and training settings before the next update."""
    horizons = recipe["horizons"]
    forcing, sampling, segment = 0.0, 0.0, None
    if strategy in ("long", "short"):
        progress = min(1.0, elapsed_s / (recipe["hours"] * 3600))
        steps = horizons[min(len(horizons) - 1, int(progress * len(horizons)))]
        forcing = max(0.0, 1.0 - progress / recipe["teacher_forcing_zero_fraction"])
    elif strategy in ("free", "pe", "ss"):
        quota = recipe["point_quota"]
        progress = min(1.0, points / quota)
        steps = int(rng.choice(horizons, p=recipe["probabilities"]))
        if strategy == "pe":
            exposure = tapes / recipe["tape_quota"]
            segments = recipe["exposure_segments"]
            if exposure < 0.5:
                segment = segments[min(len(segments) - 1, int(2 * exposure * len(segments)))]
        elif strategy == "ss":
            sampling = recipe["sampling_initial_probability"] * max(
                0.0, 1.0 - points / max(1.0, recipe["sampling_zero_fraction"] * quota)
            )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    return Schedule(steps, 0.1 + 0.45 * (1 + math.cos(math.pi * progress)), forcing, sampling, segment)
