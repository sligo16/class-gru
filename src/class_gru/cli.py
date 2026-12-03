"""Train on separately supplied records, or predict from a prepared batch."""

import argparse
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from .data import PreparedData, fake_batch
from .model import IncrementalGRU
from .strategies import STRATEGIES, schedule
from .training import train_batch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def select_device(name):
    return "cuda" if name == "auto" and torch.cuda.is_available() else "cpu" if name == "auto" else name


def save_model(handle, model, settings):
    torch.save({"format": "class-gru-v1", "settings": settings, "model": model.state_dict()}, handle)


def load_model(handle, device):
    state = torch.load(handle, map_location="cpu", weights_only=True)
    if state["format"] != "class-gru-v1":
        raise ValueError("Expected a checkpoint produced by the standalone CLASS-GRU CLI")
    model = IncrementalGRU(**state["settings"]).to(device)
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


def train(args):
    device = select_device(args.device)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    recipe = config["recipes"][args.strategy]
    seed = recipe["seeds"][0] if args.seed is None else args.seed
    hours = recipe["hours"] if args.hours is None else args.hours
    if not math.isfinite(hours) or hours <= 0 or (args.updates is not None and args.updates <= 0):
        raise ValueError("Training hours and optional update cap must be positive")
    recipe = {**recipe, "hours": hours}
    settings = config["training"]
    model_settings = config["model"]
    mixed = args.strategy in ("free", "pe", "ss")
    data = PreparedData(args.data, partition="train", seed=seed)
    set_seed(seed)
    model = IncrementalGRU(**model_settings).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    if mixed:
        # The original mixed-trajectory runner separates model and training RNG seeds.
        set_seed(seed + 1_000_000)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(
        json.dumps(
            {"strategy": args.strategy, "seed": seed, "model": model_settings,
             "training": settings, "recipe": recipe}, indent=2
        ) + "\n", encoding="utf-8"
    )
    started = time.monotonic()
    iteration = tapes = points = 0
    with (args.output / "history.jsonl").open("x", encoding="utf-8") as stream:
        while args.updates is None or iteration < args.updates:
            elapsed = time.monotonic() - started
            if elapsed >= hours * 3600:
                break
            plan = schedule(args.strategy, recipe, elapsed_s=elapsed, points=points, tapes=tapes, rng=data.rng)
            batch = data.sample(plan.steps, settings["batch_size"], device, mixed=mixed)
            lr = settings["learning_rate"] * plan.learning_rate_factor
            for group in optimizer.param_groups:
                group["lr"] = lr
            report = train_batch(
                model, batch, optimizer,
                bptt_steps=recipe.get("bptt_steps", settings["bptt_steps"]),
                increment_weight=settings["increment_weight"], bias_weight=settings["bias_weight"],
                gradient_clip=settings["gradient_clip"], teacher_forcing=plan.teacher_forcing,
                sampling_probability=plan.sampling_probability, segment_steps=plan.segment_steps,
            )
            iteration += 1
            tapes += report["tapes"]
            points += report["observations"]
            stream.write(json.dumps(
                {"update": iteration, "seen_points": points, "seen_tapes": tapes,
                 "elapsed_s": time.monotonic() - started, "learning_rate": lr,
                 "teacher_forcing": plan.teacher_forcing, "sampling_probability": plan.sampling_probability,
                 "segment_steps": plan.segment_steps, **report}, allow_nan=False
            ) + "\n")
            stream.flush()
    if iteration == 0:
        raise RuntimeError("No training update completed")
    save_model(args.output / "model.pt", model, model_settings)
    print(f"Saved {args.output / 'model.pt'} after {iteration} update(s).")


def forward_batch(model, batch):
    with torch.inference_mode():
        predicted, _ = model.rollout(
            batch["history"], batch["condition"], batch.get("history_mask"), batch.get("condition_mask")
        )
    return predicted


def predict(args):
    device = select_device(args.device)
    model = load_model(args.checkpoint, device)
    with np.load(args.input, allow_pickle=False) as source:
        batch = {
            name: torch.as_tensor(source[name], dtype=dtype, device=device)
            for name, dtype in (("history", torch.float32), ("condition", torch.float32),
                                ("history_mask", torch.bool), ("condition_mask", torch.bool))
            if name in source or name in {"history", "condition"}
        }
    prediction = forward_batch(model, batch).cpu().numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, prediction=prediction)
    print(f"Saved {args.output}, shape={prediction.shape}.")


def demo(args):
    device = select_device(args.device)
    if torch.device(device).type == "cpu":
        torch.set_num_threads(1)
    set_seed(17)
    settings = {"width": 256, "gain": 1.0}
    model = IncrementalGRU(**settings).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    batch = fake_batch(steps=8 if args.strategy == "short" else 16, batch_size=2, device=device, seed=17)
    report = train_batch(
        model, batch, optimizer, bptt_steps=8,
        teacher_forcing=0.5 if args.strategy in ("long", "short") else 0.0,
        sampling_probability=0.2 if args.strategy == "ss" else 0.0,
        segment_steps=8 if args.strategy == "pe" else None,
    )
    buffer = io.BytesIO()
    save_model(buffer, model, settings)
    buffer.seek(0)
    restored = load_model(buffer, device)
    model.eval()
    prediction = forward_batch(restored, batch)
    torch.testing.assert_close(prediction, forward_batch(model, batch), rtol=0, atol=0)
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite prediction in demo")
    print(json.dumps({
        "strategy": args.strategy, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training": report, "prediction_shape": list(prediction.shape), "checkpoint_round_trip": True,
    }, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="class-gru", description=__doc__)
    commands = parser.add_subparsers(required=True)
    example = commands.add_parser("demo", help="Train and predict on generated tensors")
    example.add_argument("--strategy", choices=STRATEGIES, default="free")
    example.add_argument("--device", default="cpu")
    example.set_defaults(handler=demo)
    fit = commands.add_parser("train", help="Train from a prepared experiment directory")
    fit.add_argument("--config", type=Path, required=True)
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True, help="New directory for the model and loss log")
    fit.add_argument("--strategy", choices=STRATEGIES, default="free")
    fit.add_argument("--seed", type=int)
    fit.add_argument("--hours", type=float, help="Override the wall-time budget and wall-time recipes")
    fit.add_argument("--updates", type=int, help="Optional cap on completed optimizer updates")
    fit.add_argument("--device", default="auto")
    fit.set_defaults(handler=train)
    infer = commands.add_parser("predict", help="Free-running inference on a standardised NPZ batch")
    infer.add_argument("--checkpoint", type=Path, required=True)
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--output", type=Path, required=True, help="New .npz file")
    infer.add_argument("--device", default="auto")
    infer.set_defaults(handler=predict)
    args = parser.parse_args(argv)
    args.handler(args)
