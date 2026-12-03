"""Masked grouped losses and one optimizer update per complete trajectory batch."""

from __future__ import annotations

import math

import torch


def group_mse(error, mask=None):
    """Mean squared error giving BP37 and FL35 equal weight.

    For masked tensors, each group is averaged over its valid entries. A group
    with no valid entries contributes zero.
    """
    if mask is None:
        return .5 * (error[..., :37].square().mean() + error[..., 37:].square().mean())
    terms = []
    for channels in (slice(0, 37), slice(37, 72)):
        values, valid = error[..., channels], mask[..., channels]
        values = torch.where(valid, values, torch.zeros_like(values))
        terms.append(values.square().sum() / valid.sum().clamp_min(1))
    return .5 * (terms[0] + terms[1])


def _positive_integer(value, name):
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _mask(batch, name, values):
    mask = batch.get(f"{name}_mask")
    if mask is not None and mask.shape != values.shape:
        raise ValueError(f"{name} mask shape differs from its values")
    return None if mask is None else mask.bool()


def _weight(value, name):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _probability(value, name):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def _truth_history(history, condition, target, history_mask, condition_mask, target_mask, index):
    """Measured values and validity over the history ending immediately before a reset."""
    length = history.shape[1]
    first = max(0, index - length)
    past = torch.cat((target[:, first:index], condition[:, first:index]), dim=-1)
    past_mask = torch.cat((target_mask[:, first:index], condition_mask[:, first:index]), dim=-1)
    if index < length:
        past = torch.cat((history[:, index:], past), dim=1)
        past_mask = torch.cat((history_mask[:, index:], past_mask), dim=1)
    return past, past_mask


def train_batch(
    model,
    batch,
    optimizer,
    *,
    bptt_steps=256,
    increment_weight=.1,
    bias_weight=.1,
    gradient_clip=1.,
    sampling_probability=0.,
    teacher_forcing=0.,
    segment_steps=None,
):
    """Train on one batch of standardized trajectories.

    `history` is [B,L,109], `condition` is [B,T,37], and `target` is
    [B,T,72]. Same-shape Boolean masks are optional. Missing targets never
    supply feedback or loss. One optimizer update is made after accumulating
    gradients over the trajectory. At TBPTT boundaries state and cumulative
    errors keep their values but detach from the computation graph.

    `sampling_probability` (scheduled sampling) replaces only the input
    feedback slot with the previous measured output. `teacher_forcing`
    (used by the legacy long and short curricula) replaces the predicted state
    after the loss-bearing step, changing both feedback and the integration
    baseline. Each draw is per sample, and truth is used only when all 72
    measured targets at that step are valid. `segment_steps` reinitializes
    state from measured history at fixed intervals within a trajectory.
    """
    history, condition, target = batch["history"], batch["condition"], batch["target"]
    if target.ndim != 3 or target.shape[-1] != 72 or not all(target.shape[:2]):
        raise ValueError("target must have shape [nonempty batch, nonempty time, 72]")
    batch_size, length, _ = target.shape
    if condition.shape != (batch_size, length, 37):
        raise ValueError("condition must have shape [batch, time, 37]")
    if history.ndim != 3 or history.shape[0] != batch_size or not history.shape[1] or history.shape[-1] != 109:
        raise ValueError("history must have shape [batch, nonempty history, 109]")
    history_mask = _mask(batch, "history", history)
    condition_mask = _mask(batch, "condition", condition)
    target_mask = _mask(batch, "target", target)
    if target_mask is None:
        target_mask = torch.ones_like(target, dtype=torch.bool)
    if not torch.isfinite(target[target_mask]).all():
        raise FloatingPointError("Nonfinite valid training target")

    bptt = _positive_integer(bptt_steps, "bptt_steps")
    if segment_steps is not None:
        segment_steps = _positive_integer(segment_steps, "segment_steps")
    increment_weight = _weight(increment_weight, "increment_weight")
    bias_weight = _weight(bias_weight, "bias_weight")
    clip = _weight(gradient_clip, "gradient_clip")
    if not clip:
        raise ValueError("gradient_clip must be positive")
    sampling_probability = _probability(sampling_probability, "sampling_probability")
    teacher_forcing = _probability(teacher_forcing, "teacher_forcing")
    if sampling_probability and teacher_forcing:
        raise ValueError("Scheduled sampling and legacy teacher forcing are independent strategies")

    safe_target = torch.where(target_mask, target, torch.zeros_like(target))
    all_valid = bool(target_mask.all())
    first_valid = torch.ones_like(target_mask[:, :1]) if history_mask is None else history_mask[:, -1:, :72]
    if segment_steps is not None:
        reset_history_mask = torch.ones_like(history, dtype=torch.bool) if history_mask is None else history_mask
        reset_condition_mask = (
            torch.ones_like(condition, dtype=torch.bool) if condition_mask is None else condition_mask
        )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = {"state": 0., "increment": 0., "bias": 0.}
    begin, resets = 0, 0
    try:
        sampling_mask = None
        if sampling_probability:
            sampling_mask = torch.rand(batch_size, length, device=target.device) < sampling_probability
        state = model.initialize(history, history_mask)
        error_sum = torch.zeros_like(state["y"])
        valid_sum = torch.zeros_like(state["y"], dtype=torch.long)
        while begin < length:
            if begin and segment_steps is not None and begin % segment_steps == 0:
                past, past_mask = _truth_history(
                    history, condition, safe_target, reset_history_mask, reset_condition_mask, target_mask, begin,
                )
                state = model.initialize(past, past_mask)
                resets += 1
            end = min(length, (begin // bptt + 1) * bptt)
            if segment_steps is not None:
                end = min(end, (begin // segment_steps + 1) * segment_steps)

            predictions, increments = [], []
            for index in range(begin, end):
                previous = state["y"]
                if sampling_mask is not None:
                    truth = safe_target[:, index - 1] if index else history[:, -1, :72]
                    valid = target_mask[:, index - 1] if index else first_valid[:, 0]
                    use_truth = (sampling_mask[:, index] & valid.all(dim=-1))[:, None]
                    state = dict(state, feedback_value=torch.where(use_truth, truth, previous))
                prediction, state = model.step(
                    condition[:, index], state,
                    None if condition_mask is None else condition_mask[:, index],
                )
                predictions.append(prediction)
                increments.append(prediction - previous)
                if teacher_forcing:
                    draw = torch.rand((batch_size, 1), device=target.device) < teacher_forcing
                    use_truth = draw & target_mask[:, index].all(dim=-1, keepdim=True)
                    state = dict(state, y=torch.where(use_truth, safe_target[:, index], prediction))

            prediction, increments = torch.stack(predictions, 1), torch.stack(increments, 1)
            mask = target_mask[:, begin:end]
            error = torch.where(mask, prediction - safe_target[:, begin:end], torch.zeros_like(prediction))
            previous_truth = torch.cat((
                history[:, -1:, :72] if begin == 0 else safe_target[:, begin-1:begin],
                safe_target[:, begin:end-1],
            ), 1)
            previous_mask = torch.cat((
                first_valid if begin == 0 else target_mask[:, begin-1:begin],
                target_mask[:, begin:end-1],
            ), 1)
            previous_truth = torch.where(previous_mask, previous_truth, torch.zeros_like(previous_truth))
            increment_error = increments - (safe_target[:, begin:end] - previous_truth)
            if all_valid:
                prefix_steps = torch.arange(begin+1, end+1, device=error.device, dtype=error.dtype)
                prefix_bias = (error.cumsum(1) + error_sum[:, None]) / prefix_steps[None, :, None]
                components = {
                    "state": group_mse(error),
                    "increment": group_mse(increment_error),
                    "bias": group_mse(prefix_bias),
                }
            else:
                prefix_count = mask.long().cumsum(1) + valid_sum[:, None]
                prefix_bias = (error.cumsum(1) + error_sum[:, None]) / prefix_count.clamp_min(1)
                components = {
                    "state": group_mse(error, mask),
                    "increment": group_mse(increment_error, mask & previous_mask),
                    "bias": group_mse(prefix_bias, prefix_count > 0),
                }
            weight = (end - begin) / length
            loss = weight * (
                components["state"] + increment_weight * components["increment"] + bias_weight * components["bias"]
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training objective")
            loss.backward()
            for name, value in components.items():
                totals[name] += weight * float(value.detach())
            error_sum = (error_sum + error.sum(1)).detach()
            valid_sum = valid_sum + mask.long().sum(1)
            state = {
                name: value.detach() if isinstance(value, torch.Tensor) else value for name, value in state.items()
            }
            begin = end

        parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
        squared = sum(parameter.grad.detach().double().square().sum() for parameter in parameters)
        norm = squared.sqrt() if parameters else torch.tensor(0.)
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite training gradient")
        if norm > clip:
            for parameter in parameters:
                parameter.grad.mul_((clip / (norm + 1e-12)).to(parameter.grad.dtype))
        optimizer.step()
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise

    return {
        "completed": True,
        **totals,
        "loss": totals["state"] + increment_weight * totals["increment"] + bias_weight * totals["bias"],
        "gradient_norm": float(norm),
        "steps": length,
        "tapes": batch_size,
        "observations": int(target_mask.any(-1).sum()),
        "resets": resets,
        "bptt_steps": bptt,
        "segment_steps": segment_steps,
        "sampling_probability": sampling_probability,
        "teacher_forcing": teacher_forcing,
    }
