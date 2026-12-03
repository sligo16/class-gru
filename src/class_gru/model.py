"""Standalone incremental GRU for conditional magnetic-signal prediction.

Inputs and outputs are in normalized space. History records contain BP37, FL35
and 37 conditions; each prediction contains BP37 and FL35. Conditions are the
known future measured trajectories. The default FL gain is the final G0 setting.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def _validate_dt(dt: float) -> None:
    if not math.isfinite(float(dt)) or dt <= 0:
        raise ValueError("dt must be positive and finite")


def _masked_inputs(values: torch.Tensor, mask: torch.Tensor | None):
    valid = torch.ones_like(values, dtype=torch.bool) if mask is None else mask.bool()
    return torch.where(valid, values, torch.zeros_like(values)), valid


def _history_inputs(history: torch.Tensor, mask: torch.Tensor | None):
    if history.ndim != 3 or history.shape[-1] != 109 or history.shape[1] == 0:
        raise ValueError("History must have shape [batch, nonempty time, 109]")
    if mask is not None and mask.shape != history.shape:
        raise ValueError("History mask shape differs from history")
    values, valid = _masked_inputs(history, mask)
    if not valid[:, -1, :72].all():
        raise ValueError("Initialization requires valid latest BP/FL")
    return values, valid


def _condition_inputs(condition: torch.Tensor, mask: torch.Tensor | None):
    if condition.ndim != 2 or condition.shape[-1] != 37:
        raise ValueError("Condition must have shape [batch, 37]")
    if mask is not None and mask.shape != condition.shape:
        raise ValueError("Condition mask shape differs from condition")
    return _masked_inputs(condition, mask)


def _condition_features(control, valid, previous, previous_valid):
    # A first difference is valid only when both adjacent measurements are valid.
    difference = torch.where(valid & previous_valid, control - previous, torch.zeros_like(control))
    return torch.cat((control, difference, valid.to(control.dtype)), dim=-1)


class IncrementalGRU(nn.Module):
    """G0 with a history GRU, a recurrent GRUCell and two increment heads.

    The parameter names and construction order match the original final G0.
    ``feedback_value`` is an optional training-only state entry. It overrides the
    recurrent input for one step while ``y`` remains the integration baseline.
    ``dt`` records the sampling interval; the learned increments are per sample.
    """

    def __init__(self, width: int = 256, gain: float = 1.0):
        super().__init__()
        if not math.isfinite(float(gain)) or not math.exp(-10) <= gain <= math.exp(1):
            raise ValueError("FL gain must lie in the existing exp(-10)..exp(1) scale range")
        if not isinstance(width, int) or isinstance(width, bool) or width < 1:
            raise ValueError("width must be a positive integer")
        self.kind = "G0"
        self.width = width
        self.gain = float(gain)
        self.no_heating = False
        self.output_feedback = True
        self.integrate_output = True
        self.relative_fl = False
        self.nonlinear_fl = False

        # Preserve construction order as well as names for fixed-seed parity.
        self.initializer = nn.GRU(218, width, batch_first=True)
        self.condition = nn.Sequential(nn.Linear(111, width), nn.SiLU(), nn.LayerNorm(width))
        self.feedback = nn.GRUCell(72 + width, width)
        self.bp_head, self.fl_head = nn.Linear(width, 37), nn.Linear(width, 35)
        for head in (self.bp_head, self.fl_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.log_delta_scale = nn.Parameter(torch.full((72,), math.log(.01)))
        with torch.no_grad():
            self.log_delta_scale[37:].fill_(math.log(self.gain))
        self.spec = {"kind": self.kind, "width": width, "gain": self.gain,
                     "head_width": 64, "no_heating": False}

    def encode_history(self, history, mask=None):
        values, valid = _history_inputs(history, mask)
        _, encoded = self.initializer(torch.cat((values, valid.to(values.dtype)), -1))
        return encoded[-1]

    def initialize(self, history, mask=None, dt=.001):
        """Encode real history and retain its last magnetic observation."""
        _validate_dt(dt)
        values, valid = _history_inputs(history, mask)
        _, encoded = self.initializer(torch.cat((values, valid.to(values.dtype)), -1))
        context = encoded[-1]
        return {
            "y": values[:, -1, :72], "y0": values[:, -1, :72],
            "latent": context, "context": context,
            "previous_u": values[:, -1, 72:], "previous_mask": valid[:, -1, 72:],
        }

    def prepare_chunk(self, state):
        """Keep the training chunk hook; G0 needs no reference recomputation."""
        return state

    def step(self, condition, state, mask=None, dt=.001):
        """Predict the next BP/FL values and return the continuation state."""
        _validate_dt(dt)
        control, valid = _condition_inputs(condition, mask)
        embedding = self.condition(_condition_features(
            control, valid, state["previous_u"], state["previous_mask"],
        ))
        feedback = state.get("feedback_value", state["y"])
        if feedback.shape != state["y"].shape:
            raise ValueError("Feedback override must match the predicted output shape")
        latent = self.feedback(torch.cat((feedback, embedding), -1), state["latent"])
        scale = self.log_delta_scale.clamp(-10., 1.).exp()
        bp_readout = self.bp_head(latent) * scale[:37]
        fl_readout = self.fl_head(latent) * scale[37:]
        prediction = torch.cat((
            state["y"][:, :37] + bp_readout,
            state["y"][:, 37:] + fl_readout,
        ), -1)
        new = dict(state)
        new.pop("feedback_value", None)
        new.update(
            y=prediction, latent=latent, previous_u=control, previous_mask=valid,
            delta=prediction - state["y"], readout=torch.cat((bp_readout, fl_readout), -1),
        )
        return prediction, new

    def rollout(self, history, conditions, history_mask=None, condition_mask=None,
                dt=.001, state=None):
        """Initialize once or continue from an existing state across chunks.

        Returns ``(predictions, state)`` with predictions shaped [batch, time, 72].
        An empty continuation preserves the supplied state object.
        """
        _validate_dt(dt)
        if conditions.ndim != 3 or conditions.shape[-1] != 37:
            raise ValueError("Conditions must have shape [batch, time, 37]")
        if condition_mask is not None and condition_mask.shape != conditions.shape:
            raise ValueError("Condition mask shape differs from conditions")
        state = self.initialize(history, history_mask, dt) if state is None else state
        predictions = []
        for index in range(conditions.shape[1]):
            predicted, state = self.step(
                conditions[:, index], state,
                None if condition_mask is None else condition_mask[:, index], dt,
            )
            predictions.append(predicted)
        if not predictions:
            return state["y"].new_empty((len(state["y"]), 0, 72)), state
        return torch.stack(predictions, 1), state
