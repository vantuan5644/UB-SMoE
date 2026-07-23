"""Pseudo-gradient magnitude calibration (``pg_relative_scale``).

PG shares the ``.grad`` buffers with the real task gradient, so its magnitude has to be
commensurate with that gradient. The legacy absolute injection was not: ``compute_pseudo_gradient``
divides the round's expert delta by ``eta * Gamma`` (~1e-4), inflating PG ~1e4, which then swamped
the task signal (OLMoE k=8 accuracy 0.4297 -> 0.3450). Relative scaling rescales the whole
injection to ``pg_relative_scale`` x the real gradient norm instead. These gates check the three
properties that fix depends on: the caller sets the magnitude, direction survives the rescale, and
the reference gradient is measured once per accumulation cycle.
"""

import math

import torch

from ub_smoe.trainer import PseudoGradTrainer


def _target_norm_probe(gamma: float, accum: int) -> PseudoGradTrainer:
    """A bare trainer carrying only what ``_pg_target_norm`` reads (no Trainer.__init__)."""
    probe = PseudoGradTrainer.__new__(PseudoGradTrainer)
    probe.pg_relative_scale = gamma
    probe._pg_microstep = 0
    probe._cached_real_grad_norm = 0.0
    probe.args = type("Args", (), {"gradient_accumulation_steps": accum})()
    return probe


def _one_param_model(grad: torch.Tensor) -> torch.nn.Module:
    param = torch.nn.Parameter(torch.zeros_like(grad))
    param.grad = grad
    model = torch.nn.Module()
    model.register_parameter("w", param)
    return model


def test_injected_norm_equals_requested_target():
    """Whatever the raw PG magnitude, the injection lands at exactly the requested norm."""
    for target in (0.5, 3.0, 17.25):
        p1 = torch.nn.Parameter(torch.zeros(4, 6))
        p2 = torch.nn.Parameter(torch.zeros(3))
        torch.manual_seed(0)
        pending = [(p1, torch.randn(4, 6) * 5.0), (p2, torch.randn(3) * 0.1)]
        PseudoGradTrainer._rescale_and_add(pending, target)
        total = math.sqrt(float(p1.grad.pow(2).sum()) + float(p2.grad.pow(2).sum()))
        assert math.isclose(total, target, rel_tol=1e-5), f"requested {target}, got {total}"


def test_injected_norm_independent_of_raw_pg_magnitude():
    """PG scaled up 1000x must inject identically -- the raw magnitude carries no information."""
    def run(scale: float) -> torch.Tensor:
        torch.manual_seed(1)
        p = torch.nn.Parameter(torch.zeros(5, 5))
        PseudoGradTrainer._rescale_and_add([(p, torch.randn(5, 5) * scale)], 2.0)
        return p.grad.clone()

    assert torch.allclose(run(1.0), run(1000.0), atol=1e-5), "raw PG magnitude leaked in"


def test_norm_rescale_preserves_direction():
    """Rescaling is a positive scalar multiple: every relative proportion is untouched."""
    torch.manual_seed(2)
    g1, g2 = torch.randn(4, 6), torch.randn(3)
    p1, p2 = torch.nn.Parameter(torch.zeros(4, 6)), torch.nn.Parameter(torch.zeros(3))
    raw = torch.cat([g1.flatten(), g2.flatten()])
    PseudoGradTrainer._rescale_and_add([(p1, g1.clone()), (p2, g2.clone())], 1.0)
    out = torch.cat([p1.grad.flatten(), p2.grad.flatten()])
    cos = torch.dot(out, raw) / (out.norm() * raw.norm())
    assert cos > 1 - 1e-6, f"direction changed under norm rescale (cos={cos:.6f})"


def test_rescale_to_zero_injects_nothing():
    """A zero target must yield zeros, not a division by zero."""
    p = torch.nn.Parameter(torch.zeros(4))
    PseudoGradTrainer._rescale_and_add([(p, torch.randn(4))], 0.0)
    assert float(p.grad.abs().sum()) == 0.0


def test_real_grad_norm_measured_once_per_accumulation_cycle():
    """Measure on the cycle's first micro-batch, reuse for the rest, re-measure on the next cycle.

    Re-measuring mid-cycle would fold PG (injected into earlier micro-batches) back into its own
    reference and compound ``pg_relative_scale`` once per micro-batch.
    """
    accum, gamma = 4, 0.1
    probe = _target_norm_probe(gamma, accum)
    model = _one_param_model(torch.full((4,), 0.5))  # norm 1.0

    first = probe._pg_target_norm(model)
    assert math.isclose(first, gamma * 1.0, rel_tol=1e-6)

    model.w.grad = torch.full((4,), 50.0)  # contaminate .grad mid-cycle
    for _ in range(accum - 1):
        assert math.isclose(probe._pg_target_norm(model), first, rel_tol=1e-6), (
            "target drifted mid-cycle -- pg_relative_scale is compounding per micro-batch"
        )

    assert math.isclose(probe._pg_target_norm(model), gamma * 100.0, rel_tol=1e-6), (
        "new accumulation cycle did not re-measure the real gradient"
    )


def test_zero_real_gradient_gives_zero_target():
    """A fully-masked micro-batch (no real gradient) yields a zero target rather than exploding."""
    probe = _target_norm_probe(0.1, 1)
    model = _one_param_model(torch.zeros(4))
    assert probe._pg_target_norm(model) == 0.0
