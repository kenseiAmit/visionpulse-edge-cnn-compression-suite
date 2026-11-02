import math
import torch
from visionpulse.compression.in_training.pruning import compute_sparsity_schedule
from visionpulse.compression.in_training.distillation import (
    MobileNetV3_Household_Small,
    _knowledge_distillation_loss,
)


def test_cubic_sparsity_schedule_monotonic():
    vals = compute_sparsity_schedule(
        initial_sparsity=0.0,
        final_sparsity=0.35,
        start_epoch=1,
        end_epoch=8,
        epochs=10,
        schedule_type="cubic",
    )
    assert len(vals) == 10
    assert math.isclose(vals[0], 0.0, abs_tol=1e-6)
    assert math.isclose(vals[-1], 0.35, abs_tol=1e-6)
    assert all(vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1))


def test_linear_and_exponential_schedules():
    lin = compute_sparsity_schedule(0.0, 0.4, 0, 8, 10, schedule_type="linear")
    exp = compute_sparsity_schedule(0.0, 0.4, 0, 8, 10, schedule_type="exponential")
    assert math.isclose(lin[4], 0.2, abs_tol=1e-6)
    assert 0.0 < exp[4] < 0.4


def test_kd_student_forward_and_loss():
    student = MobileNetV3_Household_Small(num_classes=10, width_mult=0.6, linear_size=256, dropout=0.2)
    x = torch.randn(2, 3, 32, 32)
    logits_s = student(x)
    logits_t = torch.randn(2, 10)
    targets = torch.tensor([1, 7])
    assert logits_s.shape == (2, 10)
    loss = _knowledge_distillation_loss(logits_s, logits_t, targets, temperature=4.0, alpha=0.7)
    assert torch.isfinite(loss) and loss.item() > 0.0
