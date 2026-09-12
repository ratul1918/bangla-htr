import pytest
import torch

from src.training.scheduler import build_scheduler


def _optimizer():
    return torch.optim.AdamW([torch.nn.Parameter(torch.tensor(1.0))], lr=3e-4)


def test_onecycle_counts_optimizer_steps_after_accumulation():
    scheduler, interval = build_scheduler(
        _optimizer(),
        {
            "scheduler": "onecycle",
            "epochs": 2,
            "learning_rate": 3e-4,
            "gradient_accumulation_steps": 4,
        },
        batches_per_epoch=10,
    )
    assert interval == "batch"
    assert scheduler.total_steps == 6


def test_warmup_cosine_uses_accumulated_optimizer_step_count():
    scheduler, interval = build_scheduler(
        _optimizer(),
        {
            "scheduler": "warmup_cosine",
            "epochs": 2,
            "warmup_steps": 1,
            "gradient_accumulation_steps": 4,
        },
        batches_per_epoch=10,
    )
    assert interval == "batch"
    schedule = scheduler.lr_lambdas[0]
    assert schedule(0) == pytest.approx(1.0)
    assert schedule(6) == pytest.approx(0.0)


def test_scheduler_rejects_invalid_accumulation():
    with pytest.raises(ValueError, match="gradient_accumulation_steps"):
        build_scheduler(
            _optimizer(),
            {"scheduler": "warmup_cosine", "gradient_accumulation_steps": 0},
            batches_per_epoch=10,
        )


def test_warmup_cosine_honors_epoch_warmup_and_nonzero_floor():
    optimizer = _optimizer()
    scheduler, interval = build_scheduler(
        optimizer,
        {
            "scheduler": "warmup_cosine",
            "epochs": 4,
            "warmup_epochs": 1,
            "min_lr": 1e-6,
            "gradient_accumulation_steps": 2,
        },
        batches_per_epoch=4,
    )
    assert interval == "batch"
    schedule = scheduler.lr_lambdas[0]
    assert schedule(0) == pytest.approx(0.5)
    assert schedule(8) * 3e-4 == pytest.approx(1e-6)


def test_plateau_honors_nonzero_learning_rate_floor():
    optimizer = _optimizer()
    scheduler, interval = build_scheduler(
        optimizer,
        {
            "scheduler": "plateau",
            "scheduler_factor": 0.1,
            "scheduler_patience": 0,
            "min_lr": 1e-5,
            "gradient_accumulation_steps": 1,
        },
        batches_per_epoch=2,
    )
    assert interval == "metric"
    scheduler.step(1.0)
    for _ in range(5):
        scheduler.step(2.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-5)


def test_warmup_cosine_supports_group_specific_floors():
    first = torch.nn.Parameter(torch.tensor(1.0))
    second = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.AdamW([
        {"params": [first], "lr": 1e-4, "group_name": "encoder"},
        {"params": [second], "lr": 1e-3, "group_name": "head"},
    ])
    scheduler, interval = build_scheduler(
        optimizer,
        {
            "scheduler": "warmup_cosine",
            "scheduler_epochs": 2,
            "warmup_steps": 1,
            "min_lrs": {"encoder": 1e-6, "head": 1e-5},
            "gradient_accumulation_steps": 1,
        },
        batches_per_epoch=1,
    )
    assert interval == "batch"
    assert scheduler.lr_lambdas[0](2) * 1e-4 == pytest.approx(1e-6)
    assert scheduler.lr_lambdas[1](2) * 1e-3 == pytest.approx(1e-5)
