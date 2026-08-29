import math
from dataclasses import fields
from types import SimpleNamespace

import pytest

from open_r1.trl.grpo_config import GRPOConfig
from open_r1.trl.grpo_trainer import GRPOTrainer


def make_trainer(schedule: str, step: int = 0, max_steps: int = 100) -> GRPOTrainer:
    trainer = object.__new__(GRPOTrainer)
    trainer.reward_scale_alpha = 0.25
    trainer.reward_scale_alpha_start = 0.0
    trainer.reward_scale_alpha_end = 1.0
    trainer.reward_scale_alpha_schedule = schedule
    trainer.state = SimpleNamespace(global_step=step, max_steps=max_steps)
    return trainer


def test_custom_config_exposes_alpha_grpo_fields():
    field_names = {item.name for item in fields(GRPOConfig)}
    assert {
        "num_generations_eval",
        "reward_scale_alpha",
        "reward_scale_alpha_start",
        "reward_scale_alpha_end",
        "reward_scale_alpha_schedule",
    } <= field_names


@pytest.mark.parametrize(
    ("step", "expected"),
    [(0, 0.0), (25, 0.25), (50, 0.5), (100, 1.0), (150, 1.0)],
)
def test_linear_alpha_schedule(step: int, expected: float):
    trainer = make_trainer("linear", step=step)
    assert trainer._get_reward_scale_alpha("train") == pytest.approx(expected)


@pytest.mark.parametrize(
    ("step", "expected"),
    [(0, 0.0), (50, 0.5), (100, 1.0)],
)
def test_cosine_alpha_schedule(step: int, expected: float):
    trainer = make_trainer("cosine", step=step)
    assert trainer._get_reward_scale_alpha("train") == pytest.approx(expected)


def test_evaluation_uses_schedule_endpoint():
    trainer = make_trainer("linear", step=20)
    assert trainer._get_reward_scale_alpha("eval") == 1.0


def test_constant_alpha_ignores_schedule_state():
    trainer = make_trainer("linear", step=50)
    trainer.reward_scale_alpha_start = None
    assert trainer._get_reward_scale_alpha("train") == 0.25


def test_cosine_schedule_midpoint_is_finite():
    trainer = make_trainer("cosine", step=50)
    assert math.isfinite(trainer._get_reward_scale_alpha("train"))
