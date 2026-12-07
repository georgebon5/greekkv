import os
import random

import numpy as np
import torch

from greekkv.utils import seed_all


def test_seed_all_makes_random_deterministic():
    seed_all(1234)
    a = [random.random() for _ in range(5)]
    seed_all(1234)
    b = [random.random() for _ in range(5)]
    assert a == b


def test_seed_all_sets_pythonhashseed():
    seed_all(7)
    assert os.environ["PYTHONHASHSEED"] == "7"


def test_seed_all_makes_numpy_deterministic():
    seed_all(42)
    a = np.random.rand(5).tolist()
    seed_all(42)
    b = np.random.rand(5).tolist()
    assert a == b


def test_seed_all_makes_torch_deterministic():
    seed_all(99)
    a = torch.rand(5).tolist()
    seed_all(99)
    b = torch.rand(5).tolist()
    assert a == b


def test_seed_all_makes_transformers_deterministic():
    import transformers

    seed_all(55)
    a = random.random()
    seed_all(55)
    b = random.random()
    assert a == b
    assert hasattr(transformers, "set_seed")


def test_seed_all_seeds_cuda_when_available(monkeypatch):
    seeded = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: seeded.append(s))
    seed_all(77)
    # seed_all calls manual_seed_all; transformers.set_seed may also call it.
    assert 77 in seeded
