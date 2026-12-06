"""Smoke tests: the environment is set up and the package imports."""


def test_package_imports():
    import jabarti_llm  # noqa: F401


def test_torch_works():
    import torch

    x = torch.ones(2, 3)
    assert (x @ x.T).sum().item() == 12.0
