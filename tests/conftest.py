import torch


def pytest_sessionstart(session):
    # Tiny CPU attention batches are dominated by thread-pool overhead.
    torch.set_num_threads(1)
