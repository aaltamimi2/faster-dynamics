"""Writes model.ptc, a small network like those of trained collective variables: 6 numbers in, scaled, two hidden layers, 2 numbers out. Needs torch; the suite only needs the file."""
import sys

import torch


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(5)
        self.mean = torch.nn.Parameter(torch.tensor([1.5, 1.0, 0.5, 2.0, 2.0, 2.0]), requires_grad=False)
        self.range = torch.nn.Parameter(torch.tensor([0.5, 0.8, 0.6, 1.5, 1.5, 1.5]), requires_grad=False)
        self.nn = torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.Tanh(), torch.nn.Linear(12, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.nn((x - self.mean) / self.range)


torch.set_num_threads(1)
torch.jit.trace(Net(), torch.zeros(1, 6)).save(sys.argv[1])
