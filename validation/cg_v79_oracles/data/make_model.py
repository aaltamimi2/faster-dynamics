"""make_model.py OUT.ptc                       writes model.ptc, a small network like those of trained collective variables: 6 numbers in, scaled, two hidden layers, 2 numbers out
make_model.py OUT.ptc FROM.ptc EPS TURN    the network of FROM.ptc, but each output is off by EPS, up or down as if by chance. Two CPUs with other vector instructions add up a network in
                                           another order and differ like that: Expanse's Xeon (AVX-512) and a Core i7 (AVX2) by 1.7e-8 rms and at most 6.4e-8, both as far from FP64
model_rounded.ptc: EPS 2**-23, one unit in the last place of 1, the size of the largest numbers in the network; the judge allows that much (plumed.Plumed)
model_other_cpu.ptc: EPS 2**-24; model_wrong.ptc: EPS 1e-6; both for the self-test
Needs torch; the suite only needs the files."""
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


class Off(torch.nn.Module):
    def __init__(self, net, eps, turn):
        super().__init__()
        self.net, self.eps, self.turn = net, eps, turn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(x)
        return y + self.eps * torch.sign(torch.sin(1.0e6 * y + self.turn))


torch.set_num_threads(1)
out, *more = sys.argv[1:]
net = Off(torch.jit.load(more[0], map_location="cpu"), float(more[1]), float(more[2])) if more else Net()
torch.jit.trace(net, torch.zeros(1, 6)).save(out)
