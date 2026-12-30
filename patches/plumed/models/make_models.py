# Models for test_plain: the kinds that learned variables use (mlcolvar: normalization, layers, activations, a linear part at the end), odd ones, and ones that must be refused (no_...)
import torch, sys
import torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); torch.manual_seed(11); out = sys.argv[1]
def save(name, k, m, how="script", train=False):
    m = m.train() if train else m.eval()
    t = torch.jit.script(m) if how == "script" else torch.jit.trace(m, torch.randn(1, k), check_trace=False)
    if how == "frozen": t = torch.jit.freeze(torch.jit.script(m))
    t.save(f"{out}/{name}_in{k}.ptc")
class Norm(nn.Module):
    def __init__(s, k): super().__init__(); s.register_buffer("mean", torch.randn(k)); s.register_buffer("range", torch.rand(k) + 0.5)
    def forward(s, x): return (x - s.mean) / s.range
class Shifted(nn.Module):
    def forward(s, x): return F.softplus(x) - torch.log(torch.tensor(2.0))
class Tica(nn.Module):
    def __init__(s, k, o): super().__init__(); s.register_buffer("mean", torch.randn(k)); s.register_buffer("evecs", torch.randn(k, o))
    def forward(s, x): return torch.matmul(x - s.mean, s.evecs)
def net(act, sizes, last=None):
    l = [Norm(sizes[0])]
    for a, b in zip(sizes[:-1], sizes[1:]): l += [nn.Linear(a, b), act()]
    return nn.Sequential(*l[:-1], *(last or []))
save("relu_inplace", 7, net(lambda: nn.ReLU(True), (7, 16, 8, 1)))
save("relu_tica", 9, net(lambda: nn.ReLU(True), (9, 20, 12, 4), [Tica(4, 2), Norm(2)]), "trace")
save("elu", 6, net(lambda: nn.ELU(0.7, False), (6, 12, 2)))
save("leaky", 6, net(lambda: nn.LeakyReLU(0.02), (6, 12, 2)))
save("tanh_frozen", 20, net(nn.Tanh, (20, 64, 64, 1)), "frozen")
save("sigmoid", 5, net(nn.Sigmoid, (5, 10, 3)))
save("shifted_softplus", 8, net(Shifted, (8, 16, 16, 1)), "trace")
save("softplus_beta", 4, net(lambda: nn.Softplus(3.0, 12.0), (4, 9, 1)))
save("dropout_eval", 7, nn.Sequential(nn.Linear(7, 9), nn.Dropout(0.3), nn.Tanh(), nn.Linear(9, 1)))
class Odd(nn.Module): # shapes, lists, branches on shapes and flags, sums
    def __init__(s): super().__init__(); s.w = nn.Parameter(torch.randn(3, 6)); s.flag = True
    def forward(s, x):
        a, b = x.view(x.size(0), 2, 3).unbind(1)
        c = torch.cat([a * b, a.pow(2) - 1.5 * b.abs()], dim=-1)
        if s.flag and x.size(1) == 6: c = c + F.linear(torch.minimum(a, b), s.w.t())
        d = torch.stack([c.sum(-1), c.mean(1), torch.maximum(c[:, 0], c[:, 5])], dim=1)
        return torch.exp(-d.clamp(min=-3.0)) + 1.0 / (1.0 + d.square()) - (d.clamp(max=2.0)).neg().sigmoid()
save("odd", 6, Odd()); save("odd_traced", 6, Odd(), "trace")
class Kinks(nn.Module):
    def forward(s, x):
        a = torch.clamp(x, 0.0, 1.0); b = torch.relu(x - 1.0); c = torch.minimum(x[:, :2], x[:, 2:]); e = (x * x + 1e-3).sqrt()
        return torch.cat([(a * b).sum(1, keepdim=True), c - torch.abs(x[:, 1:3]), (e + 1).log().mean(-1, keepdim=True), (1.0 - a).pow(3).sum(1, keepdim=True)], 1)
save("kinks", 4, Kinks())
class P2r1(nn.Module): # five inputs, one output, about 40 operations: clamp, softplus, products
    def __init__(s):
        super().__init__()
        for i, v in enumerate((9.0, 0.7, 0.35, 0.08, 4.2, 0.9, 3.0, 1.1, 0.25, 6.0)): s.register_buffer(f"c{i}", torch.tensor(v))
    def forward(s, x):
        z, n, lo, hi, r = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4]
        far = F.softplus((torch.abs(z) - s.c0) / s.c1) * s.c1; near = torch.clamp(n / 3000.0, 0.0, 1.2); soft = F.softplus((near - s.c2) / s.c3) * s.c3
        size = torch.clamp((r - s.c4) / s.c5, -3.0, 3.0); low = F.softplus(torch.minimum(torch.abs(lo), torch.abs(hi)) - s.c7)
        a = s.c9 * soft * (1.0 - s.c8 * size); b = far * torch.sigmoid(low - s.c7) + s.c8 * size * size
        return (a - b * (1.0 + soft) + torch.tanh(low * s.c8) * near).unsqueeze(1)
save("formula", 5, P2r1(), "trace"); save("formula_script", 5, P2r1())
class Mixed(nn.Module): # 32 and 64 bits next to each other
    def __init__(s):
        super().__init__(); s.net = net(nn.Tanh, (5, 12, 7, 3)).double(); s.a = nn.Linear(5, 4)
        s.register_buffer("w", torch.randn(1, 3, dtype=torch.float64)); s.register_buffer("k", torch.tensor(0.3, dtype=torch.float64)); s.register_buffer("f", torch.randn(1, 3))
    def forward(s, x):
        d = s.net(x.to(torch.float64)); e = s.a(x)[:, 1:] * s.k              # e stays in 32 bits: k has no dimensions
        g = d * s.f + e * s.w - torch.minimum(d, e.double()) / (1 + d.pow(2)) # 64 bits
        return torch.cat([g.float(), e, F.softplus(g).sum(1, keepdim=True).float()], 1)
save("mixed", 5, Mixed()); save("mixed_traced", 5, Mixed(), "trace"); save("mixed_frozen", 5, Mixed(), "frozen")
# to be refused
class Out64(nn.Module):
    def forward(s, x): return x[:, :1].double() * 2
class Half(nn.Module):
    def forward(s, x): return (x[:, :1].half() * 2).float()
class Lists(nn.Module): # LibTorch would turn the whole into 64 bits
    def forward(s, x): return torch.cat([x[:, :1], x[:, 1:2].double()], 1).float()
class Shape(nn.Module): # numbers of 64 bits that aren't places
    def __init__(s): super().__init__(); s.register_buffer("k", torch.tensor([[1]]))
    def forward(s, x): return x[:, :1] * s.k.expand_as(x)[:, 1:2]
save("no_shape", 4, Shape()); save("no_out64", 4, Out64()); save("no_half", 4, Half()); save("no_lists", 4, Lists())
class Branch(nn.Module):
    def forward(s, x): return x[:, :1] * 2 if float(x[0, 0]) > 0 else x[:, :1] * 3
class Loop(nn.Module):
    def forward(s, x):
        y = x[:, :1]
        while float(y[0, 0]) < 3: y = y * 2 + 1
        return y
class Double(nn.Module):
    def __init__(s): super().__init__(); s.register_buffer("w", torch.randn(4, dtype=torch.float64))
    def forward(s, x): return (x * s.w).sum(1, keepdim=True).float()
class View(nn.Module): # an operation in place that somebody else sees
    def forward(s, x): y = x * 2; z = y[:, :1]; z.relu_(); return y.sum(1, keepdim=True)
class Seen(nn.Module):
    def forward(s, x): y = x * 2; z = y + 1; y.relu_(); return (y * z).sum(1, keepdim=True)
class Cut(nn.Module):
    def forward(s, x): return x[:, :1] * x[:, 1:2].detach()
class Where(nn.Module):
    def forward(s, x): return torch.where(x[:, :1] > 0, x[:, 1:2], x[:, 2:3])
class Own(nn.Module):
    def __init__(s): super().__init__(); s.register_buffer("count", torch.zeros(1))
    def forward(s, x): s.count.add_(1); return x[:, :1] * s.count
save("no_branch", 4, Branch()); save("no_branch", 5, Branch()); save("no_loop", 4, Loop()); save("double", 4, Double()); save("no_view", 4, View()); save("no_seen", 4, Seen()); save("no_cut", 4, Cut()); save("no_where", 4, Where()); save("no_own", 4, Own())
save("no_dropout", 4, nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.3), nn.Linear(4, 1)), train=True); save("no_batchnorm", 4, nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.Linear(4, 1)))
print("models written")
