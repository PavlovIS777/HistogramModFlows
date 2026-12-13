import unittest
import torch
from bench import Flows, pick, transport


class Tests(unittest.TestCase):
    def test_independent_updates(self):
        torch.manual_seed(1)
        net = Flows(3, 12, 'cpu').double()
        opt = torch.optim.Adam(net.parameters(), lr=5e-4)
        refs = []
        for i in range(3):
            layers = torch.nn.Sequential(torch.nn.Linear(4, 12), torch.nn.Tanh(),
                                         torch.nn.Linear(12, 3)).double()
            with torch.no_grad():
                for dst, src in zip(layers.parameters(), net.parameters()):
                    dst.copy_(src[i].T.reshape_as(dst))
            refs.append((layers, torch.optim.Adam(layers.parameters(), lr=5e-4)))
        for _ in range(4):
            q = torch.rand(3, 32, 4, dtype=torch.double)
            y = torch.rand(3, 32, 3, dtype=torch.double)
            opt.zero_grad()
            out = net(q[..., :3], q[..., 3:])
            (out-y).square().mean((1,2)).sum().backward()
            opt.step()
            for i, (layers, adam) in enumerate(refs):
                adam.zero_grad()
                pred = layers(q[i])
                torch.testing.assert_close(pred, out[i])
                (pred-y[i]).square().mean().backward()
                adam.step()
                for dst, src in zip(layers.parameters(), net.parameters()):
                    torch.testing.assert_close(dst, src[i].T.reshape_as(dst))

    def test_pairs_and_chunks(self):
        x = torch.rand(2, 13, 3)
        idx = torch.tensor([[2,1],[0,9]])
        torch.testing.assert_close(pick(x,idx), torch.stack([x[0,[2,1]], x[1,[0,9]]]))
        model = Flows(2, 8, 'cpu')
        torch.testing.assert_close(transport(model,x,4), transport(model,x,4,chunk=3))


if __name__ == '__main__':
    unittest.main()
