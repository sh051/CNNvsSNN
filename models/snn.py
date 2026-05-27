import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class SimpleSNN(nn.Module):
    def __init__(self, num_steps=25):
        super().__init__()

        self.num_steps = num_steps

        spike_grad = surrogate.fast_sigmoid()

        self.fc1 = nn.Linear(28 * 28, 1000)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

        self.fc2 = nn.Linear(1000, 10)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=spike_grad)

    def forward(self, x):
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        x = x.view(x.size(0), -1)

        spk2_rec = []

        for step in range(self.num_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)

            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            spk2_rec.append(spk2)

        return torch.stack(spk2_rec)