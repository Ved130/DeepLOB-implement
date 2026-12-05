"""DeepLOB, exactly as described in the paper (Section IV, Fig. 3 and Fig. 4), in PyTorch.

Paper config: conv blocks with 16 filters, Inception@32, LSTM(64), Leaky-ReLU(0.01),
zero padding along time, no batch-norm, no dropout. ~60k parameters (Table III).
Weight initialisation mirrors the Keras defaults the authors used (Glorot-uniform kernels,
zero biases, orthogonal LSTM recurrent weights, forget-gate bias = 1).
"""
import torch
from torch import nn

LEAKY = 0.01


class ConvAct(nn.Module):
    def __init__(self, cin, cout, kernel, stride=(1, 1), padding="same"):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, kernel, stride=stride, padding=padding)
        self.act = nn.LeakyReLU(LEAKY)

    def forward(self, x):
        return self.act(self.conv(x))


class DeepLOB(nn.Module):
    def __init__(self, conv_filters=16, inception_filters=32, lstm_units=64, n_classes=3):
        super().__init__()
        c, f = conv_filters, inception_filters
        # layout: (B, 1, T=100, 40); "1x2" in the paper = (time 1, level-axis 2)
        self.block1 = nn.Sequential(          # combine (price, volume) per level -> 20 cols
            ConvAct(1, c, (1, 2), stride=(1, 2), padding=0),
            ConvAct(c, c, (4, 1)), ConvAct(c, c, (4, 1)))
        self.block2 = nn.Sequential(          # combine ask & bid per level (micro-price) -> 10 cols
            ConvAct(c, c, (1, 2), stride=(1, 2), padding=0),
            ConvAct(c, c, (4, 1)), ConvAct(c, c, (4, 1)))
        self.block3 = nn.Sequential(          # integrate all 10 levels -> 1 col
            ConvAct(c, c, (1, 10), padding=0),
            ConvAct(c, c, (4, 1)), ConvAct(c, c, (4, 1)))
        # Inception@32 (Fig. 4)
        self.inc1 = nn.Sequential(ConvAct(c, f, (1, 1)), ConvAct(f, f, (3, 1)))
        self.inc2 = nn.Sequential(ConvAct(c, f, (1, 1)), ConvAct(f, f, (5, 1)))
        self.inc3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
                                  ConvAct(c, f, (1, 1)))
        self.lstm = nn.LSTM(3 * f, lstm_units, batch_first=True)
        self.fc = nn.Linear(lstm_units, n_classes)
        self._keras_init()

    def _keras_init(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        h = self.lstm.hidden_size
        for name, p in self.lstm.named_parameters():
            if "weight_ih" in name:
                for g in range(4):
                    nn.init.xavier_uniform_(p.data[g * h:(g + 1) * h])
            elif "weight_hh" in name:
                for g in range(4):
                    nn.init.orthogonal_(p.data[g * h:(g + 1) * h])
            elif "bias_ih" in name:
                p.data.zero_()
                p.data[h:2 * h] = 1.0       # unit_forget_bias (PyTorch gate order i, f, g, o)
            elif "bias_hh" in name:
                p.data.zero_()

    def forward(self, x):
        """x: (B, 100, 40) -> logits (B, 3). Softmax is applied in the loss / at inference."""
        x = x.unsqueeze(1)
        x = self.block3(self.block2(self.block1(x)))            # (B, 16, 100, 1)
        x = torch.cat([self.inc1(x), self.inc2(x), self.inc3(x)], dim=1)  # (B, 96, 100, 1)
        x = x.squeeze(-1).permute(0, 2, 1)                       # (B, 100, 96)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


class KerasAdam(torch.optim.Optimizer):
    """Adam exactly as implemented in Keras/TF (the paper's framework).

    Keras puts epsilon on the *bias-uncorrected* denominator:
        lr_t = lr * sqrt(1-b2^t) / (1-b1^t);  w -= lr_t * m / (sqrt(v) + eps)
    With the paper's eps = 1 this differs noticeably from torch.optim.Adam.
    """

    def __init__(self, params, lr=0.01, betas=(0.9, 0.999), eps=1.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            ps = [p for p in g["params"] if p.grad is not None]
            if not ps:
                continue
            for p in ps:
                if not self.state[p]:
                    self.state[p]["m"] = torch.zeros_like(p)
                    self.state[p]["v"] = torch.zeros_like(p)
            g["t"] = g.get("t", 0) + 1
            t = g["t"]
            grads = [p.grad for p in ps]
            ms = [self.state[p]["m"] for p in ps]
            vs = [self.state[p]["v"] for p in ps]
            torch._foreach_mul_(ms, b1)
            torch._foreach_add_(ms, grads, alpha=1 - b1)
            torch._foreach_mul_(vs, b2)
            torch._foreach_addcmul_(vs, grads, grads, value=1 - b2)
            lr_t = g["lr"] * (1 - b2 ** t) ** 0.5 / (1 - b1 ** t)
            denom = torch._foreach_sqrt(vs)
            torch._foreach_add_(denom, g["eps"])
            torch._foreach_addcdiv_(ps, ms, denom, value=-lr_t)


if __name__ == "__main__":
    m = DeepLOB()
    print(m)
    print("params:", sum(p.numel() for p in m.parameters()))
    print(m(torch.randn(2, 100, 40)).shape)
