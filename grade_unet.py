"""
Small U-Net for grade segmentation on the patch grid (1 pixel = one 224 px /
0.25 MPP patch = 56 um).

Input: (B, C_in, H, W) feature maps, H and W multiples of 8 (pad with zeros:
an all-zero pixel is exactly a background pixel). Two heads:

    tissue  (B, 3, H, W) logits over (Other, Normal mucosa, Tumour)
    grade   cumulative link, conditional on Tumour:
            P(grade <= k | T) = sigmoid(theta_k - f(x)), k = 1, 2,
            theta_1 < theta_2 learned (shared by all pixels), f one channel.

Receptive field: 3 poolings, two 3x3 convs per level -> 108 x 108 patches
(~6 mm) theoretical (`receptive_field`); the effective field of a trained
net is a fraction of that (~1-2 mm, the scale at which gland formation is
judged), while a slide (~300-400 patches across) stays much larger than it.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

TISSUE_CLASSES = ("other", "normal", "tumour")
GRADES = ("T-G1", "T-G2", "T-G3")


def _block(c_in, c_out, dropout=0.0):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
              nn.ReLU(inplace=True),
              nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
              nn.ReLU(inplace=True)]
    if dropout:
        layers.append(nn.Dropout2d(dropout))
    return nn.Sequential(*layers)


class GradeUNet(nn.Module):
    def __init__(self, in_channels, widths=(32, 64, 96, 128), dropout=0.1):
        super().__init__()
        self.depth = len(widths) - 1
        self.enc = nn.ModuleList()
        c = in_channels
        for i, w in enumerate(widths):
            self.enc.append(_block(c, w, dropout if i == self.depth else 0.0))
            c = w
        self.dec = nn.ModuleList(
            _block(widths[i + 1] + widths[i], widths[i]) for i in reversed(range(self.depth)))
        self.tissue_head = nn.Conv2d(widths[0], len(TISSUE_CLASSES), 1)
        self.grade_head = nn.Conv2d(widths[0], 1, 1)
        self.theta1 = nn.Parameter(torch.tensor(-1.0))
        self.theta_gap = nn.Parameter(torch.tensor(0.5413))   # softplus -> 1.0

    def thresholds(self):
        return torch.stack([self.theta1, self.theta1 + F.softplus(self.theta_gap)])

    def forward(self, x):
        f = 2 ** self.depth
        if x.shape[-2] % f or x.shape[-1] % f:
            raise ValueError(f"H and W must be multiples of {f}, got {tuple(x.shape[-2:])}")
        skips = []
        for i, block in enumerate(self.enc):
            if i:
                x = F.max_pool2d(x, 2)
            x = block(x)
            skips.append(x)
        x = skips.pop()
        for block in self.dec:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skips.pop()], 1))
        tissue = self.tissue_head(x)
        cum_logits = self.thresholds().view(1, 2, 1, 1) - self.grade_head(x)   # (B, 2, H, W)
        return tissue, cum_logits


def grade_probs(cum_logits):
    """(B, 2, H, W) cumulative logits -> (B, 3, H, W) P(G1), P(G2), P(G3) given tumour."""
    c = torch.sigmoid(cum_logits)
    return torch.cat([c[:, :1], c[:, 1:] - c[:, :1], 1 - c[:, 1:]], 1)


def receptive_field(model, in_channels, size=256):
    """Theoretical receptive field (pixels) of the centre output, measured by
    back-propagation with max-pooling swapped for average pooling (so that every
    input pixel of a window gets a gradient) and positive weights (no dead ReLU)."""
    import copy
    m = copy.deepcopy(model).eval().double()
    for p in m.parameters():
        p.data.abs_()
    orig = F.max_pool2d
    F.max_pool2d = lambda t, k: F.avg_pool2d(t, k)
    try:
        x = torch.rand(1, in_channels, size, size, dtype=torch.double, requires_grad=True)
        tissue, _ = m(x)
        tissue[0, 0, size // 2, size // 2].backward()
    finally:
        F.max_pool2d = orig
    g = x.grad[0].abs().sum(0) > 0
    rows, cols = g.any(1).nonzero(), g.any(0).nonzero()
    return int(rows.max() - rows.min() + 1), int(cols.max() - cols.min() + 1)
