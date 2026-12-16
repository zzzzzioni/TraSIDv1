"""Prefix-tree forward process over catalogue items (the corruption of the denoising objective).

Depth-k resampling replaces an item x by an item z of the same depth-k subtree (z shares x's first k SID digits),
drawn from a kernel distribution pi restricted to that subtree:
    R_k(x -> z) = pi(z) 1[z in G_k(x)] / pi(G_k(x)),   k = 0..4,   R_5 = identity.
At noise level t the first l digits survive with probability S_l(t) = (1 - t)^{b_l}, b = (1, 1.5, 2, 3, 4)
(non-decreasing, so fine digits are corrupted before coarse ones), and
    q_t(x_t | x_0) = sum_k P(D = k) R_k(x_0 -> x_t),   P(D = k) = S_k(t) - S_{k+1}(t),  S_0 = 1, S_6 = 0.
t = 0 keeps the item, t = 1 draws it from pi.
"""
import numpy as np
import torch


class TreeNoise:
    def __init__(self, table, b=(1, 1.5, 2, 3, 4), device="cuda"):
        assert len(b) == 5 and all(b[i] <= b[i + 1] for i in range(4)), "b must be non-decreasing"
        self.b = torch.tensor(b, dtype=torch.float32, device=device)
        t = torch.as_tensor(table).long().cpu()
        # subtree id of every item at depth 1..4 (shared prefix of length k), and at depth 5 (the item itself)
        self.gids = [torch.tensor(np.unique(t[:, :k].numpy(), axis=0, return_inverse=True)[1].ravel()).long().to(device)
                     for k in range(1, 5)] + [torch.arange(t.shape[0], device=device)]

    def tails(self, t):
        """t [...] -> S [..., 5]: probability that the first l digits are untouched, l = 1..5."""
        return (1 - t.unsqueeze(-1)).clamp_min(0) ** self.b

    @staticmethod
    def depth_probs(S):
        """tails [..., 5] -> P(surviving depth = k), k = 0..5 [..., 6]."""
        one = torch.ones_like(S[..., :1])
        zero = torch.zeros_like(S[..., :1])
        hi = torch.cat([one, S], -1)
        lo = torch.cat([S, zero], -1)
        return (hi - lo).clamp_min(0)

    def digit_levels(self, t):
        """t [...] -> per-digit corruption probability 1 - S_l(t) [..., 5] (the input of the level embedding)."""
        return 1 - self.tails(t)

    def sample_forward(self, x0, t, pi):
        """x0 [M] items, t [M] levels, pi [M, N] kernel -> x_t [M] items, an exact draw from q_t(. | x0)."""
        dp = self.depth_probs(self.tails(t))                                   # [M, 6]
        depth = torch.multinomial(dp, 1).squeeze(1)                             # 0..5
        out = x0.clone()
        for k in range(5):
            sel = depth == k
            if not sel.any():
                continue
            w = pi[sel]
            if k > 0:
                w = w * (self.gids[k - 1][None, :] == self.gids[k - 1][x0[sel]][:, None])
            out[sel] = torch.multinomial(w, 1).squeeze(1)
        return out
