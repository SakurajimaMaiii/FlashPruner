from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FlashPrunerConfig:
    hidden_size: int
    pooling_size: int = 32
    window_size: int = 16


class FlashPruner(nn.Module):
    def __init__(self, config: FlashPrunerConfig):
        super().__init__()
        self.config = config
        d = config.hidden_size
        self.global_q = nn.Linear(d, d, bias=False)
        self.global_k = nn.Linear(d, d, bias=False)
        self.global_v = nn.Linear(d, d, bias=False)
        self.local_q = nn.Linear(d, d, bias=False)
        self.local_k = nn.Linear(d, d, bias=False)
        self.local_v = nn.Linear(d, d, bias=False)
        self.cross_q = nn.Linear(d, d, bias=False)
        self.cross_k = nn.Linear(d, d, bias=False)
        self.cross_v = nn.Linear(d, d, bias=False)
        self.score = nn.Linear(d, 1)
        self.alpha_logits = nn.Parameter(torch.zeros(3))

    def _pool(self, x):
        n = x.size(1)
        size = self.config.pooling_size
        return torch.stack(
            [x[:, start : start + size].mean(dim=1) for start in range(0, n, size)],
            dim=1,
        )

    def _broadcast(self, x, length):
        size = self.config.pooling_size
        counts = [min(size, length - start) for start in range(0, length, size)]
        return torch.repeat_interleave(x, torch.tensor(counts, device=x.device), dim=1)

    def _global_attention(self, v):
        q = self._pool(self.global_q(v))
        k = self._pool(self.global_k(v))
        values = self._pool(self.global_v(v))
        out = F.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), values.unsqueeze(1)
        ).squeeze(1)
        return self._broadcast(out, v.size(1))

    def _block_attention(self, v, project_q, project_k, project_v):
        n = v.size(1)
        width = self.config.window_size
        q = project_q(v)
        k = project_k(v)
        values = project_v(v)
        pad = (-n) % width
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            k = F.pad(k, (0, 0, 0, pad))
            values = F.pad(values, (0, 0, 0, pad))
        blocks = (n + pad) // width
        q = q.reshape(v.size(0), blocks, width, -1)
        k = k.reshape(v.size(0), blocks, width, -1)
        values = values.reshape(v.size(0), blocks, width, -1)
        valid = torch.arange(width, device=v.device)[None, None, None, :]
        last = n - (blocks - 1) * width
        lengths = torch.full((blocks,), width, device=v.device)
        lengths[-1] = last
        mask = valid < lengths[None, :, None, None]
        out = F.scaled_dot_product_attention(
            q.unsqueeze(2),
            k.unsqueeze(2),
            values.unsqueeze(2),
            attn_mask=mask,
        )
        return out.reshape(v.size(0), blocks * width, -1)[:, :n]

    def _cross_attention(self, v, text):
        q = self.cross_q(v)
        k = self.cross_k(text)
        values = self.cross_v(text)
        return F.scaled_dot_product_attention(
            q.unsqueeze(1), k.unsqueeze(1), values.unsqueeze(1)
        ).squeeze(1)

    def forward(self, vision_tokens, text_tokens):
        global_out = self._global_attention(vision_tokens)
        local_out = self._block_attention(
            vision_tokens, self.local_q, self.local_k, self.local_v
        )
        cross_out = self._cross_attention(vision_tokens, text_tokens)
        alpha = torch.sigmoid(self.alpha_logits)
        out = alpha[0] * global_out + alpha[1] * local_out + alpha[2] * cross_out
        return self.score(out).squeeze(-1)

    @staticmethod
    def select(vision_tokens, scores, k):
        n = vision_tokens.size(1)
        k = max(1, min(k, n))
        if k == n:
            indices = torch.arange(n, device=scores.device).unsqueeze(0)
        else:
            indices = torch.topk(scores, k, dim=-1, sorted=False).indices
        hard = torch.zeros_like(scores)
        hard.scatter_(1, indices, 1.0)
        mask = hard + scores - scores.detach()
        weighted = vision_tokens * mask.unsqueeze(-1)
        selected = torch.gather(
            weighted,
            1,
            indices.unsqueeze(-1).expand(-1, -1, vision_tokens.size(-1)),
        )
        return indices, selected.to(vision_tokens.dtype)
