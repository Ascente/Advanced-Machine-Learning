"""Batched greedy inference with a per-sequence KV cache for TransformerLM."""

import re

import torch
from torch.nn import functional as F

STOP = re.compile(r"(?P<eos></s>)|(?P<next_question>Question:)|(?P<answer>####[^\n]*\n)")


class Decoder:
    def __init__(self, model, tokenizer, batch_size, *, chat=False):
        self.chat = chat
        self.eos = tokenizer.token_to_id("</s>")
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.device = model.token_embedding.weight.device
        self.pad = tokenizer.token_to_id("<pad>")
        cfg = model.config
        shape = (batch_size, cfg.n_heads, cfg.context_length, cfg.head_dim)
        self.cache = torch.zeros((cfg.n_layers, 2, *shape), device=self.device, dtype=torch.bfloat16)
        self.positions = torch.arange(cfg.context_length, device=self.device)
        dims = torch.arange(0, cfg.head_dim, 2, device=self.device, dtype=torch.float32)
        angles = self.positions[:, None] * (cfg.rope_theta ** (-dims / cfg.head_dim))
        self.cos = angles.cos().bfloat16()
        self.sin = angles.sin().bfloat16()
        self.rows = torch.arange(batch_size, device=self.device)
        self.graph = None

    def logits(self, ids, lengths, *, prefill):
        # Right padding keeps real prompt positions identical to single-example inference.
        batch, width = ids.shape
        cfg = self.model.config
        x = self.model.token_embedding(ids)
        if not prefill:
            mask = self.positions[None, :] <= lengths[:, None]
            cos = self.cos[lengths][:, None, None, :]
            sin = self.sin[lengths][:, None, None, :]
            index = lengths[:, None, None, None].expand(-1, cfg.n_heads, 1, cfg.head_dim)

            def rotate(tensor):
                even, odd = tensor[..., 0::2], tensor[..., 1::2]
                return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

        for block, layer_cache in zip(self.model.blocks, self.cache):
            attn = block.attn
            projections = attn.qkv(block.attn_norm(x)).chunk(3, dim=-1)
            q, k, v = [p.view(batch, width, cfg.n_heads, cfg.head_dim).transpose(1, 2) for p in projections]
            keys, values = layer_cache.unbind()
            if prefill:
                q, k = attn.rope(q, k)
                keys[:, :, :width].copy_(k)
                values[:, :, :width].copy_(v)
                output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                keys.scatter_(2, index, rotate(k))
                values.scatter_(2, index, v)
                output = F.scaled_dot_product_attention(rotate(q), keys, values, attn_mask=mask[:, None, None, :])
            x = x + attn.out_proj(output.transpose(1, 2).reshape(batch, width, cfg.d_model))
            x = x + block.ffn(block.ffn_norm(x))
        last = x[self.rows, lengths - 1] if prefill else x[:, 0]
        return self.model.lm_head(self.model.final_norm(last))

    def greedy(self, logits):
        logits[:, self.pad] = -torch.inf
        return logits.argmax(-1)

    def capture(self, token, lengths):
        # Capture one fixed-shape decode step. Only token IDs and cache positions change.
        self.token = token.clone()
        self.lengths = lengths.clone()

        def step():
            scores = self.logits(self.token[:, None], self.lengths, prefill=False)
            self.token.copy_(self.greedy(scores))
            self.lengths.add_(1)

        for _ in range(3):
            self.lengths.copy_(lengths)
            step()
        self.lengths.copy_(lengths)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream(self.device)):
            step()

    def generate(self, prompts, budget):
        padded = prompts + [prompts[-1]] * (self.batch_size - len(prompts))
        lengths = torch.tensor(list(map(len, padded)), device=self.device)
        width = max(map(len, padded))
        if width + budget > self.model.config.context_length:
            raise ValueError("Context overflow")
        ids = torch.tensor([p + [self.pad] * (width - len(p)) for p in padded], device=self.device)
        first = self.greedy(self.logits(ids, lengths, prefill=True))
        if self.graph is None:
            self.capture(first, lengths)
        self.token.copy_(first)
        self.lengths.copy_(lengths)
        generated = torch.empty((self.batch_size, budget), device=self.device, dtype=torch.long)
        # Rows are independent. Trim at the first stop even if the graph ran past it.
        generated[:, 0].copy_(first)
        for i in range(1, budget):
            self.graph.replay()
            generated[:, i].copy_(self.token)
            if self.chat and (i + 1) % 32 == 0:
                if (generated[:, :i + 1] == self.eos).any(dim=1).all().item():
                    generated = generated[:, :i + 1]
                    break
        return [self.trim(row) for row in generated[:len(prompts)].tolist()]

    def trim(self, ids):
        if self.chat:
            reason = "length"
            if self.eos in ids:
                ids = ids[:ids.index(self.eos) + 1]
                reason = "eos"
            return self.tokenizer.decode(ids, skip_special_tokens=False), len(ids), reason
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        stop = STOP.search(text)
        if not stop:
            return text, len(ids), "length"
        end = stop.end() if stop.lastgroup == "answer" else stop.start()
        # Count generated tokens through the boundary, excluding EOS and the next prompt.
        low, high = 0, len(ids)
        while low < high:
            mid = (low + high) // 2
            if len(self.tokenizer.decode(ids[:mid], skip_special_tokens=False)) < end:
                low = mid + 1
            else:
                high = mid
        return text[:end], low, stop.lastgroup
