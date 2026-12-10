"""
network.py
==========
Image -> report model.

  frontal  ─┐                          ┌─> word 1, word 2, ... <eos>
            ├─ DenseNet-121 (shared) ──┤
  lateral  ─┘   7x7 grid per view      └─ Transformer decoder (attends to
                = 98 image regions        all 98 regions at every word)

The encoder is ImageNet-pretrained DenseNet-121, the CheXNet backbone. The
decoder is a small Transformer (3 layers): it attends to every image region
while writing each word, which an LSTM baseline does less well on long
reports. The same model trains on English or Bengali; only the vocabulary
changes.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

GRID = 7          # 7x7 regions per view
VIEWS = 2


class Encoder(nn.Module):
    def __init__(self, d_model, backbone="densenet121", pretrained=True, dropout=0.1):
        super().__init__()
        if backbone == "densenet121":
            weights = torchvision.models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            self.cnn = torchvision.models.densenet121(weights=weights).features
            ch = 1024
        elif backbone == "tiny":                       # for offline tests only
            self.cnn = nn.Sequential(nn.Conv2d(3, 16, 7, 4, 3), nn.ReLU(),
                                     nn.Conv2d(16, 32, 3, 2, 1))
            ch = 32
        else:
            raise ValueError(backbone)
        self.proj = nn.Linear(ch, d_model)
        self.pos = nn.Parameter(torch.zeros(1, GRID * GRID, d_model))
        self.view = nn.Parameter(torch.zeros(1, VIEWS, 1, d_model))
        nn.init.normal_(self.pos, std=0.02)
        nn.init.normal_(self.view, std=0.02)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, images):                         # (B, V, 3, H, W)
        b, v = images.shape[:2]
        f = F.relu(self.cnn(images.flatten(0, 1)))
        f = F.adaptive_avg_pool2d(f, GRID).flatten(2).transpose(1, 2)   # (B*V, 49, ch)
        f = self.proj(f) + self.pos
        f = f.view(b, v, GRID * GRID, -1) + self.view[:, :v]
        return self.drop(self.norm(f.flatten(1, 2)))                    # (B, V*49, d)


class ReportGenerator(nn.Module):
    def __init__(self, vocab_size, pad_id, d_model=512, layers=3, heads=8, ff=2048,
                 dropout=0.1, max_len=100, backbone="densenet121", pretrained=True, n_findings=0):
        super().__init__()
        self.n_findings = n_findings
        if n_findings:
            # finding classifier on the pooled image regions; its probabilities become
            # n_findings extra "finding tokens" the decoder attends to while writing
            self.cls = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_findings))
            self.find_pos = nn.Parameter(torch.randn(n_findings, d_model) * 0.02)
            self.find_neg = nn.Parameter(torch.randn(n_findings, d_model) * 0.02)
        self.pad_id, self.d_model = pad_id, d_model
        self.encoder = Encoder(d_model, backbone, pretrained, dropout)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len + 2, d_model)
        layer = nn.TransformerDecoderLayer(d_model, heads, ff, dropout, batch_first=True,
                                           norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.embed.weight            # tied input/output embeddings
        # PyTorch's default N(0, 1) embeddings make tied output logits huge
        # (initial loss ~10x log(vocab)); scale so embed * sqrt(d) is unit size
        nn.init.normal_(self.embed.weight, std=d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[pad_id].zero_()

    def decode(self, tokens, memory):
        n = tokens.size(1)
        x = self.embed(tokens) * math.sqrt(self.d_model) + self.pos(
            torch.arange(n, device=tokens.device))
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tokens.device), 1)
        h = self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens == self.pad_id,
                         tgt_is_causal=True)
        return self.out(self.norm(h))

    def encode(self, images):
        """Image regions (+ finding tokens). Returns (memory, finding logits or None)."""
        memory = self.encoder(images)
        if not self.n_findings:
            return memory, None
        logits = self.cls(memory.mean(1))                                   # (B, F)
        p = torch.sigmoid(logits).unsqueeze(-1)                             # (B, F, 1)
        tokens = p * self.find_pos + (1 - p) * self.find_neg                # (B, F, d)
        return torch.cat([memory, tokens], 1), logits

    def forward(self, images, tokens):
        """Teacher forcing: logits for tokens[:, 1:] given tokens[:, :-1], and the
        finding logits (None without a finding head)."""
        memory, find_logits = self.encode(images)
        return self.decode(tokens[:, :-1], memory), find_logits

    @torch.no_grad()
    def generate(self, images, bos, eos, max_len=60, beam=3, no_repeat_ngram=3, length_alpha=1.0):
        """Beam search. Returns a list of token-id lists (without <bos>/<eos>)."""
        memory, _ = self.encode(images)
        b, dev = memory.size(0), memory.device
        k = max(1, beam)
        memory = memory.repeat_interleave(k, 0)
        seqs = torch.full((b * k, 1), bos, dtype=torch.long, device=dev)
        scores = torch.zeros(b, k, device=dev)
        scores[:, 1:] = float("-inf")                 # start from one beam per study
        done = torch.zeros(b * k, dtype=torch.bool, device=dev)
        lengths = torch.zeros(b * k, device=dev)

        for _ in range(max_len + 1):
            logp = F.log_softmax(self.decode(seqs, memory)[:, -1].float(), -1)
            logp[:, [bos, self.pad_id]] = float("-inf")   # never generated mid-report
            if no_repeat_ngram:
                self._block_repeats(seqs, logp, no_repeat_ngram)
            logp[done] = float("-inf")
            logp[done, eos] = 0.0                     # finished beams only extend with <eos>
            v = logp.size(1)
            cand = (scores.view(-1, 1) + logp).view(b, k * v)
            top, idx = cand.topk(k, dim=1)
            beam_idx = (idx // v) + torch.arange(b, device=dev).unsqueeze(1) * k
            tok = (idx % v).view(-1)
            beam_idx = beam_idx.view(-1)
            seqs = torch.cat([seqs[beam_idx], tok.unsqueeze(1)], 1)
            lengths = torch.where(done[beam_idx], lengths[beam_idx], lengths[beam_idx] + 1)
            done = done[beam_idx] | (tok == eos)
            scores = top
            if done.all():
                break

        norm = scores.view(-1) / lengths.clamp(min=1).pow(length_alpha)
        best = norm.view(b, k).argmax(1) + torch.arange(b, device=dev) * k
        out = []
        for row in seqs[best].tolist():
            row = row[1:]
            out.append(row[:row.index(eos)] if eos in row else row)
        return out

    @staticmethod
    def _block_repeats(seqs, logp, n):
        """Forbid any word that would repeat an n-gram already in the beam."""
        if seqs.size(1) < n:
            return
        for i, row in enumerate(seqs.tolist()):
            prefix = tuple(row[-(n - 1):])
            banned = [row[j + n - 1] for j in range(len(row) - n + 1)
                      if tuple(row[j:j + n - 1]) == prefix]
            if banned:
                logp[i, banned] = float("-inf")
