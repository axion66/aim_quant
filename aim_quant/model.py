"""Chronos tokens and gated, trading-session-aligned FinBERT embeddings."""
import torch
from torch import nn
from transformers import T5Config, T5EncoderModel

from .settings import HORIZONS, WIDTH, model_source


class Forecaster(nn.Module):
    def __init__(self, encoder, price_only=False):
        super().__init__()
        self.encoder = encoder
        self.price_only = price_only
        c = encoder.config.chronos_config
        if c["tokenizer_class"] != "MeanScaleUniformBins" or not c["use_eos_token"]:
            raise ValueError("Expected the pinned Chronos-T5 mean-scale tokenizer with EOS")
        self.special, self.eos, self.vocab = c["n_special_tokens"], c["eos_token_id"], c["n_tokens"]
        bounds = c["tokenizer_kwargs"]
        centers = torch.linspace(bounds["low_limit"], bounds["high_limit"], self.vocab - self.special - 1)
        edges = torch.cat((torch.tensor([-1e20]), (centers[1:] + centers[:-1]) / 2, torch.tensor([1e20])))
        self.register_buffer("boundaries", edges, persistent=False)
        self.encoder.requires_grad_(False)
        self.encoder.encoder.block[-1].requires_grad_(True)
        self.encoder.encoder.final_layer_norm.requires_grad_(True)
        hidden = 64
        self.price = nn.Linear(encoder.config.d_model + 4, hidden)
        if not price_only:
            self.news = nn.Linear(WIDTH + 2, hidden)
            self.gate = nn.Linear(hidden * 2, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.pool = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(hidden, len(HORIZONS)))

    @classmethod
    def pretrained(cls, price_only=False):
        name, opts = model_source("chronos")
        encoder = T5EncoderModel.from_pretrained(name, use_safetensors=True, **opts)
        return cls(encoder, price_only)

    @classmethod
    def from_config(cls, config, price_only=False):
        return cls(T5EncoderModel(T5Config.from_dict(config)), price_only)

    def tokens(self, returns):
        # Chronos MeanScaleUniformBins on a finite, complete context. The first
        # in-window return is zero so only 100 bars are needed at inference.
        scale = returns.float().abs().mean(-1, keepdim=True)
        values = returns.float() / torch.where(scale > 0, scale, 1.0)
        ids = (torch.bucketize(values.contiguous(), self.boundaries, right=True) + self.special).clamp_(0, self.vocab - 1)
        return torch.cat((ids, torch.full_like(ids[:, :1], self.eos)), dim=1)

    def forward(self, returns, price_features, text, timing):
        states = self.encoder(input_ids=self.tokens(returns)).last_hidden_state[:, :-1]
        days = self.price(torch.cat((states, price_features), dim=-1))
        if not self.price_only:
            content = self.news(torch.cat((text, timing), dim=-1)).tanh()
            gate = self.gate(torch.cat((days, content), dim=-1)).sigmoid()
            days = days + gate * content * (timing[..., :1] > 0)
        days = self.norm(days)
        weights = self.pool(days).softmax(dim=1)
        return self.head(torch.cat((days[:, -1], (weights * days).sum(dim=1)), dim=-1))
