"""TinyCode: a small gated convolutional encoder with one shared body and two output logits.

    tokens -> embedding -> n residual blocks (LayerNorm -> dilated gated conv) -> max+mean pool -> MLP -> [vuln, SATD]

This file is self-contained: it is copied next to saved checkpoints so the model loads with
AutoModelForSequenceClassification.from_pretrained(dir, trust_remote_code=True).

Convolutions use Conv2d over a (batch, channels, 1, length) tensor rather than Conv1d because the
organizers' FLOP counter (torch.profiler) counts aten::conv2d and silently ignores conv1d.
Using the counted operator keeps our reported compute honest.

`logit_bias` holds a fixed per-label shift chosen on the validation split, so that the organizers'
hard-coded 0.5 threshold is equivalent to our tuned per-label thresholds.
"""
import torch
import torch.nn as nn
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class TinyCodeConfig(PretrainedConfig):
    model_type = "tinycode"

    def __init__(self, vocab_size=16000, d_model=128, n_layers=4, kernel_size=5, dilations=(1, 2, 4, 8),
                 dropout=0.1, num_labels=2, pad_token_id=0, max_position_embeddings=512, sub_batch=100,
                 init="small", **kwargs):
        self.vocab_size, self.d_model, self.n_layers = vocab_size, d_model, n_layers
        self.kernel_size, self.dilations, self.dropout = kernel_size, list(dilations), dropout
        self.max_position_embeddings = max_position_embeddings
        self.init = init  # "small" (embeddings std 0.02, normal weights) or "torch" (PyTorch defaults)
        self.sub_batch = sub_batch  # 0 turns length-aware sub-batching off
        super().__init__(num_labels=num_labels, pad_token_id=pad_token_id, **kwargs)


class GatedBlock(nn.Module):
    def __init__(self, d, k, dilation, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.conv = nn.Conv2d(d, 2 * d, (1, k), padding=(0, (k - 1) // 2 * dilation), dilation=(1, dilation))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, mask):
        # Mask AFTER the norm: its learned bias makes padded positions non-zero, and the convolution would
        # then read them, so predictions would depend on how much padding a row happens to get.
        y = self.conv((self.norm(h) * mask).transpose(1, 2).unsqueeze(2)).squeeze(2).transpose(1, 2)
        a, b = y.chunk(2, -1)
        return (h + self.drop(a * torch.sigmoid(b))) * mask


class TinyCodeForSequenceClassification(PreTrainedModel):
    config_class = TinyCodeConfig
    base_model_prefix = "tinycode"

    def __init__(self, config):
        super().__init__(config)
        d = config.d_model
        self.embed = nn.Embedding(config.vocab_size, d, padding_idx=config.pad_token_id)
        self.drop = nn.Dropout(config.dropout)
        dil = config.dilations
        self.blocks = nn.ModuleList([GatedBlock(d, config.kernel_size, dil[i % len(dil)], config.dropout)
                                     for i in range(config.n_layers)])
        self.classifier = nn.Sequential(nn.Dropout(config.dropout), nn.Linear(2 * d, d), nn.GELU(),
                                        nn.Dropout(config.dropout), nn.Linear(d, config.num_labels))
        self.register_buffer("logit_bias", torch.zeros(config.num_labels))
        self.post_init()

    def _init_weights(self, module):
        if self.config.init == "torch":
            return  # keep the initialisation every layer already has
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def encode(self, input_ids, attention_mask=None):
        mask = (input_ids != self.config.pad_token_id) if attention_mask is None else attention_mask.bool()
        mask = mask.unsqueeze(-1)
        h = self.drop(self.embed(input_ids)) * mask
        for block in self.blocks:
            h = block(h, mask)
        return h, mask

    def _logits(self, input_ids, attention_mask=None):
        h, mask = self.encode(input_ids, attention_mask)
        big = h.masked_fill(~mask, torch.finfo(h.dtype).min)
        pooled = torch.cat([big.max(1).values, (h * mask).sum(1) / mask.sum(1).clamp(min=1)], -1)
        return self.classifier(pooled) + self.logit_bias

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        n, sub = input_ids.shape[0], self.config.sub_batch
        if self.training or not sub or n <= sub:
            logits = self._logits(input_ids, attention_mask)
        else:
            # The organizers pad every row to the longest function in the WHOLE set. Sort the rows by real
            # length and run them in groups cut to the group's longest row. Outputs are unchanged (padding is
            # masked everywhere); the skipped padding is compute that is really not done.
            mask = (input_ids != self.config.pad_token_id) if attention_mask is None else attention_mask.bool()
            lengths, order = mask.sum(1).sort()
            cuts = lengths.tolist()
            parts = []
            for i in range(0, n, sub):
                idx, width = order[i:i + sub], max(1, cuts[min(i + sub, n) - 1])
                parts.append(self._logits(input_ids[idx, :width], mask[idx, :width]))
            logits = torch.cat(parts)[order.argsort()]
        loss = None
        if labels is not None:
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
        return SequenceClassifierOutput(loss=loss, logits=logits)
