"""Analytical FLOPs of TinyCode, to cross-check the organizers' profiler count (which omits some ops)."""


def tinycode_flops(config, seq_len, batch=1):
    """Multiplications + additions per forward pass, counted as 2 per multiply-accumulate."""
    d, n, k = config.d_model, config.n_layers, config.kernel_size
    conv = n * 2 * d * 2 * d * k * seq_len          # Conv2d d -> 2d, kernel k, per token
    gate = n * 3 * d * seq_len                       # sigmoid is cheap; elementwise multiply + add
    norm = n * 4 * d * seq_len
    head = 2 * (2 * d * d) + 2 * (d * config.num_labels)
    return float((conv + gate + norm + head) * batch)
