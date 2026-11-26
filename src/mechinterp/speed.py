"""A speed fix for TransformerLens 3.1 on the CPU, used from notebook 06 on.

TransformerLens 3.1 multiplies by each MLP weight and the unembedding as `F.linear(x, W.T.contiguous())`,
to match Hugging Face's memory layout. `.contiguous()` copies the whole matrix on every forward pass
unless `W.T` is already laid out contiguously. For Gemma-2-2B that is about 10 GB copied per call, most
of a forward pass's time on a CPU. Storing each of those weights transposed in memory (same shape, same
values) makes the copy a no-op, and the results are bit-for-bit the same."""

WEIGHTS = ("W_gate", "W_in", "W_out", "W_U")


def skip_weight_copies(model):
    """Store the MLP and unembedding weights of a HookedTransformer so that TransformerLens's per-call
    `.T.contiguous()` doesn't copy them. Changes memory layout only; returns how many weights changed."""
    n = 0
    for name, p in model.named_parameters():
        if name.endswith(WEIGHTS) and p.dim() == 2 and not p.T.is_contiguous():
            p.data = p.data.T.contiguous().T
            n += 1
    return n
