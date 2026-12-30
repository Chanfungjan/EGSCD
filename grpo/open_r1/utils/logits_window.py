"""Limit vocabulary projection to positions actually consumed by generation/RL."""
from contextlib import contextmanager


@contextmanager
def lm_head_window(model, keep):
    """Keep the full transformer input, selecting only the final LM-head positions."""
    if keep is None:
        yield
        return
    if keep < 1:
        raise ValueError('LM-head window must contain at least one position')
    head = model.get_output_embeddings()
    if head is None:
        head = getattr(model, 'lm_head', None)
    if head is None:
        raise TypeError(f'Cannot locate the vocabulary projection on {type(model).__name__}')

    def select_positions(module, inputs):
        return (inputs[0][:, -keep:, :], *inputs[1:])

    handle = head.register_forward_pre_hook(select_positions)
    try:
        yield
    finally:
        handle.remove()
