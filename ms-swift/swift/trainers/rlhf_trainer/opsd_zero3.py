"""Use ZeRO-3's existing parameter fetches to run an EMA teacher."""

from contextlib import contextmanager

import torch


@contextmanager
def partitioned_ema_teacher(trainer, model):
    trainer._partition_zero3_params()
    unwrapped = trainer.accelerator.unwrap_model(model)
    params = [(name, param) for name, param in unwrapped.named_parameters()
              if param.requires_grad and name in trainer._ema_params]
    saved = []
    for name, param in params:
        shard = param.ds_tensor
        if shard.device.type != 'cuda' or not shard.is_floating_point():
            raise ValueError('Partitioned EMA requires unquantized GPU parameter shards.')
        if getattr(param, 'ds_secondary_tensor', None) is not None:
            raise ValueError('Partitioned EMA does not support secondary parameter shards.')
        saved.append((name, param, shard.detach().clone()))
    try:
        with torch.no_grad():
            for name, param, _ in saved:
                shard = param.ds_tensor
                rank = torch.distributed.get_rank(group=param.ds_process_group)
                offset = rank * shard.numel()
                flat_ema = trainer._ema_params[name].reshape(-1)
                count = max(0, min(shard.numel(), flat_ema.numel() - offset))
                shard.zero_()
                if count:
                    shard[:count].copy_(flat_ema[offset:offset + count])
        yield
    finally:
        try:
            trainer._partition_zero3_params()
        finally:
            with torch.no_grad():
                for _, param, original in saved:
                    param.ds_tensor.copy_(original)
