"""Distribute independent FP32 EMA updates without changing checkpoint format."""

import torch


def ema_parameter_owners(trainable):
    world = torch.distributed.get_world_size()
    loads = [0] * world
    owners = {}
    ordered = sorted(trainable, key=lambda item: (-getattr(item[1], 'ds_numel', item[1].numel()), item[0]))
    for name, param in ordered:
        owner = min(range(world), key=lambda rank: (loads[rank], rank))
        owners[name] = owner
        loads[owner] += getattr(param, 'ds_numel', param.numel())
    return owners


def gather_ema_master(trainer):
    owners = trainer._uopsd_ema_owners
    rank = torch.distributed.get_rank()
    group = getattr(trainer, '_uopsd_ema_checkpoint_group', None)
    if group is None:
        group = torch.distributed.new_group(backend='gloo')
        trainer._uopsd_ema_checkpoint_group = group
    complete = {} if rank == 0 else None
    for name in sorted(owners):
        owner = owners[name]
        if rank == 0:
            if owner == 0:
                complete[name] = trainer._uopsd_ema_master[name]
            else:
                teacher = trainer._ema_params[name]
                dtype = torch.float64 if teacher.dtype == torch.float64 else torch.float32
                tensor = torch.empty(teacher.shape, dtype=dtype, device='cpu')
                torch.distributed.recv(tensor, src=owner, group=group)
                complete[name] = tensor
        elif rank == owner:
            torch.distributed.send(trainer._uopsd_ema_master[name], dst=0, group=group)
    return complete
