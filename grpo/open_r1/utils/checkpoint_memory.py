"""Bound host-memory use while writing standard DeepSpeed ZeRO checkpoints."""
import ctypes
import gc
import json
import os
from functools import wraps
from pathlib import Path

import torch.distributed as dist


def _flush_file(path):
    with open(path, 'rb') as handle:
        os.fsync(handle.fileno())
        try:
            os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


class _ModelShardWriter:
    """Keep at most one shard (or one oversized tensor) in host memory."""

    def __init__(self, directory, max_bytes=1024**3):
        self.directory = Path(directory)
        self.max_bytes = max_bytes
        self.tensors = {}
        self.size = 0
        self.total = 0
        self.shards = []

    def add(self, name, tensor):
        size = tensor.numel() * tensor.element_size()
        if self.tensors and self.size + size > self.max_bytes:
            self.flush()
        self.tensors[name] = tensor.detach().to(device='cpu', copy=True).contiguous()
        self.size += size
        self.total += size
        if self.size >= self.max_bytes:
            self.flush()

    def flush(self):
        if not self.tensors:
            return
        from safetensors.torch import save_file
        path = self.directory / f'.oppo-model-{len(self.shards):05d}.safetensors'
        save_file(self.tensors, str(path), metadata={'format': 'pt'})
        self.shards.append((path, list(self.tensors)))
        self.tensors.clear()
        self.size = 0
        _release_host_buffers()
        _flush_file(path)

    def finish(self):
        self.flush()
        weight_map = {}
        for i, (path, names) in enumerate(self.shards, 1):
            name = f'model-{i:05d}-of-{len(self.shards):05d}.safetensors'
            path.replace(self.directory / name)
            weight_map.update(dict.fromkeys(names, name))
        index = self.directory / 'model.safetensors.index.json'
        temporary = index.with_suffix('.json.tmp')
        temporary.write_text(json.dumps({'metadata': {'total_size': self.total},
                                         'weight_map': weight_map}, indent=2) + '\n')
        temporary.replace(index)
        _flush_file(index)


def _save_outcome(error):
    outcome = [error]
    dist.broadcast_object_list(outcome, src=0)
    if outcome[0] is not None:
        raise RuntimeError(f'Streaming model checkpoint failed: {outcome[0]}')


class StreamingZeroCheckpointMixin:
    def save_model(self, output_dir=None, _internal_call=False):
        if os.environ.get('OPPO_STREAM_ZERO_MODEL') != '1' or not self.is_deepspeed_enabled:
            return super().save_model(output_dir, _internal_call=_internal_call)
        engine = self.deepspeed
        if not engine.zero_optimization_partition_weights():
            return super().save_model(output_dir, _internal_call=_internal_call)
        if not self.args.save_safetensors or getattr(self.model, 'peft_config', None):
            raise RuntimeError('Streaming ZeRO model saving requires a full safetensors model.')
        if dist.get_world_size(engine.optimizer.dp_process_group) != dist.get_world_size():
            raise RuntimeError('Streaming ZeRO model saving requires pure data parallelism.')
        from deepspeed.runtime.zero.partition_parameters import GatheredParameters

        directory = Path(output_dir or self.args.output_dir)
        rank = dist.get_rank()
        error = None
        writer = None
        if rank == 0:
            try:
                self._save(str(directory), state_dict={})
                writer = _ModelShardWriter(directory)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        _save_outcome(error)
        _release_host_buffers()
        dist.barrier()
        if rank == 0:
            print(f'[Streaming model checkpoint] start memory_gib={_memory_gib()}', flush=True)

        if engine._optimizer_has_ckpt_event_prologue():
            engine.optimizer.checkpoint_event_prologue()
        try:
            for prefix, module in engine.module.named_modules():
                prefix = prefix + '.' if prefix else ''
                with GatheredParameters(list(module.parameters(recurse=False)), modifier_rank=0):
                    error = None
                    if rank == 0:
                        try:
                            for name, param in module._parameters.items():
                                if param is not None:
                                    writer.add(prefix + name, param)
                            for name, buf in module._buffers.items():
                                if buf is not None and name not in module._non_persistent_buffers_set:
                                    writer.add(prefix + name, buf)
                        except Exception as exc:
                            error = f'{type(exc).__name__}: {exc}'
                _save_outcome(error)
            error = None
            if rank == 0:
                try:
                    writer.finish()
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
            _save_outcome(error)
        finally:
            if engine._optimizer_has_ckpt_event_epilogue():
                engine.optimizer.checkpoint_event_epilogue()
        _release_host_buffers()
        if rank == 0:
            print(f'[Streaming model checkpoint] end memory_gib={_memory_gib()}', flush=True)
        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(commit_message='Model save')


def _release_host_buffers():
    gc.collect()
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except AttributeError:
        pass


def _memory_gib():
    path = Path('/sys/fs/cgroup/memory.current')
    return round(int(path.read_text()) / 1024**3, 2) if path.exists() else None


def apply_serial_zero_checkpoint():
    """Serialize only the noncollective optimizer-shard write, on pure DP jobs.

    All ranks still call DeepSpeed's public save_checkpoint together. Wrapping
    that public method in a rank loop would deadlock its internal collectives.
    The installed ZeRO-3 state_dict and _save_zero_checkpoint contain no
    collectives, so only their GPU-to-host staging and disk writes are ordered.
    Optimizer state, tensor locations, and the checkpoint format are unchanged.
    """
    if os.environ.get('OPPO_SERIAL_ZERO_CHECKPOINT') != '1':
        return
    from deepspeed.runtime.engine import DeepSpeedEngine

    original = DeepSpeedEngine._save_zero_checkpoint
    if getattr(original, '_oppo_serial', False):
        return

    @wraps(original)
    def save_zero_checkpoint(engine, save_path, tag):
        world = dist.get_world_size()
        if dist.get_world_size(engine.optimizer.dp_process_group) != world:
            raise RuntimeError('Serial ZeRO checkpointing requires pure data parallelism.')
        rank = dist.get_rank()
        _release_host_buffers()
        dist.barrier()
        for writer in range(world):
            error = None
            if rank == writer:
                print(f'[Serial checkpoint] rank={rank} start memory_gib={_memory_gib()}', flush=True)
                try:
                    original(engine, save_path, tag)
                    _flush_file(engine._get_zero_ckpt_name(save_path, tag))
                except Exception as exc:
                    error = f'{type(exc).__name__}: {exc}'
                finally:
                    _release_host_buffers()
                print(f'[Serial checkpoint] rank={rank} end memory_gib={_memory_gib()} error={error}', flush=True)
            outcome = [error]
            dist.broadcast_object_list(outcome, src=writer)
            if outcome[0] is not None:
                raise RuntimeError(f'Checkpoint rank {writer} failed: {outcome[0]}')

    save_zero_checkpoint._oppo_serial = True
    DeepSpeedEngine._save_zero_checkpoint = save_zero_checkpoint
