"""Checkpoint the trainable-parameter EMA used by U-OPSD teachers."""

import json
import logging
import math
import os
from contextlib import nullcontext
from pathlib import Path
import uuid

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .opsd_ema_parallel import ema_parameter_owners, gather_ema_master


EMA_WEIGHTS_NAME = 'ema_teacher.safetensors'
EMA_METADATA_NAME = 'ema_teacher.meta.json'
EMA_FORMAT_VERSION = 1
EMA_ACCUMULATION = 'rank0_cpu_fp32'
logger = logging.getLogger(__name__)


def _master_dtype(dtype):
    if dtype in (torch.bfloat16, torch.float16, torch.float32):
        return torch.float32
    if dtype == torch.float64:
        return torch.float64
    raise ValueError(f'U-OPSD EMA requires floating-point trainable parameters, got {dtype}.')


class UOPSDEMAMixin:
    """Persist EMA separately from student weights, without loading all tensors on CPU."""

    @torch.no_grad()
    def _update_uopsd_ema(self):
        """Accumulate FP32 masters on their owners and synchronize teacher copies."""
        unwrapped = self.accelerator.unwrap_model(self.model)
        trainable = sorted((name, param) for name, param in unwrapped.named_parameters() if param.requires_grad)
        if not trainable:
            raise ValueError('U-OPSD EMA initialization found no trainable parameters.')
        plugin = getattr(getattr(self.accelerator, 'state', None), 'deepspeed_plugin', None)
        zero_stage_3 = plugin is not None and getattr(plugin, 'zero_stage', None) == 3
        context = nullcontext()
        if zero_stage_3:
            import deepspeed
            self._partition_zero3_params()
            context = deepspeed.zero.GatheredParameters([param for _, param in trainable])
        initialize = self._ema_params is None
        main = self.accelerator.is_main_process
        distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        rank = getattr(self.accelerator, 'process_index', 0)
        if initialize:
            parallel = (os.environ.get('OPSD_PARALLEL_EMA') == '1' and distributed
                        and torch.distributed.get_world_size() > 1)
            self._uopsd_ema_owners = ema_parameter_owners(trainable) if parallel else None
            if parallel and zero_stage_3:
                group = trainable[0][1].ds_process_group
                if (torch.distributed.get_world_size(group) != torch.distributed.get_world_size()
                        or torch.distributed.get_rank(group) != rank):
                    raise ValueError('Parallel EMA requires a single data-parallel process group.')
        owners = getattr(self, '_uopsd_ema_owners', None)
        if initialize:
            self._ema_params = {}
            self._uopsd_ema_master = {} if main or owners is not None else None
            self._uopsd_ema_fp32 = True
        if set(self._ema_params) != {name for name, _ in trainable} and not initialize:
            raise ValueError('U-OPSD EMA trainable parameter keys changed during training.')
        master = getattr(self, '_uopsd_ema_master', None)
        if (main or owners is not None) and master is None:
            raise ValueError('U-OPSD EMA owner is missing its FP32 master state.')
        with context:
            for name, param in trainable:
                owns = rank == owners[name] if owners is not None else main
                if initialize:
                    self._ema_params[name] = param.detach().clone()
                    if owns:
                        master[name] = param.detach().to(device='cpu', dtype=_master_dtype(param.dtype), copy=True)
                elif owns:
                    compact_copy = os.environ.get('OPSD_COMPACT_EMA_COPY') == '1'
                    current = param.detach().to(
                        device='cpu', dtype=param.dtype if compact_copy else master[name].dtype)
                    master[name].mul_(self.ema_decay).add_(current, alpha=1.0 - self.ema_decay)
                    teacher = master[name].to(dtype=param.dtype) if compact_copy else master[name]
                    self._ema_params[name].copy_(teacher)
                    del current
        if initialize and main:
            logger.info('Initialized U-OPSD CPU FP32 master EMA (%s) for %d trainable parameters',
                        'distributed owners' if owners is not None else 'rank zero', len(trainable))
        if distributed:
            for name, _ in trainable:
                torch.distributed.broadcast(self._ema_params[name], src=owners[name] if owners is not None else 0)

    def _initialize_uopsd_ema(self, resume_from_checkpoint=None):
        if getattr(self, '_uopsd_ema_initialized', False):
            return
        if resume_from_checkpoint:
            if not isinstance(resume_from_checkpoint, (str, os.PathLike)):
                raise ValueError('U-OPSD EMA resume requires an explicit checkpoint directory.')
            checkpoint_dir = Path(resume_from_checkpoint)
            if not (checkpoint_dir / EMA_WEIGHTS_NAME).is_file() or not (
                    checkpoint_dir / EMA_METADATA_NAME).is_file():
                raise ValueError(
                    f'U-OPSD resume requires {EMA_WEIGHTS_NAME} and {EMA_METADATA_NAME} in {checkpoint_dir}. '
                    'To start a fresh run from SFT weights, use the model path without resume_from_checkpoint.')
        self._ema_params = None
        with torch.no_grad():
            self._update_ema()
        if not self._ema_params:
            raise ValueError('U-OPSD EMA initialization found no trainable parameters.')
        if resume_from_checkpoint:
            self._load_uopsd_ema(resume_from_checkpoint)
        self._uopsd_ema_initialized = True

    def _save_uopsd_ema(self, checkpoint_dir):
        if getattr(self, '_uopsd_ema_owners', None) is None:
            return self._save_uopsd_ema_local(checkpoint_dir)
        local_master = self._uopsd_ema_master
        complete = gather_ema_master(self)
        try:
            if self.accelerator.is_main_process:
                self._uopsd_ema_master = complete
            self._save_uopsd_ema_local(checkpoint_dir)
        finally:
            self._uopsd_ema_master = local_master
        torch.distributed.barrier(group=self._uopsd_ema_checkpoint_group)

    def _save_uopsd_ema_local(self, checkpoint_dir):
        if not self.accelerator.is_main_process:
            return
        if not getattr(self, '_ema_params', None):
            raise ValueError('Cannot save an uninitialized U-OPSD EMA teacher.')
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        commit_id = uuid.uuid4().hex
        weights_path = checkpoint_dir / EMA_WEIGHTS_NAME
        metadata_path = checkpoint_dir / EMA_METADATA_NAME
        temporary_weights = checkpoint_dir / f'.{EMA_WEIGHTS_NAME}.{commit_id}.tmp'
        temporary_metadata = checkpoint_dir / f'.{EMA_METADATA_NAME}.{commit_id}.tmp'
        step = int(self.state.global_step)
        decay = float(self.ema_decay)
        tensors = {}
        manifest = {}
        master = getattr(self, '_uopsd_ema_master', None)
        accumulation = EMA_ACCUMULATION if master is not None else None
        try:
            for name, tensor in self._ema_params.items():
                stored = master[name] if accumulation else tensor.detach().to(device='cpu', copy=True)
                tensors[name] = stored.contiguous()
                manifest[name] = {'shape': list(tensor.shape), 'dtype': str(stored.dtype)}
                if accumulation:
                    manifest[name]['teacher_dtype'] = str(tensor.dtype)
            header = {
                'format_version': str(EMA_FORMAT_VERSION),
                'commit_id': commit_id,
                'global_step': str(step),
                'ema_decay': repr(decay),
            }
            if accumulation:
                header['accumulation'] = accumulation
            save_file(tensors, str(temporary_weights), metadata=header)
            metadata = {
                'format_version': EMA_FORMAT_VERSION,
                'commit_id': commit_id,
                'global_step': step,
                'ema_decay': decay,
                'weights_file': EMA_WEIGHTS_NAME,
                'weights_bytes': temporary_weights.stat().st_size,
                'parameters': manifest,
            }
            if accumulation:
                metadata['accumulation'] = accumulation
            with temporary_metadata.open('w', encoding='utf-8') as stream:
                json.dump(metadata, stream, indent=2, sort_keys=True)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_weights, weights_path)
            os.replace(temporary_metadata, metadata_path)
        finally:
            for temporary in (temporary_weights, temporary_metadata):
                temporary.unlink(missing_ok=True)

    def _load_uopsd_ema(self, checkpoint_dir):
        if not getattr(self, '_ema_params', None):
            raise ValueError('Initialize U-OPSD EMA parameter storage before loading its checkpoint.')
        checkpoint_dir = Path(checkpoint_dir)
        weights_path = checkpoint_dir / EMA_WEIGHTS_NAME
        metadata_path = checkpoint_dir / EMA_METADATA_NAME
        if not weights_path.is_file() or not metadata_path.is_file():
            raise ValueError(f'Missing U-OPSD EMA checkpoint files in {checkpoint_dir}.')
        try:
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            step = metadata['global_step']
            decay = metadata['ema_decay']
            manifest = metadata['parameters']
            accumulation = metadata.get('accumulation')
            if accumulation not in (None, EMA_ACCUMULATION):
                raise ValueError('Unsupported U-OPSD EMA accumulation format.')
            if accumulation is None and getattr(self, '_uopsd_ema_fp32', False):
                raise ValueError('U-OPSD exact resume requires the FP32 EMA master checkpoint.')
            if metadata['format_version'] != EMA_FORMAT_VERSION:
                raise ValueError('Unsupported U-OPSD EMA checkpoint format.')
            if metadata['weights_file'] != EMA_WEIGHTS_NAME or metadata['weights_bytes'] != weights_path.stat().st_size:
                raise ValueError('U-OPSD EMA weights file is incomplete or inconsistent with its metadata.')
            if type(step) is not int or step != int(self.state.global_step):
                raise ValueError(f'U-OPSD EMA step {step} does not match trainer step {self.state.global_step}.')
            if not isinstance(decay, (int, float)) or not math.isfinite(decay) or decay != float(self.ema_decay):
                raise ValueError(f'U-OPSD EMA decay {decay} does not match configured decay {self.ema_decay}.')
            if set(manifest) != set(self._ema_params):
                raise ValueError('U-OPSD EMA parameter keys do not match the current trainable parameters.')
            for name, tensor in self._ema_params.items():
                expected = {'shape': list(tensor.shape), 'dtype': str(tensor.dtype)}
                if accumulation:
                    expected.update(dtype=str(_master_dtype(tensor.dtype)), teacher_dtype=str(tensor.dtype))
                if manifest[name] != expected:
                    raise ValueError(f'U-OPSD EMA parameter shape or dtype mismatch: {name}.')
            with safe_open(str(weights_path), framework='pt', device='cpu') as reader:
                header = reader.metadata() or {}
                if (header.get('commit_id') != metadata['commit_id']
                        or header.get('format_version') != str(EMA_FORMAT_VERSION)
                        or header.get('global_step') != str(step)
                        or header.get('ema_decay') != repr(float(decay))
                        or header.get('accumulation') != accumulation):
                    raise ValueError('U-OPSD EMA weights and metadata do not belong to the same completed save.')
                if set(reader.keys()) != set(self._ema_params):
                    raise ValueError('U-OPSD EMA weights contain different parameter keys.')
                for name, tensor in self._ema_params.items():
                    if list(reader.get_slice(name).get_shape()) != list(tensor.shape):
                        raise ValueError(f'U-OPSD EMA tensor shape mismatch: {name}.')
                with torch.no_grad():
                    owners = getattr(self, '_uopsd_ema_owners', None)
                    owns_master = self.accelerator.is_main_process or owners is not None
                    if accumulation and owns_master:
                        if getattr(self, '_uopsd_ema_master', None) is None:
                            self._uopsd_ema_master = {}
                    for name, target in self._ema_params.items():
                        source = reader.get_tensor(name)
                        expected_dtype = _master_dtype(target.dtype) if accumulation else target.dtype
                        if source.dtype != expected_dtype:
                            raise ValueError(f'U-OPSD EMA tensor dtype mismatch: {name}.')
                        owns = (torch.distributed.get_rank() == owners[name]
                                if owners is not None else self.accelerator.is_main_process)
                        if accumulation and owns:
                            master = self._uopsd_ema_master
                            if name in master:
                                master[name].copy_(source)
                            else:
                                master[name] = source.clone()
                        target.copy_(source)
                        del source
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f'Invalid U-OPSD EMA checkpoint metadata in {checkpoint_dir}.') from error
