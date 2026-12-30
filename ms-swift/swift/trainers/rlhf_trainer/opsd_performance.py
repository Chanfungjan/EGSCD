"""Batch on-policy rollouts across accumulation microbatches and measure phases."""

from collections import defaultdict, deque
from contextlib import contextmanager
from functools import wraps
import hashlib
import json
import os
import time

import torch
from transformers import TrainerCallback

from .evidence_opsd import EVIDENCE_PROMPT_MODES


class OPSDPerformanceCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.optimizer_start = None
        self.update_start = None
        self.start_step = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_step = state.global_step
        if getattr(self.trainer, 'opsd_prompt_mode', '') in EVIDENCE_PROMPT_MODES:
            state.train_batch_size = self.trainer._train_batch_size
            state.compute_steps(args, state.max_steps)

    def on_step_begin(self, args, state, control, **kwargs):
        self.update_start = time.perf_counter()

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.optimizer_start = time.perf_counter()

    def on_optimizer_step(self, args, state, control, **kwargs):
        if self.optimizer_start is not None:
            self.trainer._opsd_profile_add('optimizer_step', time.perf_counter() - self.optimizer_start)

    def on_step_end(self, args, state, control, **kwargs):
        if self.update_start is not None:
            self.trainer._opsd_profile_add('update_excluding_prefetch', time.perf_counter() - self.update_start)
        if os.environ.get('OPSD_SAVE_AFTER_RESUME') == '1' and state.global_step == self.start_step + 1:
            control.should_save = True
        path = os.environ.get('OPSD_CONTROL_FILE')
        if path and os.path.isfile(path):
            with open(path) as stream:
                target = json.load(stream).get('save_and_stop_at')
            if target is not None and state.global_step >= int(target):
                control.should_save = True
                control.should_training_stop = True


class OPSDPerformanceMixin:
    def create_scheduler(self, num_training_steps, optimizer=None):
        if (getattr(self, 'opsd_prompt_mode', '') in EVIDENCE_PROMPT_MODES
                and os.environ.get('OPSD_SCHEDULE_STEPS')):
            schedule_steps = int(os.environ['OPSD_SCHEDULE_STEPS'])
            if schedule_steps < num_training_steps:
                raise ValueError('OPSD_SCHEDULE_STEPS must cover the requested training budget.')
            num_training_steps = schedule_steps
        return super().create_scheduler(num_training_steps=num_training_steps, optimizer=optimizer)

    def _inner_training_loop(self, batch_size=None, args=None, resume_from_checkpoint=None,
                             trial=None, ignore_keys_for_eval=None):
        if (getattr(self, 'opsd_prompt_mode', '') in EVIDENCE_PROMPT_MODES
                and not self.args.auto_find_batch_size):
            batch_size = self.args.train_batch_size
        return super()._inner_training_loop(batch_size=batch_size, args=args,
                                            resume_from_checkpoint=resume_from_checkpoint,
                                            trial=trial, ignore_keys_for_eval=ignore_keys_for_eval)

    def _prepare_opsd_performance(self):
        if os.environ.get('OPSD_CPU_THREADS'):
            torch.set_num_threads(int(os.environ['OPSD_CPU_THREADS']))
        self._opsd_rollout_cache = deque()
        self._opsd_profile_totals = defaultdict(float)
        self._opsd_profile_calls = defaultdict(int)
        self._opsd_profile_enabled = os.environ.get('OPSD_PROFILE_TIMINGS', '0') == '1'
        self._opsd_graph_replays = 0
        self.add_callback(OPSDPerformanceCallback(self))
        if not self._opsd_profile_enabled:
            return
        for method_name, phase in [('_run_rollout_generation', 'rollout'),
                                   ('_prepare_opsd_encoded_inputs', 'prepare_pair'),
                                   ('compute_loss', 'loss_forward'), ('training_step', 'microbatch_with_backward'),
                                   ('_update_ema', 'ema_update')]:
            method = getattr(self, method_name)

            @wraps(method)
            def measured(*args, _method=method, _phase=phase, **kwargs):
                with self._opsd_profile_phase(_phase):
                    return _method(*args, **kwargs)

            setattr(self, method_name, measured)
        original_replay = torch.cuda.CUDAGraph.replay

        def replay(graph, *args, **kwargs):
            self._opsd_graph_replays += 1
            return original_replay(graph, *args, **kwargs)

        torch.cuda.CUDAGraph.replay = replay

    def _opsd_profile_add(self, phase, seconds):
        if getattr(self, '_opsd_profile_enabled', False):
            self._opsd_profile_totals[phase] += seconds
            self._opsd_profile_calls[phase] += 1

    @contextmanager
    def _opsd_profile_phase(self, phase):
        if not getattr(self, '_opsd_profile_enabled', False):
            yield
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        before = time.perf_counter()
        try:
            yield
        finally:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._opsd_profile_add(phase, time.perf_counter() - before)

    def _opsd_flush_profile(self, mode):
        if hasattr(self, '_opsd_actual_local_trajectories'):
            self._metrics[mode]['actual/local_trajectories_per_update'] = [self._opsd_actual_local_trajectories]
            self._metrics[mode]['actual/micro_batch_size'] = [self._opsd_actual_micro_batch_size]
            self._metrics[mode]['actual/accumulation_steps'] = [self._opsd_actual_accumulation]
            self._metrics[mode]['actual/global_trajectories_per_update'] = [
                self._opsd_actual_local_trajectories * self.args.world_size]
        if not getattr(self, '_opsd_profile_enabled', False):
            return
        for phase, total in self._opsd_profile_totals.items():
            self._metrics[mode][f'profile/{phase}_s'] = [total]
            self._metrics[mode][f'profile/{phase}_calls'] = [self._opsd_profile_calls[phase]]
        self._metrics[mode]['profile/cuda_graph_replays'] = [self._opsd_graph_replays]
        self._metrics[mode]['profile/cpu_threads'] = [torch.get_num_threads()]
        self._opsd_profile_totals.clear()
        self._opsd_profile_calls.clear()
        self._opsd_graph_replays = 0

    @staticmethod
    def _opsd_cache_key(inputs):
        payload = [{k: sample.get(k) for k in ('messages', 'query', 'videos', 'audios', 'images')}
                   for sample in inputs]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, num_items = super().get_batch_samples(epoch_iterator, num_batches, device)
        if (not getattr(self.args, 'opsd_batch_rollouts', False)
                or not batches or getattr(self, 'uopsd_enabled', False)):
            return batches, num_items
        self._opsd_rollout_cache.clear()
        flat = [sample for batch in batches for sample in self._normalize_batch_inputs(batch)]
        if not getattr(self, '_opsd_batch_verified', False):
            expected = self.args.per_device_train_batch_size
            observed = [len(batch) for batch in batches]
            if any(size != expected for size in observed[:-1]) or observed[-1] > expected:
                raise RuntimeError(f'Actual OPSD microbatches {observed} do not match the requested batch '
                                   f'{expected} and accumulation {self.args.gradient_accumulation_steps}.')
            self._opsd_batch_verified = True
        self._opsd_actual_local_trajectories = len(flat)
        self._opsd_actual_micro_batch_size = len(batches[0])
        self._opsd_actual_accumulation = len(batches)
        prompts = [self._build_student_sample(sample) for sample in flat]
        model = getattr(self, 'model_wrapped', self.model)
        generated, prompt_texts, completion_texts = self._run_rollout_generation(model, prompts, self.generation_config)
        offset = 0
        for batch in batches:
            size = len(batch)
            value = (generated[offset:offset + size], prompt_texts[offset:offset + size],
                     completion_texts[offset:offset + size])
            self._opsd_rollout_cache.append((self._opsd_cache_key(batch), value))
            offset += size
        if offset != len(generated):
            raise ValueError('Batched OPSD rollout count does not match the accumulated training microbatches.')
        return batches, num_items

    def _opsd_take_cached_rollout(self, inputs):
        cache = getattr(self, '_opsd_rollout_cache', None)
        if not cache:
            return None
        key, value = cache.popleft()
        if key != self._opsd_cache_key(inputs):
            cache.clear()
            return None
        return value
