"""Write lightweight progress records from the training process itself."""
import json
import os
import time
from pathlib import Path

import torch
from transformers import TrainerCallback
from open_r1.utils.checkpoint_memory import _release_host_buffers, _memory_gib


class LocalTrainingProgressCallback(TrainerCallback):
    def __init__(self):
        self.started = None

    def write(self, args, state, phase, logs=None):
        if not state.is_world_process_zero:
            return
        elapsed = time.monotonic() - self.started if self.started is not None else None
        record = {
            "phase": phase, "global_step": state.global_step,
            "max_steps": state.max_steps, "epoch": state.epoch,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "train_elapsed_seconds": elapsed,
            "world_size": args.world_size,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "gpu_peak_allocated_gib_rank0": torch.cuda.max_memory_allocated() / 1024**3,
            "gpu_peak_reserved_gib_rank0": torch.cuda.max_memory_reserved() / 1024**3,
            "host_cgroup_memory_gib": _memory_gib(),
        }
        if logs:
            record["latest_log"] = logs
        target = Path(args.output_dir) / "progress.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(target)

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()
        self.write(args, state, "training")

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.write(args, state, "training", logs)

    def on_step_end(self, args, state, control, **kwargs):
        trim_steps = int(os.environ.get('OPPO_HOST_TRIM_STEPS', '0'))
        if trim_steps and state.global_step % trim_steps == 0:
            _release_host_buffers()
        stop_step = os.environ.get('OPPO_CHECKPOINT_PROBE_STOP_STEP')
        if stop_step and state.global_step >= int(stop_step):
            control.should_save = True
            control.should_training_stop = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self.write(args, state, "saving")
