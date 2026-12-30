# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
import time
import textwrap
from collections import defaultdict
from typing import Any, Callable, Optional, Union, Sized

import torch
import torch.utils.data
import transformers
import torch.nn as nn
from torch.utils.data import DataLoader, Sampler
import datasets
from datasets import Dataset, IterableDataset
from packaging import version
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled, is_deepspeed_available
from transformers.utils import is_peft_available, is_rich_available,  is_datasets_available
from transformers.trainer_utils import seed_worker
from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url, print_prompt_completions_sample
from trl import GRPOTrainer
from trl.import_utils import is_deepspeed_available
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
import PIL.Image

import copy
from torch.utils.data import Sampler
import warnings
import torch.distributed as dist


if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_wandb_available():
    import wandb

from open_r1.vlm_modules.vlm_module import VLMBaseModule
from open_r1.utils.logits_window import lm_head_window
from open_r1.utils.checkpoint_memory import StreamingZeroCheckpointMixin

import sys
import os as _os
_affect_r1_parent = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../../../.."))
if _affect_r1_parent not in sys.path:
    sys.path.insert(0, _affect_r1_parent)

try:
    from affect_r1.omni_perception_utils import (
        OmniPerceptionConfig,
        OmniPerceptionVersion,
        mask_all_multimodal,
        mask_visual_inputs,
        mask_audio_inputs,
        compute_omni_perception_loss_v0,
        compute_omni_perception_loss_v1,
        compute_omni_perception_loss_v2,
    )
    OMNI_PERCEPTION_AVAILABLE = True
except ImportError:
    OMNI_PERCEPTION_AVAILABLE = False
    OmniPerceptionConfig = None

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class RepeatRandomSampler(Sampler):
    """
    Sampler that repeats the indices of a dataset in a structured manner.

    Args:
        data_source (`Sized`):
            Dataset to sample from.
        mini_repeat_count (`int`):
            Number of times to repeat each index per batch.
        batch_size (`int`, *optional*, defaults to `1`):
            Number of unique indices per batch.
        repeat_count (`int`, *optional*, defaults to `1`):
            Number of times to repeat the full sampling process.
        seed (`int` or `None`, *optional*, defaults to `None`):
            Random seed for reproducibility.
    """

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        seed: Optional[int] = None,
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.seed = seed
        self.generator = torch.Generator()
        if seed is not None:
            self.generator.manual_seed(seed)

    def __iter__(self):
        indexes = torch.randperm(self.num_samples, generator=self.generator).tolist()
        indexes = [indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        full_groups = self.num_samples // self.batch_size
        return full_groups * self.batch_size * self.mini_repeat_count * self.repeat_count


class VLMGRPOTrainer(StreamingZeroCheckpointMixin, Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs="weqweasdas/RM-Gemma-2B",
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        vlm_module: VLMBaseModule = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        freeze_vision_modules: Optional[bool] = True,
        attn_implementation: str = "flash_attention_2",
        torch_dtype: str = "bfloat16",
        reference_model_name_or_path: Optional[str] = None,
        **kwargs,
    ):
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")
        
        self.vlm_module = vlm_module

        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation
        if model_init_kwargs.get("torch_dtype") is None:
            model_init_kwargs["torch_dtype"] = torch_dtype
        
        assert isinstance(model, str), "model must be a string in the current implementation"
        model_id = model
        torch_dtype = model_init_kwargs.get("torch_dtype")
        if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
            pass
        elif isinstance(torch_dtype, str):
            torch_dtype = getattr(torch, torch_dtype)
        else:
            raise ValueError(
                "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
                f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
            )
        model_cls = self.vlm_module.get_model_class(model_id, model_init_kwargs)
        model = model_cls.from_pretrained(model_id, **model_init_kwargs)

        self.vision_modules_keywords = self.vlm_module.get_vision_modules_keywords()
        if peft_config is not None:
            def find_all_linear_names(model, multimodal_keywords):
                cls = torch.nn.Linear
                lora_module_names = set()
                for name, module in model.named_modules():
                    if any(mm_keyword in name for mm_keyword in multimodal_keywords):
                        continue
                    if isinstance(module, cls):
                        lora_module_names.add(name)
                for m in lora_module_names:
                    if "embed_tokens" in m:
                        lora_module_names.remove(m)
                return list(lora_module_names)
            target_modules = find_all_linear_names(model, self.vision_modules_keywords)
            peft_config.target_modules = target_modules
            model = get_peft_model(model, peft_config)

        if freeze_vision_modules:
            print("Freezing vision modules...")
            for n, p in model.named_parameters():
                if any(keyword in n for keyword in self.vision_modules_keywords):
                    p.requires_grad = False

        if args.gradient_checkpointing:
            model = self._enable_gradient_checkpointing(model, args)

        reference_id = reference_model_name_or_path or model_id
        print(f"[GRPO] Policy initialization: {model_id}; fixed KL reference: {reference_id}")
        if reference_model_name_or_path or is_deepspeed_zero3_enabled() or is_deepspeed_available():
            self.ref_model = model_cls.from_pretrained(reference_id, **model_init_kwargs)
        elif peft_config is None:
            self.ref_model = create_reference_model(model)
        else:
            self.ref_model = None

        if processing_class is None:
            processing_cls = self.vlm_module.get_processing_class()
            processing_class = processing_cls.from_pretrained(model_id, trust_remote_code=model_init_kwargs.get("trust_remote_code", None))
            for processing_keyword in self.vlm_module.get_custom_processing_keywords():
                if processing_keyword in kwargs:
                    setattr(processing_class, processing_keyword, kwargs[processing_keyword])
            if getattr(processing_class, "tokenizer",  None) is not None:
                pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.pad_token_id = pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
            else:
                assert isinstance(processing_class, PreTrainedTokenizerBase), "processing_class must be an instance of PreTrainedTokenizerBase if it has no tokenizer attribute"
                pad_token_id = processing_class.pad_token_id
        self.vlm_module.post_model_init(model, processing_class)
        self.vlm_module.post_model_init(self.ref_model, processing_class)


        total_trainable_params = 0
        for name, p in model.named_parameters():
            if p.requires_grad:
                total_trainable_params += p.numel()


        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match number of reward "
                    f"functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)


        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        def data_collator(features):
            return features

        self.max_prompt_length = args.max_prompt_length
        self.max_prompt_length = None
        self.num_generations = args.num_generations
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.min_p = args.min_p
        self.repetition_penalty = args.repetition_penalty
     
        if args.max_prompt_length is not None:
            warnings.warn("Setting max_prompt_length is currently not supported, it has been set to None")

        self.max_completion_length = args.max_completion_length
        self.num_generations = args.num_generations
        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,  
            pad_token_id=processing_class.tokenizer.pad_token_id,
            bos_token_id=processing_class.tokenizer.bos_token_id,
            eos_token_id=processing_class.tokenizer.eos_token_id,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            min_p=self.min_p,
            repetition_penalty=self.repetition_penalty,
            cache_implementation=args.cache_implementation,
            renormalize_logits=True,
        )
        if hasattr(self.vlm_module, "get_eos_token_id"):
            self.generation_config.eos_token_id = self.vlm_module.get_eos_token_id(processing_class)
            print(222, self.vlm_module.get_eos_token_id(processing_class))

        try:
            tokenizer = getattr(processing_class, "tokenizer", processing_class)
            bad_tokens = []

            for token_attr in ["image_token", "video_token", "audio_token"]:
                token = getattr(tokenizer, token_attr, None)
                if token is not None:
                    tid = tokenizer.convert_tokens_to_ids(token)
                    if tid is not None and tid != tokenizer.pad_token_id:
                        bad_tokens.append([int(tid)])

            config = model.config
            for cfg_attr in [
                "vision_start_token_id",
                "vision_end_token_id",
                "vision_token_id",
                "audio_start_token_id",
                "audio_end_token_id",
                "audio_token_id",
                "image_token_id",
                "audio_token_index",
                "image_token_index",
                "video_token_index",
            ]:
                if hasattr(config, cfg_attr):
                    tid = getattr(config, cfg_attr)
                    if tid is not None:
                        bad_tokens.append([int(tid)])

            if len(bad_tokens) > 0:
                if self.generation_config.bad_words_ids is None:
                    self.generation_config.bad_words_ids = bad_tokens
                else:
                    self.generation_config.bad_words_ids = (
                        self.generation_config.bad_words_ids + bad_tokens
                    )
        except Exception:
            pass

        self.beta = args.beta
        self.epsilon_low = args.epsilon
        self.epsilon_high = args.epsilon_high if args.epsilon_high is not None else args.epsilon


        self.num_iterations = args.num_iterations
        self._step = 0
        self._buffered_inputs = [None] * args.gradient_accumulation_steps

        model.warnings_issued["estimate_tokens"] = True

        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        num_processes = self.accelerator.num_processes
        global_batch_size = args.per_device_train_batch_size * num_processes
        possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
        if self.args.eval_strategy != "no":
            global_batch_size = args.per_device_eval_batch_size * num_processes
            possible_values = [n_gen for n_gen in range(2, global_batch_size + 1) if (global_batch_size) % n_gen == 0]
            if self.num_generations not in possible_values:
                raise ValueError(
                    f"The global eval batch size ({num_processes} x {args.per_device_eval_batch_size}) must be evenly "
                    f"divisible by the number of generations per prompt ({self.num_generations}). Given the current "
                    f"eval batch size, the valid values for the number of generations are: {possible_values}."
                )

        set_seed(args.seed, device_specific=True)

        self.model_accepts_loss_kwargs = False

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

        omni_perception_config = getattr(args, 'omni_perception_config', {})
        self.use_omni_perception = omni_perception_config.get('enabled', False) if omni_perception_config else False
        
        print(f"[Omni-Perception DEBUG] omni_perception_config: {omni_perception_config}")
        print(f"[Omni-Perception DEBUG] use_omni_perception: {self.use_omni_perception}")
        print(f"[Omni-Perception DEBUG] OMNI_PERCEPTION_AVAILABLE: {OMNI_PERCEPTION_AVAILABLE}")
        
        if self.use_omni_perception:
            if not OMNI_PERCEPTION_AVAILABLE:
                if os.getenv("OPPO_STRICT_OMNI") == "1":
                    raise RuntimeError("OPPO requires affect_r1.omni_perception_utils; refusing to disable its loss")
                warnings.warn(
                    "Omni-Perception is enabled but omni_perception_utils module is not available. "
                    "Please ensure affect_r1.omni_perception_utils is in PYTHONPATH."
                )
                self.use_omni_perception = False
                self.omni_perception_config = None
            else:
                self.omni_perception_config = OmniPerceptionConfig.from_dict(omni_perception_config)
                print(f"[Omni-Perception] Initialized: {self.omni_perception_config}")
        else:
            self.omni_perception_config = None

    def create_scheduler(self, num_training_steps, optimizer=None):
        plan_path = os.environ.get("OPPO_RESUME_SCHEDULE")
        if not plan_path:
            return super().create_scheduler(num_training_steps, optimizer)
        if self.lr_scheduler is None:
            with open(plan_path) as handle:
                plan = json.load(handle)
            anchor, end = plan["anchor_step"], plan["target_step"]
            rates, bases = plan["anchor_lrs"], plan["base_lrs"]
            if end <= anchor:
                raise ValueError("Continuation schedule must end after the restored step")
            functions = []
            for rate, base in zip(rates, bases):
                def factor(step, rate=rate, base=base):
                    return rate / base * max(0.0, min(1.0, (end - step) / (end - anchor)))
                functions.append(factor)
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer if optimizer is not None else self.optimizer, functions
            )
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def _enable_gradient_checkpointing(self, model: PreTrainedModel, args: GRPOConfig) -> PreTrainedModel:
        """Enables gradient checkpointing for the model."""
        model.config.use_cache = False

        if is_peft_model(model):
            model.base_model.gradient_checkpointing_enable()
        else:
            try:
                model.gradient_checkpointing_enable()
            except:
                model.language_model.config.use_cache = False
                model.vision_model.gradient_checkpointing = True
                model.vision_model.encoder.gradient_checkpointing = True
                model.language_model._set_gradient_checkpointing()
                args.gradient_checkpointing = False

        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        use_reentrant = (
            "use_reentrant" not in gradient_checkpointing_kwargs or gradient_checkpointing_kwargs["use_reentrant"]
        )

        if use_reentrant:
            model.enable_input_require_grads()

        return model
    
    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]


    def _get_per_token_logps(self, model, input_ids, attention_mask, completion_length=None, **custom_multimodal_inputs):
        keep = completion_length + 1 if completion_length is not None else None
        optimized = os.getenv('OPPO_COMPLETION_LOGITS_ONLY', '0') == '1'
        with lm_head_window(model, keep if optimized else None):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                **custom_multimodal_inputs,
            ).logits
        if keep is not None:
            logits = logits[:, -keep:, :]
            input_ids = input_ids[:, -keep:]
        logits = logits[:, :-1, :]
        input_ids = input_ids[:, 1:]
        per_token_logps = []
        for logits_row, input_ids_row in zip(logits, input_ids):
            log_probs = logits_row.log_softmax(dim=-1)
            token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
            per_token_logps.append(token_log_prob)
        return torch.stack(per_token_logps)


    def _prepare_inputs(self, inputs):
        mode = "eval" if self.control.should_evaluate else "train"
        if mode == "train":
            if self.state.global_step % self.num_iterations == 0:
                inputs = self._generate_and_score_completions(inputs)
                self._buffered_inputs[self._step % self.args.gradient_accumulation_steps] = inputs
            else:
                inputs = self._buffered_inputs[self._step % self.args.gradient_accumulation_steps]
            self._step += 1
        else:
            inputs = self._generate_and_score_completions(inputs)
        return inputs


    def _get_key_from_inputs(self, x, key):
        ele = x.get(key, None)
        assert ele is not None, f"The key {key} is not found in the input"
        if isinstance(ele, list):
            return [e for e in ele]
        else:
            return [ele]

    def _record_phase_time(self, name=None):
        if os.getenv('OPPO_PROFILE_PHASES', '0') != '1':
            return
        torch.cuda.synchronize(self.accelerator.device)
        current = time.perf_counter()
        if name is not None:
            mode = 'train' if self.model.training else 'eval'
            self._metrics[mode][f'timing_seconds/{name}'].append(current - self._phase_started)
        self._phase_started = current

    def _generate_and_score_completions(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        self._record_phase_time()
        device = self.accelerator.device
        prompts = [x["prompt"] for x in inputs]
        prompts_text = self.vlm_module.prepare_prompt(self.processing_class, inputs)
        use_audio_in_video = inputs[0].get("use_audio_in_video", False)
        images, videos, audios = [], [], []


        for each in inputs:
            if each["images"] is not None:
                images.extend(each["images"])
            if each["audios"] is not None:
                audios.extend(each["audios"])
            if each["videos"] is not None:
                videos.extend(each["videos"])
        if len(images) == 0: images = None
        if len(audios) == 0: audios = None
        if len(videos) == 0: videos = None


        prompt_inputs = self.vlm_module.prepare_model_inputs(
            self.processing_class,
            prompts_text,
            images,
            audios,
            videos,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
            use_audio_in_video=False,
        )
        if (
            "input_features" in prompt_inputs
            and prompt_inputs["input_features"] is not None
            and "audio_feature_lengths" not in prompt_inputs
            and "feature_attention_mask" in prompt_inputs
        ):
            fam = prompt_inputs["feature_attention_mask"]
            prompt_inputs["audio_feature_lengths"] = fam.sum(dim=1)
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_inputs["use_audio_in_video"] = use_audio_in_video

        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]


        self._record_phase_time('prepare_inputs')
        try:
            with unwrap_model_for_generation(self.model_wrapped, self.accelerator) as unwrapped_model:
                was_training = unwrapped_model.training
                try:
                    unwrapped_model.eval()
                    optimized = os.getenv('OPPO_COMPLETION_LOGITS_ONLY', '0') == '1'
                    with lm_head_window(unwrapped_model, 1 if optimized else None):
                        generate_returned_result = unwrapped_model.generate(
                            **{k: v for k, v in prompt_inputs.items() if k not in self.vlm_module.get_non_generate_params()},
                            generation_config=self.generation_config
                        )
                finally:
                    unwrapped_model.train(was_training)
                prompt_length = prompt_ids.size(1)
                if not self.vlm_module.is_embeds_input():
                    prompt_completion_ids = generate_returned_result
                    completion_ids = prompt_completion_ids[:, prompt_length:]
                else:
                    completion_ids = generate_returned_result
                    prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        except Exception as e:
            print(f"\n[Error] Exception during generate(): {e}")
            print(f"[Error] Failed inputs info (batch_size={len(inputs)}, use_audio_in_video={use_audio_in_video}):")
            for i, example in enumerate(inputs):
                print(f"--- Sample {i} ---")
                if isinstance(example, dict):
                    try:
                        print(f"Keys: {sorted(example.keys())}")
                    except Exception:
                        pass
                    if "path" in example:
                        print(f"Path: {example.get('path')}")
                    if "audio_path" in example:
                        print(f"Audio Path: {example.get('audio_path')}")
                    if "prompt" in example:
                        prompt_preview = str(example.get("prompt"))[200:]
                        print(f"Prompt preview: {prompt_preview}...")
                else:
                    print(f"Example type: {type(example).__name__}")
                    print(f"Example preview: {str(example)[200:]}...")
                if isinstance(prompts_text, (list, tuple)) and i < len(prompts_text):
                    prepared_preview = str(prompts_text[i])[200:]
                    print(f"Prepared prompt preview: {prepared_preview}...")
            raise


        self._record_phase_time('rollout')
        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        multimodal_keywords = self.vlm_module.get_custom_multimodal_keywords()
        excluded_keys = set()
        multimodal_inputs = {k: prompt_inputs[k] for k in multimodal_keywords if k in prompt_inputs and k not in excluded_keys}
        try:
            with torch.no_grad():
                if self.num_iterations > 1:
                    old_per_token_logps = self._get_per_token_logps(
                        self.model, prompt_completion_ids, attention_mask, completion_length=completion_ids.size(1), **multimodal_inputs
                    )
                else:
                    old_per_token_logps = None

                if self.beta == 0.0:
                    ref_per_token_logps = None
                elif self.ref_model is not None:
                    ref_per_token_logps = self._get_per_token_logps(
                        self.ref_model, prompt_completion_ids, attention_mask, completion_length=completion_ids.size(1), **multimodal_inputs
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps = self._get_per_token_logps(
                            self.model, prompt_completion_ids, attention_mask, completion_length=completion_ids.size(1), **multimodal_inputs
                        )
        except Exception as e:
            print(f"\n[Error] Exception during logit computation: {e}")
            print(f"[Error] Failed inputs info (batch_size={len(inputs)}, use_audio_in_video={use_audio_in_video}):")
            for i, example in enumerate(inputs):
                print(f"--- Sample {i} ---")
                if isinstance(example, dict):
                    try:
                        print(f"Keys: {sorted(example.keys())}")
                    except Exception:
                        pass
                    if "path" in example:
                        print(f"Path: {example.get('path')}")
                    if "audio_path" in example:
                        print(f"Audio Path: {example.get('audio_path')}")
                    if "prompt" in example:
                        prompt_preview = str(example.get("prompt"))[200:]
                        print(f"Prompt preview: {prompt_preview}...")
                else:
                    print(f"Example type: {type(example).__name__}")
                    print(f"Example preview: {str(example)[200:]}...")
                if isinstance(prompts_text, (list, tuple)) and i < len(prompts_text):
                    prepared_preview = str(prompts_text[i])[200:]
                    print(f"Prepared prompt preview: {prepared_preview}...")
            raise


        self._record_phase_time('reference_logps')
        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        assistant_prefix = os.getenv('OPPO_ASSISTANT_PREFIX', '')
        if assistant_prefix:
            completions_text = [assistant_prefix + text for text in completions_text]
        if os.getenv('OPPO_ROLLOUT_AUDIT', '0') == '1' and self.state.global_step < 2:
            import json
            from pathlib import Path
            audit_path = Path(self.args.output_dir) / f'rollout_audit_rank{self.accelerator.process_index}.jsonl'
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            with audit_path.open('a') as audit:
                for prompt, completion in zip(prompts_text, completions_text):
                    audit.write(json.dumps({'step': self.state.global_step, 'prompt': prompt,
                                            'completion': completion}, ensure_ascii=False) + '\n')

        if is_conversational(inputs[0]):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions_text]


        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        
        omni_perception_sim_results = None
        
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, PreTrainedModel):
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]
            else:
                reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                for key in reward_kwargs:
                    for example in inputs:
                        reward_kwargs[key].extend([example[key]])
                
                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                
                if isinstance(output_reward_func, tuple) and len(output_reward_func) == 2:
                    output_reward_func, extra = output_reward_func
                    if isinstance(extra, dict):
                        sim_results = extra.get("sim_results")
                    elif isinstance(extra, list):
                        sim_results = extra
                    else:
                        sim_results = None
                    if (
                        sim_results is not None
                        and self.use_omni_perception
                        and self.omni_perception_config
                        and self.omni_perception_config.version == OmniPerceptionVersion.V2
                    ):
                        func_name = reward_func.__name__
                        if 'perc' in func_name.lower() or 'perception' in func_name.lower():
                            omni_perception_sim_results = sim_results
                            print(f"[Omni-Perception V2] Captured similarity matrices from {func_name}, count: {len(sim_results)}")
                
                output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        if torch.isnan(rewards_per_func).all(dim=1).any():
            nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
            row_reward_kwargs = {key: value[nan_row_idx] for key, value in reward_kwargs.items()}
            row_reward_kwargs["prompt"] = prompts[nan_row_idx]
            row_reward_kwargs["completion"] = completions[nan_row_idx]
            warnings.warn(
                f"All reward functions returned None for the following kwargs: {row_reward_kwargs}. "
                "Please ensure that at least one reward function returns a valid reward."
            )
        rewards_per_func = self.accelerator.gather(rewards_per_func)
        

        def compute_advantage(rewards):
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
            
            mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            advantages = rewards - mean_grouped_rewards
            if self.args.scale_rewards:
                advantages = advantages / (std_grouped_rewards + 1e-4)
            return advantages, std_grouped_rewards

        process_slice = slice(
            self.accelerator.process_index * len(prompts),
            (self.accelerator.process_index + 1) * len(prompts),
        )

        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)
        
        advantages, std_grouped_rewards = compute_advantage(rewards)
        advantages = advantages[process_slice]

        mode = "eval" if self.control.should_evaluate else "train"

        if mode == "train":
            self._total_train_tokens += self.accelerator.gather_for_metrics(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self._total_train_tokens]


        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        self._metrics[mode]["completion_length"].append(completion_length)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, nn.Module):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}"].append(mean_rewards)
        self._metrics[mode]["reward"].append(rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())
        
        self._record_phase_time('rewards_and_routing_inputs')
        if self.log_completions and self.state.global_step % self.args.logging_steps == 0:
            prompts_to_log = gather_object(prompts_text)
            completions_to_log = gather_object(completions_text)
            rewards_to_log = {"sum": rewards.tolist()}
            for i, reward_func in enumerate(self.reward_funcs):
                if isinstance(reward_func, nn.Module):
                    reward_func_name = reward_func.config._name_or_path.split("/")[-1]
                else:
                    reward_func_name = reward_func.__name__
                rewards_to_log[reward_func_name] = rewards_per_func[:, i].tolist()
            advantages_to_log = gather_object(advantages.tolist())
            
            if self.accelerator.is_main_process:
                if is_rich_available():
                    print_prompt_completions_sample(
                        prompts_to_log,
                        completions_to_log,
                        rewards_to_log["sum"],
                        step=self.state.global_step,
                    )


        omni_perception_data = {}
        if self.use_omni_perception and self.omni_perception_config is not None:
            try:
                with torch.no_grad():
                    prompt_length = prompt_ids.size(1)
                    
                    if self.omni_perception_config.version == OmniPerceptionVersion.V0:
                        masked_inputs = mask_all_multimodal(
                            multimodal_inputs,
                            mask_ratio=self.omni_perception_config.mask_ratio,
                            noise=self.omni_perception_config.use_noise,
                        )
                        masked_per_token_logps = self._get_per_token_logps(
                            self.model, prompt_completion_ids, attention_mask, completion_length=completion_ids.size(1), **masked_inputs
                        )
                        omni_perception_data["masked_per_token_logps"] = masked_per_token_logps

                    elif self.omni_perception_config.version == OmniPerceptionVersion.V1:
                        no_v_inputs = mask_visual_inputs(
                            multimodal_inputs,
                            mask_ratio=self.omni_perception_config.mask_ratio,
                            noise=self.omni_perception_config.use_noise,
                        )
                        no_v_per_token_logps = self._get_per_token_logps(
                            self.model, prompt_completion_ids, attention_mask, completion_length=completion_ids.size(1), **no_v_inputs
                        )
                        omni_perception_data["no_v_per_token_logps"] = no_v_per_token_logps

                        no_a_inputs = mask_audio_inputs(
                            multimodal_inputs,
                            mask_ratio=self.omni_perception_config.mask_ratio,
                            noise=self.omni_perception_config.use_noise,
                        )
                        no_a_per_token_logps = self._get_per_token_logps(
                            self.model, prompt_completion_ids, attention_mask, completion_length=completion_ids.size(1), **no_a_inputs
                        )
                        omni_perception_data["no_a_per_token_logps"] = no_a_per_token_logps

                    elif self.omni_perception_config.version == OmniPerceptionVersion.V2:
                        no_v_inputs = mask_visual_inputs(
                            multimodal_inputs,
                            mask_ratio=self.omni_perception_config.mask_ratio,
                            noise=self.omni_perception_config.use_noise
                        )
                        no_v_per_token_logps = self._get_per_token_logps(
                            self.model, prompt_completion_ids, attention_mask, completion_length=completion_ids.size(1), **no_v_inputs
                        )
                        omni_perception_data["no_v_per_token_logps"] = no_v_per_token_logps
                        
                        no_a_inputs = mask_audio_inputs(
                            multimodal_inputs,
                            mask_ratio=self.omni_perception_config.mask_ratio,
                            noise=self.omni_perception_config.use_noise
                        )
                        no_a_per_token_logps = self._get_per_token_logps(
                            self.model, prompt_completion_ids, attention_mask, completion_length=completion_ids.size(1), **no_a_inputs
                        )
                        omni_perception_data["no_a_per_token_logps"] = no_a_per_token_logps
                        
                        omni_perception_data["completions_text"] = completions_text
                        print(f"[Omni-Perception V2] Computed no_v and no_a logps (routing masks will be in compute_loss)")
                        
            except Exception as e:
                import traceback
                print(f"[Omni-Perception ERROR] Failed to compute masked logps: {e}")
                traceback.print_exc()
                if os.getenv("OPPO_STRICT_OMNI") == "1":
                    raise
                omni_perception_data = {}
        
        sim_matrices = {}
        if self.use_omni_perception and self.omni_perception_config and self.omni_perception_config.version == OmniPerceptionVersion.V2:
            if omni_perception_sim_results is not None and len(omni_perception_sim_results) > 0:
                try:
                    from affect_reward import compute_modality_token_masks
                    
                    token_masks_dict = compute_modality_token_masks(
                        sim_results=omni_perception_sim_results,
                        completion_ids=completion_ids,
                        tokenizer=self.processing_class.tokenizer,
                        threshold=self.omni_perception_config.routing_threshold,
                    )
                    
                    sim_matrices = {
                        'visual_token_mask': token_masks_dict['visual_token_mask'],
                        'audio_token_mask': token_masks_dict['audio_token_mask'],
                    }
                    
                    print(f"[Omni-Perception V2] Converted sim_results to token masks, shapes: "
                          f"visual={sim_matrices['visual_token_mask'].shape}, "
                          f"audio={sim_matrices['audio_token_mask'].shape}")
                    
                    visual_ratio = sim_matrices['visual_token_mask'].sum() / sim_matrices['visual_token_mask'].numel()
                    audio_ratio = sim_matrices['audio_token_mask'].sum() / sim_matrices['audio_token_mask'].numel()
                    print(f"[Omni-Perception V2] Token routing: visual={visual_ratio:.2%}, audio={audio_ratio:.2%}")
                    
                except Exception as e:
                    import traceback
                    print(f"[Omni-Perception V2 ERROR] Failed to convert sim_results to token masks: {e}")
                    traceback.print_exc()
                    if os.getenv("OPPO_STRICT_OMNI") == "1":
                        raise
                    sim_matrices = {}
            else:
                print(f"[Omni-Perception V2 WARNING] No sim_results available; routing will cover all tokens")

        self._record_phase_time('masked_logps_and_routing')
        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "old_per_token_logps": old_per_token_logps,
            "ref_per_token_logps": ref_per_token_logps,
            "advantages": advantages,
            "multimodal_inputs": multimodal_inputs,
            "omni_perception_data": omni_perception_data,
            "sim_matrices": sim_matrices,
        }

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")


    

        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        multimodal_inputs = inputs["multimodal_inputs"]
        
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        per_token_logps = self._get_per_token_logps(
            model, input_ids, attention_mask, completion_length=completion_ids.size(1), **multimodal_inputs
        )
        self._record_phase_time('policy_logps')

        advantages = inputs["advantages"]
        mode = "eval" if self.control.should_evaluate else "train"
        old_per_token_logps = inputs["old_per_token_logps"] if self.num_iterations > 1 else per_token_logps.detach()

        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        if self.beta > 0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum()
            mean_kl_for_threshold = self.accelerator.gather_for_metrics(mean_kl.detach()).mean().item()
            self._metrics[mode]["kl"].append(mean_kl_for_threshold)
            
            if self.state.global_step > (self.state.max_steps / 2):
                beta = self.beta * 0.25
            else:
                beta = self.beta * (1 - 0.75 * self.state.global_step / (self.state.max_steps / 2))


            per_token_loss = per_token_loss + beta * per_token_kl
            self._metrics[mode]["beta"].append(self.accelerator.gather_for_metrics(torch.tensor(beta, device=per_token_logps.device)).mean().item())

        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()

        is_clipped = (per_token_loss2 < per_token_loss1).float()
        clip_ratio = (is_clipped * completion_mask).sum() / completion_mask.sum()
        self._metrics[mode]["clip_ratio"].append(self.accelerator.gather_for_metrics(clip_ratio).mean().item())

        if self.use_omni_perception and self.omni_perception_config is not None:
            omni_perception_data = inputs.get("omni_perception_data", {})
            
            if omni_perception_data:
                try:
                    if self.omni_perception_config.version == OmniPerceptionVersion.V0:
                        masked_logps = omni_perception_data.get("masked_per_token_logps")
                        if masked_logps is not None:
                            omni_perception_loss, omni_perception_metrics = compute_omni_perception_loss_v0(
                                log_probs_full=per_token_logps,
                                log_probs_masked=masked_logps,
                                completion_mask=completion_mask,
                                kl_coef=self.omni_perception_config.kl_coef,
                                entropy_coef=self.omni_perception_config.entropy_coef,
                            )
                            loss = loss + omni_perception_loss
                            for key, value in omni_perception_metrics.items():
                                self._metrics[mode][key].append(value)

                    elif self.omni_perception_config.version == OmniPerceptionVersion.V1:
                        no_v_logps = omni_perception_data.get("no_v_per_token_logps")
                        no_a_logps = omni_perception_data.get("no_a_per_token_logps")
                        if no_v_logps is not None and no_a_logps is not None:
                            omni_perception_loss, omni_perception_metrics = compute_omni_perception_loss_v1(
                                log_probs_full=per_token_logps,
                                log_probs_no_v=no_v_logps,
                                log_probs_no_a=no_a_logps,
                                completion_mask=completion_mask,
                                kl_coef=self.omni_perception_config.kl_coef,
                                entropy_coef=self.omni_perception_config.entropy_coef,
                            )
                            loss = loss + omni_perception_loss
                            for key, value in omni_perception_metrics.items():
                                self._metrics[mode][key].append(value)

                    elif self.omni_perception_config.version == OmniPerceptionVersion.V2:
                        no_v_logps = omni_perception_data.get("no_v_per_token_logps")
                        no_a_logps = omni_perception_data.get("no_a_per_token_logps")
                        
                        sim_matrices = inputs.get("sim_matrices", {})
                        
                        if no_v_logps is not None and no_a_logps is not None:
                            if sim_matrices:
                                visual_token_mask = sim_matrices.get("visual_token_mask", 
                                    torch.ones_like(completion_mask))
                                audio_token_mask = sim_matrices.get("audio_token_mask",
                                    torch.ones_like(completion_mask))
                            else:
                                visual_token_mask = torch.ones_like(completion_mask)
                                audio_token_mask = torch.ones_like(completion_mask)
                            
                            omni_perception_loss, omni_perception_metrics = compute_omni_perception_loss_v2(
                                log_probs_full=per_token_logps,
                                log_probs_no_v=no_v_logps,
                                log_probs_no_a=no_a_logps,
                                completion_mask=completion_mask,
                                visual_token_mask=visual_token_mask,
                                audio_token_mask=audio_token_mask,
                                kl_coef=self.omni_perception_config.kl_coef,
                                entropy_coef=self.omni_perception_config.entropy_coef,
                            )
                            loss = loss + omni_perception_loss
                            for k, v in omni_perception_metrics.items():
                                self._metrics[mode][k].append(v)
                                
                except Exception as e:
                    import traceback
                    print(f"[Omni-Perception ERROR] Failed to compute Omni-Perception loss: {e}")
                    traceback.print_exc()
                    if os.getenv("OPPO_STRICT_OMNI") == "1":
                        raise

        if not torch.isfinite(loss.detach()).item():
            raise FloatingPointError(f"Non-finite GRPO loss at step {self.state.global_step}")
        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        mode = "eval" if self.control.should_evaluate else "train"
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}

        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}

        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics[mode].clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))

    def _get_train_sampler(self, train_dataset: Optional[Dataset] = None) -> Sampler:
        """Returns a sampler that ensures proper data sampling for GRPO training."""
        effective_batch_size = (
            self.args.per_device_train_batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )
        
        return RepeatRandomSampler(
            data_source=train_dataset if train_dataset is not None else self.train_dataset,
            mini_repeat_count=self.num_generations,
            batch_size=effective_batch_size // self.num_generations,
            repeat_count=self.num_iterations,
            seed=self.args.seed,
        )


    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        """Returns a sampler for evaluation."""
        return RepeatRandomSampler(
            data_source=eval_dataset,
            mini_repeat_count=self.num_generations,
            seed=self.args.seed,
        )
