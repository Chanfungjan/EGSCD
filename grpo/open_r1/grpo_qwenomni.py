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

import logging
import os
import re
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
import pathlib


from PIL import Image
from torch.utils.data import Dataset

from math_verify import parse, verify
from open_r1.trainer import VLMGRPOTrainer, GRPOConfig
from open_r1.vlm_modules import *
from trl import ModelConfig, ScriptArguments, TrlParser, get_peft_config
from transformers import TrainingArguments
import yaml
import json
import random
import math

import whisper
import librosa
from decord import VideoReader, cpu, AudioReader
import numpy as np

import torch
from typing import Tuple
import copy
from qwen_omni_utils import process_mm_info
import av

from open_r1.prompts import AFFECT_SYSTEM_PROMPT
from open_r1.utils.omni_training_compat import apply_omni_training_compat
from open_r1.utils.local_training_progress import LocalTrainingProgressCallback
from open_r1.utils.checkpoint_memory import apply_serial_zero_checkpoint

apply_omni_training_compat()
apply_serial_zero_checkpoint()

def check_if_video_has_audio(video_path):
    try:
        container = av.open(video_path)
        audio_streams = [stream for stream in container.streams if stream.type == "audio"]
        if not audio_streams:
            return False
        return True
    except:
        return False


logger = logging.getLogger(__name__)


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """

    reference_model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Fixed KL reference model; defaults to the policy initialization."},
    )
    reward_funcs: list[str] = field(
        default_factory=lambda: [
            "affect_reward.emotion_wheel_reward",
            "affect_reward.format_reward",
            "affect_reward.rubric_perc_reward_with_matrices",
            "affect_reward.rubric_coh_reward",
        ],
        metadata={"help": "Reward functions for GRPO."},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image (for QwenVL)"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image (for QwenVL)"},
    )
    max_anyres_num: Optional[int] = field(
        default=12,
        metadata={"help": "Maximum number of anyres blocks for the image (for InternVL)"},
    )
    image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory of the image"},
    )
    use_audio_in_video: Optional[bool] = field(
        default=False,
        metadata={"help": "Maximum number of anyres blocks for the image (for InternVL)"},
    )
    omni_perception_enabled: bool = field(
        default=False,
        metadata={"help": "Enable Omni-Perception Loss."},
    )
    omni_perception_version: str = field(
        default="v2",
        metadata={"help": "Omni-Perception version selected by the launcher: v0, v1, or v2."},
    )
    omni_perception_mask_ratio: float = field(
        default=0.6,
        metadata={"help": "Masking ratio for counterfactual modality inputs."},
    )
    omni_perception_kl_coef: float = field(
        default=0.001,
        metadata={"help": "Weight of Omni-Perception Loss."},
    )
    omni_perception_entropy_coef: float = field(
        default=0.0002,
        metadata={"help": "Entropy regularization coefficient for masked passes."},
    )
    omni_perception_use_noise: bool = field(
        default=False,
        metadata={"help": "Use noise instead of zeros for modality masking."},
    )
    omni_perception_routing_threshold: float = field(
        default=0.5,
        metadata={"help": "Routing threshold for V2 modality assignment"},
    )
    save_final_model: bool = field(default=True)
@dataclass
class GRPOModelConfig(ModelConfig):
    freeze_vision_modules: bool = False


class LazySupervisedDataset(Dataset):

    TYPE_TEMPLATE = {
        "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
        "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
        "OCR": " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
        "free-form": " Please provide your text answer within the <answer> </answer> tags.",
        "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
        "emer_ov": " Please provide the words to describe emotions within the  <answer> </answer> tags.",
        "emer_ov_mc": " Please provide only the single or multiple option letter (e.g., A for single option or A,E for multi option, etc.) within the <answer> </answer> tags.",
        "judge": " Please answer Yes or No within the <answer> </answer> tags.",


    }

    def __init__(self, data_path: str, script_args: GRPOScriptArguments, question_template: str):
        super(LazySupervisedDataset, self).__init__()
        self.script_args = script_args
        self.list_data_dict = []
        self.question_template = question_template
        self.use_audio_in_video = script_args.use_audio_in_video

        if data_path.endswith(".yaml"):
            with open(data_path, "r") as file:
                yaml_data = yaml.safe_load(file)
                datasets = yaml_data.get("datasets")

                config_dir = os.path.dirname(os.path.abspath(data_path))
                for data in datasets:
                    json_path = os.path.expanduser(os.path.expandvars(data.get("json_path", "")))
                    if not json_path:
                        raise ValueError(f"Missing json_path in dataset config: {data_path}")
                    if not os.path.isabs(json_path):
                        json_path = os.path.join(config_dir, json_path)
                    sampling_strategy = data.get("sampling_strategy", "all")
                    sampling_number = None

                    if json_path.endswith(".jsonl"):
                        cur_data_dict = []
                        with open(json_path, "r") as json_file:
                            for line in json_file:
                                cur_data_dict.append(json.loads(line.strip()))
                    elif json_path.endswith(".json"):
                        with open(json_path, "r") as json_file:
                            cur_data_dict = json.load(json_file)
                    else:
                        raise ValueError(f"Unsupported file type: {json_path}")

                    if ":" in sampling_strategy:
                        sampling_strategy, sampling_number = sampling_strategy.split(":")
                        if "%" in sampling_number:
                            sampling_number = math.ceil(int(sampling_number.split("%")[0]) * len(cur_data_dict) / 100)
                        else:
                            sampling_number = int(sampling_number)

    

                    if sampling_strategy == "first" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[:sampling_number]
                    elif sampling_strategy == "end" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[-sampling_number:]
                    elif sampling_strategy == "random" and sampling_number is not None:
                        random.shuffle(cur_data_dict)
                        cur_data_dict = cur_data_dict[:sampling_number]

                    if data.get("data_root", None):
                        for each in cur_data_dict:
                            if "path" in each:
                                if isinstance(each["path"], str):
                                    each["path"] = os.path.join(data["data_root"], each["path"])
                                elif isinstance(each["path"], dict):
                                    for k in each["path"].keys():
                                        each["path"][k] = os.path.join(data["data_root"], each["path"][k])
                    print(f"Loaded {len(cur_data_dict)} samples from {json_path}")
                    self.list_data_dict.extend(cur_data_dict)
        else:
            if data_path.endswith(".jsonl"):
                cur_data_dict = []
                with open(data_path, "r") as json_file:
                    for line in json_file:
                        cur_data_dict.append(json.loads(line.strip()))
            elif data_path.endswith(".json"):
                with open(data_path, "r") as json_file:
                    cur_data_dict = json.load(json_file)
            self.list_data_dict = cur_data_dict

        self.mel_size = 128
        self.frames_upbound = 16

    def __len__(self):
        return len(self.list_data_dict)


  

    def _make_conversation_image_and_video(self, example, use_audio_in_video=False):
        if "problem" not in example or not example["problem"]:
            example["problem"] = (
                "As an expert in the field of emotions, please focus on the facial expressions, body movements, tone, "
                "subtitle content, etc., in the video to discern clues related to the emotions of the individual. "
                "Please provide a detailed description and ultimately predict the emotional state of the individual in the video."
            )
        if "problem_type" not in example:
            example["problem_type"] = "emer_ov"
        if "data_type" not in example:
            example["data_type"] = "video"

        if example["problem_type"] == "multiple choice" or example["problem_type"] == "emer_ov_mc":
            question = example["problem"] + " Options:\n"
            for op in example.get("options", []):
                question += op + "\n"
        else:
            question = example["problem"]

        subtitle = example.get("subtitle")
        subtitle_prompt = ""
        if isinstance(subtitle, str) and subtitle.strip():
            subtitle_prompt = f"\nThe subtitle of this video is: <Subtitle>{subtitle.strip()}</Subtitle>."

        text_prompt = f"{subtitle_prompt}\n{question}\n" + self.TYPE_TEMPLATE[example["problem_type"]]

        if use_audio_in_video:
            if isinstance(example["path"], str):
                has_separate_audio = "audio_path" in example and example["audio_path"]
                if has_separate_audio:
                    audio_source = example["audio_path"]
                    msg = [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": example["data_type"],
                                    example["data_type"]: example["path"],
                                },
                                {"type": "audio", "audio": audio_source},
                                {
                                    "type": "text",
                                    "text": f"Here is a {example['data_type']}, with the audio from the video.\n" + text_prompt,
                                },
                            ],
                        }
                    ]
                else:
                    video_audio_avaliable = (
                        check_if_video_has_audio(example["path"]) and example["data_type"] == "video"
                    )
                    if video_audio_avaliable:
                        msg = [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": example["data_type"],
                                        example["data_type"]: example["path"],
                                    },
                                    {"type": "audio", "audio": example["path"]},
                                    {
                                        "type": "text",
                                        "text": f"Here is a {example['data_type']}, with the audio from the video.\n" + text_prompt,
                                    },
                                ],
                            }
                        ]
                    else:
                        msg = [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": example["data_type"],
                                        example["data_type"]: example["path"],
                                    },
                                    {
                                        "type": "text",
                                        "text": f"Here is the {example['data_type']}, and there is no audio information, you don't need to process the audio.\n"
                                        + text_prompt,
                                    },
                                ],
                            }
                        ]
            else:
                msg = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": example["path"]["image"]},
                            {"type": "audio", "audio": example["path"]["audio"]},
                            {
                                "type": "text",
                                "text": f"Here is the image, with the corresponding audio.\n" + text_prompt,
                            },
                        ],
                    }
                ]
        else:
            msg = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": example["data_type"],
                            example["data_type"]: example["path"],
                        },
                        {"type": "text", "text": text_prompt},
                    ],
                }
            ]

        msg.insert(
            0,
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": AFFECT_SYSTEM_PROMPT,
                    }
                ],
            },
        )

        system_file = os.getenv('OPPO_STUDENT_SYSTEM_FILE')
        if system_file:
            from pathlib import Path
            msg[0]['content'][0]['text'] = Path(system_file).read_text()
            query = example['opsd_student_query']
            for item in msg[1]['content']:
                if item['type'] == 'text':
                    item['text'] = query

        return msg

    def __getitem__(self, i):
        num_base_retries = 3
        import traceback

        try:
            return self._get_item(i)
        except Exception as e:
            print(i)
            traceback.print_exc()


        for attempt_idx in range(num_base_retries):
            try:
                sample_idx = random.choice(range(len(self)))
                sample = self._get_item(sample_idx)
                return sample
            except Exception as e:
                traceback.print_exc()
                print(f'[try other #{attempt_idx}] Failed to fetch sample {sample_idx}. Exception:', e)
                pass

        
        

    def _get_item(self, i):
        source = self.list_data_dict[i]


        if "path" in source:
            conversation = self._make_conversation_image_and_video(source, use_audio_in_video=self.use_audio_in_video)
            problem_type = source.get("problem_type", "emer_ov")
            audios, images, videos = process_mm_info(conversation, use_audio_in_video=False)

        openset = source.get("openset")
        solution = source.get("solution")

        return {
            "images": images,
            "audios": audios,
            "videos": videos,
            "conversation": conversation,
            "prompt": conversation,
            "openset": openset,
            "solution": solution,
            "problem_type": problem_type,
            "use_audio_in_video": False,
            "path": source.get("path"),
            "extracted_clues": source.get("extracted_clues"),
        }


def get_vlm_module(model_name_or_path):
    return QwenOmniModule

def main(script_args, training_args, model_args):
    training_args.logging_nan_inf_filter = False
    try:
        seed = training_args.data_seed if getattr(training_args, "data_seed", None) is not None else training_args.seed
        random.seed(seed)
    except Exception:
        pass
    vlm_module_cls = get_vlm_module(model_args.model_name_or_path)
    print("using vlm module:", vlm_module_cls.__name__)

    reward_funcs = []
    reward_weights = []
    raw_weights = training_args.reward_weights if training_args.reward_weights else [1.0] * len(script_args.reward_funcs)
    
    for i, func_name in enumerate(script_args.reward_funcs):
        weight = raw_weights[i] if i < len(raw_weights) else 1.0
        
        if "." in func_name:
            import importlib
            module_name, function_name = func_name.rsplit(".", 1)
            try:
                module = importlib.import_module(module_name)
                reward_func = getattr(module, function_name)
                reward_funcs.append(reward_func)
                reward_weights.append(weight)
                print(f"[GRPO] Successfully loaded custom reward function: {func_name}")
            except Exception as e:
                raise ValueError(f"Failed to load reward function '{func_name}': {e}")
        else:
             raise ValueError(f"Reward function '{func_name}' not found in registry or as a module path.")
    
    training_args.reward_weights = reward_weights
    
    omni_perception_config = {
        "enabled": script_args.omni_perception_enabled,
        "version": script_args.omni_perception_version,
        "mask_ratio": script_args.omni_perception_mask_ratio,
        "use_noise": script_args.omni_perception_use_noise,
        "kl_coef": script_args.omni_perception_kl_coef,
        "entropy_coef": script_args.omni_perception_entropy_coef,
        "routing_threshold": script_args.omni_perception_routing_threshold,
    }
    training_args.omni_perception_config = omni_perception_config
    
    print(f"[GRPO] reward_funcs: {script_args.reward_funcs}")
    print(f"[GRPO] Loaded reward_funcs: {reward_funcs}, weights: {reward_weights}")
    print(f"[GRPO] Omni-Perception config: {omni_perception_config}")
    
    try:
        import affect_r1.affect_reward as affect_reward
        affect_reward.set_score_threshold(script_args.omni_perception_routing_threshold)
    except ImportError:
        print("[GRPO] Warning: Could not import affect_reward to set score threshold")

    dataset = LazySupervisedDataset(script_args.dataset_name, script_args, question_template=vlm_module_cls.get_question_template(task_type="rec"))


    progress_callback = LocalTrainingProgressCallback()
    trainer = VLMGRPOTrainer(
        model=model_args.model_name_or_path,
        reference_model_name_or_path=script_args.reference_model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        vlm_module=vlm_module_cls(),
        train_dataset=dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        freeze_vision_modules=model_args.freeze_vision_modules,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        max_anyres_num=script_args.max_anyres_num,
        torch_dtype=model_args.torch_dtype,
        callbacks=[progress_callback],
    )

    if training_args.resume_from_checkpoint:
        train_result = trainer.train(resume_from_checkpoint=training_args.resume_from_checkpoint)
    elif list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        train_result = trainer.train(resume_from_checkpoint=True)
    else:
        train_result = trainer.train()

    metrics = train_result.metrics
    metrics["train_samples"] = len(dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()
    if script_args.save_final_model:
        trainer.save_model(training_args.output_dir)
    progress_callback.write(training_args, trainer.state, "completed", metrics)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, GRPOModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
