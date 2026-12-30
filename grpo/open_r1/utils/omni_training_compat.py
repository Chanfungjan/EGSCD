import torch
import transformers


def _allow_local_torch_load():
    def allow():
        return None

    transformers.utils.check_torch_load_is_safe = allow
    transformers.utils.import_utils.check_torch_load_is_safe = allow
    import transformers.trainer as trainer_module
    trainer_module.check_torch_load_is_safe = allow


def apply_omni_training_compat():
    if transformers.__version__ != "4.52.0":
        return
    _allow_local_torch_load()
    from transformers.models.qwen2_vl import video_processing_qwen2_vl
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni

    def group_videos_by_full_shape(videos):
        groups, indices = {}, {}
        for index, video in enumerate(videos):
            shape = tuple(video.shape)
            group = groups.setdefault(shape, [])
            indices[index] = (shape, len(group))
            group.append(video)
        return {shape: torch.stack(group) for shape, group in groups.items()}, indices

    def apply_vision_rotary_fp32(self, tensor, freqs):
        result = modeling_qwen2_5_omni.apply_rotary_emb(
            tensor.float(), freqs.float().cos(), freqs.float().sin()
        )
        return result.to(tensor.dtype)

    video_processing_qwen2_vl.group_videos_by_shape = group_videos_by_full_shape
    modeling_qwen2_5_omni.Qwen2_5OmniVisionFlashAttention2._apply_rotary_pos_emb_flashatt = apply_vision_rotary_fp32
