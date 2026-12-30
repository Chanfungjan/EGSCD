
import os
from copy import deepcopy

import torch
from accelerate.utils import gather_object

from swift.utils import JsonlWriter, get_logger

from .uopsd_judge import JudgeError, JudgeFilteredError, U2Judge


logger = get_logger()


class UOPSDTrainerMixin:

    def _prepare_uopsd(self):
        self.uopsd_enabled = getattr(self.args, 'uopsd_enabled', False)
        if not self.uopsd_enabled:
            return
        if (not self.use_ema_teacher or self.fixed_teacher or self.reason_first
                or self.reward_training_weight != 0 or self.reward_funcs or self.lmbda != 1.0):
            raise ValueError('U-OPSD requires EMA, lmbda=1, reason_first=false, and no ground-truth reward sources.')
        if self.use_liger_gkd_loss:
            raise ValueError('U-OPSD EMA currently requires use_liger_kernel=false for a consistent teacher head.')
        self.uopsd_num_candidates = self.args.uopsd_num_candidates
        if self.uopsd_num_candidates < 2:
            raise ValueError('U-OPSD needs at least two candidates to select distinct best and worst responses.')
        self.uopsd_judge = U2Judge(
            votes=self.args.uopsd_judge_votes,
            timeout=float(os.environ.get('U2_TIMEOUT', '60')),
            max_retries=int(os.environ.get('U2_MAX_RETRIES', '2')),
            diagnostics_path=os.environ.get('U2_DIAGNOSTICS_PATH')
            or os.path.join(self.args.output_dir, 'u2_judge_diagnostics.jsonl'))
        self.uopsd_jsonl_writer = JsonlWriter(os.path.join(self.args.output_dir, 'uopsd_votes.jsonl'))
        self.uopsd_candidates_writer = JsonlWriter(os.path.join(self.args.output_dir, 'uopsd_candidates.jsonl'))

    def _build_uopsd_student_sample(self, sample):
        allowed = ('messages', 'query', 'problem', 'videos', 'audios', 'images', 'video_id', 'sample_id', 'id')
        result = {key: deepcopy(sample[key]) for key in allowed if key in sample}
        result['messages'] = [
            message for message in self._get_base_messages(result) if message.get('role') in ('system', 'user')
        ]
        if not any(message.get('role') == 'user' for message in result['messages']):
            raise ValueError('U-OPSD requires a user question without a reference assistant response.')
        return result

    def _build_uopsd_teacher_sample(self, student_sample, reference_text):
        result = deepcopy(student_sample)
        control = (
            'Below is a reference answer for this task, selected from student responses by a text-only judge. '
            'It is a pseudo-label, not a verified ground-truth annotation.\n'
            f'<reference_answer>\n{reference_text}\n</reference_answer>\n'
            'Use the reference thinking and answer as privileged guidance when solving the original task. '
            'Keep your thinking consistent with your final emotion labels. Preserve the required '
            '<think>...</think><answer>...</answer> format; the answer must contain only emotion labels.')
        result['messages'] = self._append_to_last_user_message(result['messages'], control)
        result['solution'] = reference_text
        return result

    def _prepare_uopsd_rollouts(self, model, inputs, log_completions=True):
        student_prompts = [self._build_uopsd_student_sample(sample) for sample in inputs]
        candidate_batches = []
        prompt_texts = None
        for candidate_index in range(self.uopsd_num_candidates):
            generated, prompt_texts, _ = self._run_rollout_generation(
                model, student_prompts, self.generation_config)
            if len(generated) != len(inputs):
                raise ValueError('U-OPSD rollout returned a different number of responses than questions.')
            candidate_batches.append(generated)
            if getattr(self.accelerator, 'is_main_process', False):
                logger.info('U-OPSD rollout %s/%s complete for %s question(s).',
                            candidate_index + 1, self.uopsd_num_candidates, len(inputs))
        self._record_cuda_memory('after_rollout')

        candidate_records = [{
            'step': self.state.global_step,
            'rank': self.accelerator.process_index,
            'video_id': self._extract_video_id_for_logging(student_prompts[index]),
            'completions': [self._extract_completion_text(batch[index]) for batch in candidate_batches],
        } for index in range(len(inputs))]
        writer = getattr(self, 'uopsd_candidates_writer', None)
        if writer is not None:
            writer.append(candidate_records, gather_obj=True)

        selections = []
        error = None
        for index in range(len(inputs)):
            completions = [self._extract_completion_text(batch[index]) for batch in candidate_batches]
            try:
                selections.append(self.uopsd_judge.rank_candidates(completions))
            except JudgeFilteredError:
                selections.append(None)
            except Exception as exc:
                error = f'JudgeError: {exc}' if isinstance(exc, JudgeError) else type(exc).__name__
                break
        local_valid = sum(selection is not None for selection in selections)
        statuses = gather_object([{'error': error, 'accepted': local_valid, 'total': len(inputs)}])
        failures = [status['error'] for status in statuses if status['error']]
        if failures:
            raise RuntimeError(f'U-OPSD text judging failed on at least one rank ({failures[0]}). '
                               'No pseudo-reference or optimizer update was accepted.') from None
        global_valid = sum(status['accepted'] for status in statuses)
        global_total = sum(status['total'] for status in statuses)
        if global_valid == 0:
            raise RuntimeError('U-OPSD: all questions were rejected by the U2 content filter; '
                               'no pseudo-reference or optimizer update was accepted.')
        batch_scale = len(statuses) * local_valid / global_valid

        teacher_prompts = []
        vote_records = []
        lengths = []
        mode = 'train' if self.model.training else 'eval'
        self._metrics[mode]['uopsd/filtered_fraction'].append(1.0 - global_valid / global_total)
        for index, selection in enumerate(selections):
            if selection is None:
                teacher = deepcopy(student_prompts[index])
                teacher['_uopsd_sample_weight'] = 0.0
                teacher['_uopsd_batch_scale'] = batch_scale
                teacher_prompts.append(teacher)
                vote_records.append({
                    'step': self.state.global_step,
                    'rank': self.accelerator.process_index,
                    'video_id': self._extract_video_id_for_logging(student_prompts[index]),
                    'selection': None, 'pseudo_reference': None,
                    'filtered': True, 'skip_reason': 'u2_content_filter',
                    'negative_preference_loss': False,
                })
                continue
            best = selection.candidates[selection.best_index]
            teacher = self._build_uopsd_teacher_sample(student_prompts[index], best.reference_text)
            teacher['_uopsd_sample_weight'] = 1.0
            teacher['_uopsd_batch_scale'] = batch_scale
            teacher_prompts.append(teacher)
            vote_records.append({
                'step': self.state.global_step,
                'rank': self.accelerator.process_index,
                'video_id': self._extract_video_id_for_logging(student_prompts[index]),
                'selection': selection.to_dict(),
                'pseudo_reference': best.reference_text,
                'filtered': False,
                'negative_preference_loss': False,
            })
            self._metrics[mode]['uopsd/best_vote_fraction'].append(
                selection.best_votes[selection.best_index] / self.args.uopsd_judge_votes)
            self._metrics[mode]['uopsd/worst_vote_fraction'].append(
                selection.worst_votes[selection.worst_index] / self.args.uopsd_judge_votes)
        self.uopsd_jsonl_writer.append(vote_records, gather_obj=True)

        teacher_prompt_texts = self._messages_to_prompt_texts(teacher_prompts)
        for candidate_index, generated in enumerate(candidate_batches):
            completion_texts = [self._extract_completion_text(sample) for sample in generated]
            completion_lengths = [self._extract_completion_length(sample) for sample in generated]
            lengths.extend(completion_lengths)
            if log_completions and self.log_completions:
                records = self._build_logging_records(
                    teacher_prompts, prompt_texts, completion_texts, teacher_prompt_texts,
                    [], [], completion_lengths, [])
                for index, record in enumerate(records):
                    record['label'] = ''
                    record['candidate_index'] = candidate_index
                    selection = selections[index]
                    record['best_index'] = selection.best_index if selection else None
                    record['worst_index'] = selection.worst_index if selection else None
                    record['filtered'] = selection is None
                    record['reference_source'] = 'student_rollout_u2_vote' if selection else 'u2_content_filter'
                self._logs['records'].extend(records)
        self._metrics[mode]['uopsd/candidates_per_question'].append(float(self.uopsd_num_candidates))
        if lengths:
            self._metrics[mode]['completions/mean_length'].append(sum(lengths) / len(lengths))
        return candidate_batches, teacher_prompts

    def _iter_uopsd_encoded_batches(self, candidate_batches, teacher_prompts):
        for student_batch in candidate_batches:
            teacher_batch = [
                self._finalize_generated_sample(
                    prompt, student.get('response_token_ids'), self._extract_completion_text(student))
                for prompt, student in zip(teacher_prompts, student_batch)
            ]
            encoded = self._encode_opsd_pair_batch(student_batch, teacher_batch)
            weights = [prompt.get('_uopsd_sample_weight', 1.0) for prompt in teacher_prompts]
            if any(weight == 0 for weight in weights):
                encoded['_uopsd_sample_weights'] = torch.tensor(weights, device=self.accelerator.device)
            encoded['_uopsd_loss_scale'] = teacher_prompts[0].get('_uopsd_batch_scale', 1.0) / len(candidate_batches)
            yield encoded

    def _uopsd_training_step(self, model, inputs, num_items_in_batch=None):
        candidates, teacher_prompts = self._prepare_uopsd_rollouts(model, inputs)
        if getattr(self, 'is_deepspeed_enabled', False):
            return self._uopsd_deepspeed_training_step(model, candidates, teacher_prompts)
        total_loss = None
        for encoded in self._iter_uopsd_encoded_batches(candidates, teacher_prompts):
            with self.maybe_activation_offload_context:
                loss = super().training_step(model, encoded, num_items_in_batch)
            total_loss = loss if total_loss is None else total_loss + loss
            del encoded
        self._record_cuda_memory('step_end', include_peak=True)
        return total_loss

    def _uopsd_deepspeed_training_step(self, model, candidates, teacher_prompts):
        previous_override = model._is_gradient_accumulation_boundary
        outer_boundary = getattr(self.accelerator, 'sync_gradients', model.is_gradient_accumulation_boundary())
        total_loss = None
        model.train()
        try:
            for index, encoded in enumerate(self._iter_uopsd_encoded_batches(candidates, teacher_prompts)):
                model.set_gradient_accumulation_boundary(outer_boundary and index == len(candidates) - 1)
                with self.maybe_activation_offload_context, self.compute_loss_context_manager():
                    loss = self.compute_loss(model, encoded) / self.args.gradient_accumulation_steps
                model.backward(loss, scale_wrt_gas=False)
                detached = loss.detach()
                total_loss = detached if total_loss is None else total_loss + detached
                del encoded, loss
            model.step()
        finally:
            model.set_gradient_accumulation_boundary(previous_override)
        self._record_cuda_memory('step_end', include_peak=True)
        return total_loss

    def _uopsd_prediction_loss(self, model, inputs):
        candidates, teacher_prompts = self._prepare_uopsd_rollouts(model, inputs, log_completions=False)
        total_loss = None
        for encoded in self._iter_uopsd_encoded_batches(candidates, teacher_prompts):
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, encoded)
            total_loss = loss if total_loss is None else total_loss + loss
        return total_loss
