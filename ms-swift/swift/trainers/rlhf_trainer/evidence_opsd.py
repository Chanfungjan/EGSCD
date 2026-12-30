"""Privileged evidence references and assistant prefills for supervised OPSD."""

import re


TRANSITION = 'Wait, let me re-examine the evidence and correct any omissions or inaccuracies.'
_LISTED_TRANSITION = (
    r'Wait, I missed the following cues\.\n(?=Video:|Audio:)'
    r'(?:Video:\n(?:- [^<>\r\n]+\n)+)?'
    r'(?:Audio:\n(?:- [^<>\r\n]+\n)+)?'
    r'\nLet me re-examine the evidence and correct any omissions or inaccuracies\.')
_REVIEWED_TRANSITION = (
    r'Wait, I missed or misinterpreted the following cues\.\n(?=Video:|Audio:|Text:)'
    r'(?:Video:\n(?:- [^<>\r\n]+\n)+)?'
    r'(?:Audio:\n(?:- [^<>\r\n]+\n)+)?'
    r'(?:Text:\n(?:- [^<>\r\n]+\n)+)?'
    r'\nLet me re-examine the evidence and reassess the emotional state\.')
_REVIEWED_NO_CUES = 'Wait, let me re-examine the evidence and reassess the emotional state.'
_TRANSITIONS = re.compile('|'.join((re.escape(TRANSITION), _LISTED_TRANSITION, _REVIEWED_TRANSITION,
                                    re.escape(_REVIEWED_NO_CUES))))
FULL_CUE_REVIEW = 'Wait, I may have missed or misinterpreted some of the following cues.'
_FULL_CUE_TRANSITION = (
    re.escape(FULL_CUE_REVIEW) + r'\n'
    r'Video:\n(?:- [^<>\r\n]+\n)+'
    r'Audio:\n(?:- [^<>\r\n]+\n)+'
    r'(?:Text:\n(?:- [^<>\r\n]+\n)+)?'
    r'\nLet me re-examine the evidence and reassess the emotional state\.')
_CUE_TRANSITIONS = re.compile(_TRANSITIONS.pattern + '|' + _FULL_CUE_TRANSITION)
STUDENT_PREFIX = '<think>'
CUE_PROMPT_MODES = ('evidence_cues', 'evidence_cues_natural', 'evidence_cues_revision', 'evidence_revision_only')
EVIDENCE_PROMPT_MODES = ('evidence_correction', 'evidence_reference', 'evidence_revision', *CUE_PROMPT_MODES)
REFERENCE_OUTPUT_INSTRUCTION = (
    'Describe the supported multimodal evidence directly in one <think>...</think> block, '
    'then give only emotion labels in <answer>...</answer>. Give the final evidence description once.')
DIRECT_OUTPUT_INSTRUCTION = (
    'Describe the supported multimodal evidence directly in one <think>...</think> block, '
    'then give only emotion labels in <answer>...</answer>. '
    'Give the final evidence description once; omit initial drafts, revision narratives, and "Wait" transitions.')


def student_prefix(mode):
    return '' if mode in CUE_PROMPT_MODES else STUDENT_PREFIX


def split_cue_solution(solution):
    """Separate draft and cue review from original labels, without a revised target."""
    match = re.fullmatch(r'(.+?)\n\n<answer>([^<>\r\n]+)</answer>', solution or '', re.DOTALL)
    if not match or not match[2].strip():
        raise ValueError('Cue OPSD requires a draft, cue review and reward labels.')
    context = match[1]
    transitions = list(_CUE_TRANSITIONS.finditer(context))
    if (len(transitions) != 1 or transitions[0].end() != len(context)
            or not context[:transitions[0].start()].endswith('\n\n')
            or not context[:transitions[0].start()].strip()
            or re.search(r'</?(?:think|answer)>|<\|im_(?:start|end)\|>|<(?:audio|video|image)>', context, re.I)):
        raise ValueError('Cue OPSD requires a single final Wait transition with no revision or output tags.')
    return context, match[2].strip()


def split_revision_only_solution(solution):
    """Extract a standalone revised description and reference labels, with no draft or Wait cues."""
    match = re.fullmatch(r'\s*<think>(.*?)</think>\s*<answer>([^<>\r\n]+)</answer>\s*', solution or '', re.DOTALL)
    if not match:
        raise ValueError('Revision-only OPSD requires <think>revised</think><answer>labels</answer>.')
    revised = match.group(1).strip()
    labels = match.group(2).strip()
    if not revised or not labels:
        raise ValueError('Revision-only OPSD requires nonempty revised description and reward labels.')
    if (_CUE_TRANSITIONS.search(revised)
            or re.search(r'</?(?:think|answer|reference_revision|video|audio|image)>|<\|im_(?:start|end)\|>',
                         revised, re.I)):
        raise ValueError('Revision-only OPSD must not contain Wait transitions or control/media tags.')
    return revised, labels


def _natural_cue_context(context):
    """Rephrase the validated final transition without touching the draft or cue lines."""
    match = _CUE_TRANSITIONS.search(context)
    draft, review = context[:match.start()], match[0]
    if review in (TRANSITION, _REVIEWED_NO_CUES):
        return draft + 'Based on the video, audio, and subtitles, how does the person feel?'
    lines = review.split('\n')
    lines[0] = 'The initial analysis may have missed or misinterpreted the following cues.'
    lines[-1] = 'Please take these cues into account when assessing how the person feels.'
    return draft + '\n'.join(lines)


def cue_teacher_context(solution, mode='evidence_cues'):
    """Render the privileged reference only in the teacher's user message."""
    reference = ''
    if mode == 'evidence_revision_only':
        revised, labels = split_revision_only_solution(solution)
        return (f'Reference emotion labels: {labels}\n'
                'Ground the interpretation of these labels in the video, audio, and subtitle evidence.\n\n'
                'Use the revised description below as a reference for the supported multimodal evidence. '
                'Verify its claims against the video, audio, and subtitle.\n'
                f'<reference_revision>\n{revised}\n</reference_revision>')
    if mode == 'evidence_cues_revision':
        draft, transition, revised, labels = _parse_trajectory(solution)
        context = f'{draft}\n\n{transition}'
        if re.search(r'</?(?:reference_revision|video|audio|image)>|<\|im_(?:start|end)\|>', solution, re.I):
            raise ValueError('Unexpected control or media tag in the cue reference.')
        reference = (
            'Use the revised description below as a reference for integrating the cues. '
            'Verify its claims against the video, audio, and subtitle.\n'
            f'<reference_revision>\n{revised}\n</reference_revision>\n\n')
    elif mode in ('evidence_cues', 'evidence_cues_natural'):
        context, labels = split_cue_solution(solution)
        if mode == 'evidence_cues_natural':
            context = _natural_cue_context(context)
    else:
        raise ValueError(f'Unsupported cue mode: {mode}')
    return (f'Reference emotion labels: {labels}\n'
            'Ground the interpretation of these labels in the video, audio, and subtitle evidence.\n\n'
            f'{reference}Preliminary analysis and cue review:\n{context}')


def _parse_trajectory(solution, allow_empty_answer=False):
    match = re.fullmatch(r'\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*', solution or '', re.DOTALL)
    thought = match.group(1) if match else ''
    transitions = list(_TRANSITIONS.finditer(thought))
    if len(transitions) != 1:
        raise ValueError('Evidence OPSD requires one initial -> Wait -> corrected evidence trajectory.')
    boundary = transitions[0]
    initial = thought[:boundary.start()].strip()
    corrected = thought[boundary.end():].strip()
    answer = match.group(2).strip()
    if not initial or not corrected or (not answer and not allow_empty_answer):
        raise ValueError('Evidence OPSD requires nonempty initial evidence, corrected reference, and GT labels.')
    if re.search(r'</?(?:think|answer)>', initial + corrected + answer, re.IGNORECASE):
        raise ValueError('Evidence OPSD reference contains nested output tags.')
    return initial, boundary.group(), corrected, answer


def split_evidence_solution(solution, *, allow_empty_answer=False):
    initial, _, corrected, answer = _parse_trajectory(solution, allow_empty_answer)
    return initial, corrected, answer


def teacher_reference(solution):
    _, corrected, answer = split_evidence_solution(solution)
    return (
        'Privileged reference information for this training question:\n'
        f'<corrected_reference_evidence>\n{corrected}\n</corrected_reference_evidence>\n'
        f'<ground_truth_emotion_labels>{answer}</ground_truth_emotion_labels>\n'
        'The corrected evidence is a reference description; the emotion labels are source ground truth. '
        'Use this reference to correct omissions or inaccuracies in the initial assistant draft below. '
        'Continue with the corrected evidence description, then close </think> and output '
        '<answer>...</answer> using EXACTLY the given ground-truth labels. '
        'Do not repeat the initial draft or the revision transition.')


def reviewed_teacher_system(system, solution):
    """Keep the original instruction and provide the reviewed target only to the teacher."""
    _, revised, labels = split_evidence_solution(solution)
    return (f'{system}\n\nPrivileged reference for this example:\n'
            f'<corrected_reference_evidence>\n{revised}\n</corrected_reference_evidence>\n'
            f'<reviewed_emotion_labels>{labels}</reviewed_emotion_labels>\n'
            'Continue from the cue review with the revised description. Close </think> and return the '
            'reviewed labels in <answer>...</answer>.')


def reference_teacher_context(solution):
    _, evidence, answer = split_evidence_solution(solution, allow_empty_answer=True)
    return (
        'Privileged reference information for this training question:\n\n'
        f'<reference_evidence>\n{evidence}\n</reference_evidence>\n\n'
        f'<ground_truth_emotion_labels>{answer}</ground_truth_emotion_labels>\n\n'
        'The evidence is a reference description; the emotion labels are source ground truth.\n\n'
        'Use this reference to describe the supported multimodal evidence directly in one '
        '<think>...</think> block, then output <answer>...</answer> using EXACTLY the given '
        'ground-truth labels.\nGive the final evidence description once.')


def teacher_prefix(solution, mode='evidence_correction'):
    if mode in CUE_PROMPT_MODES:
        return ''
    if mode == 'evidence_reference':
        return STUDENT_PREFIX
    initial, transition, _, _ = _parse_trajectory(solution)
    return f'{STUDENT_PREFIX}{initial}\n\n{transition}\n\n'


def evidence_reward_sample(solution, completion_text, *, allow_empty_answer=False, mode='evidence_correction'):
    if mode in ('evidence_cues', 'evidence_cues_natural'):
        _, answer = split_cue_solution(solution)
    elif mode == 'evidence_revision_only':
        _, answer = split_revision_only_solution(solution)
    else:
        _, _, answer = split_evidence_solution(solution, allow_empty_answer=allow_empty_answer)
    return {
        'messages': [{'role': 'assistant', 'content': student_prefix(mode) + completion_text}],
        'solution': f'<answer>{answer}</answer>',
        'task': 'think',
    }


def append_prompt_prefix(encoded, prefix_ids):
    """Extend an unfinished assistant prompt before padding or multimodal forward hooks."""
    encoded['input_ids'] = list(encoded['input_ids']) + list(prefix_ids)
    for name, fill in (('labels', -100), ('loss_scale', 0.), ('attention_mask', 1)):
        if name in encoded and encoded[name] is not None:
            encoded[name] = list(encoded[name]) + [fill] * len(prefix_ids)
    if 'token_type_ids' in encoded:
        encoded['token_type_ids'] = list(encoded['token_type_ids']) + [0] * len(prefix_ids)
    if 'length' in encoded:
        encoded['length'] = len(encoded['input_ids'])
    return encoded
