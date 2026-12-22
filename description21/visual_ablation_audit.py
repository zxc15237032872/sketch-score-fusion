"""Execution and immutable disabled-module witnesses for the visual4 ablations."""
from feedback_diagnostics import module_state_digest
from visual_to_qwen import VISUAL_ABLATIONS


def begin_audit(model, variant):
    no_a, no_b = VISUAL_ABLATIONS[variant]
    if (not model.freeze_sgin or model.language_feedback != (not no_a)
            or model.soft_prompt_adapter.enabled != (not no_b)):
        raise RuntimeError('Wrong frozen SGIN or A/B execution flags')
    calls = {'A': 0, 'B': 0}
    model.feedback.register_forward_hook(lambda *args: calls.__setitem__('A', calls['A'] + 1))
    model.soft_prompt_adapter.qformer.register_forward_hook(
        lambda *args: calls.__setitem__('B', calls['B'] + 1))
    model._visual_ablation_calls = calls
    modules = {'A': model.feedback, 'B': model.soft_prompt_adapter}
    return {'variant': variant, 'language_feedback_enabled': not no_a,
            'visual_bridge_enabled': not no_b, 'score_source': model.score_source,
            'initial_bridge_sha256': {k: module_state_digest(v) for k, v in modules.items()},
            'disabled': [k for k, flag in [('A', no_a), ('B', no_b)] if flag],
            'disabled_B_prefix': 'zero-valued placeholders, same sequence length', 'epochs': []}


def update_audit(model, audit, epoch):
    modules = {'A': model.feedback, 'B': model.soft_prompt_adapter}
    calls = dict(model._visual_ablation_calls)
    hashes = {k: module_state_digest(v) for k, v in modules.items()}
    for k in audit['disabled']:
        if calls[k] or hashes[k] != audit['initial_bridge_sha256'][k]:
            raise RuntimeError('Disabled bridge executed or its weights changed: ' + k)
    for k in modules.keys() - set(audit['disabled']):
        if not calls[k]:
            raise RuntimeError('Enabled bridge never executed: ' + k)
    audit['epochs'].append({'epoch': epoch, 'forward_calls_cumulative': calls,
                            'bridge_sha256': hashes, 'disabled_unchanged': True})
    return audit['epochs'][-1]
