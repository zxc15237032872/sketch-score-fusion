"""Auditable removal of one joint-stage loss; no architecture or optimizer changes."""
import math

VARIANTS = {'no_text_ce': (0., .3), 'no_tag_bce': (1., 0.)}


def validate_request(args):
    name = args.visual_loss_ablation
    if not 1 <= int(getattr(args, 'epochs', 1)) <= 5:
        raise ValueError('The authorized loss-ablation budget is joint epochs1-5 only')
    if name not in VARIANTS or (args.lambda_text, args.lambda_tag) != VARIANTS[name]:
        raise ValueError('Loss ablation must remove exactly its named joint-stage loss')
    if (getattr(args, 'visual_ablation', None) or args.disable_language_feedback
            or args.disable_visual_bridge or args.score_gradient_mode != 'replay'
            or args.sgin_base_loss_weight != .2):
        raise ValueError('Loss ablation requires both original bridges, score replay and unchanged base loss')


def begin_audit(model, args):
    validate_request(args)
    if not model.freeze_sgin or not model.language_feedback or not model.soft_prompt_adapter.enabled:
        raise RuntimeError('Loss ablation requires frozen SGIN and two active bridges')
    expected = VARIANTS[args.visual_loss_ablation]
    if (model.loss_module.lambda_text, model.loss_module.lambda_tag) != expected:
        raise RuntimeError('Actual loss module differs from declared ablation')
    calls = {'A': 0, 'B': 0}
    model.feedback.register_forward_hook(lambda *unused: calls.__setitem__('A', calls['A'] + 1))
    model.soft_prompt_adapter.qformer.register_forward_hook(
        lambda *unused: calls.__setitem__('B', calls['B'] + 1))
    model._visual_loss_ablation_calls = calls
    return {'variant': args.visual_loss_ablation, 'lambda_text': expected[0], 'lambda_tag': expected[1],
            'scope': 'joint stage only; supervised visual epoch4 and all inherited Adam moments retained',
            'score_source': model.score_source, 'score_gradient_mode': args.score_gradient_mode,
            'classification_head': 'not frozen; zero-loss gradients can still yield Adam momentum/decay updates',
            'language_inputs': 'answer-free context; target sequences still computed to preserve replay/RNG',
            'epochs': []}


def update_audit(model, audit, epoch, metrics):
    values = {key: float(metrics[key]) for key in
              ('loss_text', 'loss_text_weighted', 'loss_tag_bce', 'loss_tag_bce_weighted')}
    if not all(math.isfinite(value) for value in values.values()):
        raise RuntimeError('Nonfinite loss-ablation evidence')
    for raw, weighted, coefficient in [('loss_text', 'loss_text_weighted', audit['lambda_text']),
                                        ('loss_tag_bce', 'loss_tag_bce_weighted', audit['lambda_tag'])]:
        if not math.isclose(values[weighted], coefficient * values[raw], rel_tol=1e-5, abs_tol=1e-7):
            raise RuntimeError('Actual weighted loss differs from declared coefficient: ' + weighted)
    calls = dict(model._visual_loss_ablation_calls)
    if not all(count > 0 for count in calls.values()):
        raise RuntimeError('Both bridges must execute in a loss-only ablation')
    row = {'epoch': int(epoch), 'forward_calls_cumulative': calls, **values, 'weighted_loss_verified': True}
    audit['epochs'].append(row)
    return row
