"""Explicit visual-warmup -> joint-language stage migration, never a full resume."""
import copy
import hashlib
import json
from pathlib import Path

import torch

from visual_warmup import TRANSFER_PARTS, tag_query, tensor_digest
from visual_warmup_resume import load_bundle

VISUAL_ABLATIONS = {'no_A': (True, False), 'no_B': (False, True), 'no_AB': (True, True)}


def validate_joint_stage_request(args):
    """Fresh transfer is one round; full joint continuation is bounded at ten."""
    target = int(args.epochs)
    resumed = bool(args.resume_checkpoint)
    valid_target = (2 <= target <= 10) if resumed else target == 1
    variant = getattr(args, 'visual_ablation', None)
    expected = VISUAL_ABLATIONS.get(variant) if variant else (False, False)
    if expected is None or expected != (bool(args.disable_language_feedback), bool(args.disable_visual_bridge)):
        raise ValueError('Visual ablation name must exactly match the explicitly disabled A/B paths')
    if getattr(args, 'visual_loss_ablation', None):
        from visual_loss_ablation import validate_request
        validate_request(args)
    if (not valid_target or args.eval_checkpoint or args.scoring_model != 'sgin'
            or not args.freeze_sgin or args.interaction_mode != 'qformer'
            or args.lambda_semantic_tag or args.attribute_gated_feedback or args.sgin_graph_only
            or args.max_train_steps or args.max_val_batches or args.small):
        raise ValueError('Visual-to-Qwen requires frozen SGIN, explicit bridge protocol; fresh1 or full joint resume through10')


def inherit_transfer_report(checkpoint):
    path = Path(checkpoint).resolve()
    record = json.loads((path.parent / 'visual_stage_transfer.json').read_text())
    if record['parent_visual_epoch'] != 4 or not record['query_embeddings_equal']:
        raise ValueError('Joint checkpoint is not the authorized visual epoch4 transfer')
    return {**record, 'stage_entry_migration_inherited': True,
            'joint_resume_checkpoint': str(path),
            'resume_policy': 'full joint model/LoRA/Adam/scheduler/RNG/loader; no fresh visual retransfer'}


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def parent_bundle(path, args=None, train_keys=None, val_keys=None):
    bundle = load_bundle(path)
    if bundle['epoch'] != 4:
        raise ValueError('This authorized transfer requires the archived visual epoch4')
    if args is not None:
        split = json.loads((bundle['root'] / 'split_manifest.json').read_text())
        for name, key in [('all_csv', 'all_csv_sha256'), ('per_defect_csv', 'tag_csv_sha256')]:
            if file_sha(getattr(args, name)) != split[key]:
                raise ValueError('Visual parent data changed: ' + name)
        if train_keys is not None and set(split['train_images']) != set(train_keys):
            raise ValueError('Visual parent train split changed')
        if val_keys is not None and set(split['val_images']) != set(val_keys):
            raise ValueError('Visual parent validation split changed')
        if args.fold != 0 or args.seed != 42:
            raise ValueError('Transfer requires Fold0/seed42')
    return bundle


def load_sgin_parent(sgin, path):
    bundle = parent_bundle(path)
    state = {k[len('sgin.'):]: v for k, v in bundle['model']['model_state'].items()
             if k.startswith('sgin.')}
    sgin.load_state_dict(state, strict=True)
    return sgin


def transfer_visual(model, path, tokenizer):
    bundle = parent_bundle(path)
    saved = bundle['model']['model_state']
    current = model.state_dict()
    transferred = []
    for part in TRANSFER_PARTS:
        keys = {k for k in saved if k == part or k.startswith(part + '.')}
        expected = {k for k in current if k == part or k.startswith(part + '.')}
        if not keys or keys != expected:
            raise ValueError('Visual module key mismatch: ' + part)
        for key in sorted(keys):
            if saved[key].shape != current[key].shape:
                raise ValueError('Visual module shape mismatch: ' + key)
            current[key] = saved[key]
            transferred.append(key)
    # The initialization reference must be the selected epoch4, not the old expert.
    for name, value in model.sgin.state_dict().items():
        current['initial_sgin.' + name] = saved['sgin.' + name]
    model.load_state_dict(current, strict=True)
    catalog = [tuple(x) for x in bundle['model']['catalog']]
    encoded = tokenizer([tag_query(*pair) for pair in catalog], padding=True, return_tensors='pt')
    mask = encoded['attention_mask']
    embedding = model.vlm_model.get_input_embeddings()
    with torch.no_grad():
        actual = embedding(encoded['input_ids'].to(embedding.weight.device)).float().cpu()
    if not torch.equal(mask, saved['query_attention_mask']) or not torch.equal(actual, saved['query_embeddings']):
        raise ValueError('Qwen fixed query tokens/word vectors differ from visual warmup')
    # A bridge starts at an exact zero residual, preserving the parent score function.
    projection = model.feedback.output_projection
    if torch.count_nonzero(projection.weight) or torch.count_nonzero(projection.bias):
        raise ValueError('New language feedback must initialize with zero projection')
    model.visual_stage_transfer = {
        'parent_checkpoint': str(bundle['checkpoint']), 'parent_visual_epoch': 4,
        'parent_global_step': 268, 'joint_stage_epoch_start': 1,
        'equivalent_cumulative_epoch_after_one_round': 5,
        'parent_weight_sha256': file_sha(bundle['checkpoint'] / 'sgin_tag_warmup.pt'),
        'transferred_modules': list(TRANSFER_PARTS), 'transferred_tensors': len(transferred),
        'static_query_sha256': tensor_digest(actual), 'query_embeddings_equal': True,
        'initial_sgin_reference': 'selected_visual_epoch4', 'zero_feedback_projection': True,
        'new_modules': ['A_bridge', 'B_bridge', 'Qwen_LoRA'],
        'rng_policy': 'new_joint_stage_seed42; not a continuous visual RNG resume',
        'scheduler_policy': 'new constant 67-step joint stage; warmup0',
        'parent_visual_metrics': bundle['model']['metrics'],
        'sgin_frozen': True, 'selection_rule': 'Val_Avg_Attr_QWK + Val_Image_Total_SROCC'}
    if getattr(model, 'visual_ablation', None):
        model.visual_stage_transfer.update(visual_ablation=model.visual_ablation,
            language_feedback_enabled=model.language_feedback,
            visual_bridge_enabled=model.soft_prompt_adapter.enabled,
            disabled_modules='retained at construction for identical common initialization; not executed',
            disabled_B_tokens='zero placeholder tokens; sequence length unchanged')
    if getattr(model, 'visual_loss_ablation', None):
        model.visual_stage_transfer['visual_loss_ablation'] = model.visual_loss_ablation
    return model.visual_stage_transfer


def migrate_optimizer(model, optimizer, path):
    """Keep all 59 saved moments, including 8 now-frozen graph states; new modules fresh."""
    bundle = parent_bundle(path)
    old = bundle['trainer']['optimizer']
    names = bundle['trainer']['optimizer_parameter_names']
    by_name = {}
    for group, group_names in zip(old['param_groups'], names, strict=True):
        if len(group['params']) != len(group_names):
            raise ValueError('Parent optimizer names incomplete')
        for index, name in zip(group['params'], group_names, strict=True):
            if name in by_name or index not in old['state']:
                raise ValueError('Parent optimizer state missing or duplicated: ' + name)
            by_name[name] = (old['state'][index], group)
    params = dict(model.named_parameters())
    grouped = {id(p): g for g in optimizer.param_groups for p in g['params']}
    if len(by_name) != 59:
        raise ValueError('Expected exactly 59 visual optimizer states')
    for name, (state, old_group) in by_name.items():
        parameter = params.get(name)
        if parameter is None or id(parameter) not in grouped:
            raise ValueError('Missing destination optimizer parameter: ' + name)
        new_group = grouped[id(parameter)]
        for key in ('lr', 'weight_decay', 'betas', 'eps', 'amsgrad'):
            if new_group[key] != old_group[key]:
                raise ValueError('Transferred optimizer hyperparameter changed: ' + name + ':' + key)
        moved = {}
        for key, value in state.items():
            if torch.is_tensor(value):
                if key != 'step' and value.shape != parameter.shape:
                    raise ValueError('Moment shape mismatch: ' + name)
                moved[key] = value.clone().to(parameter.device if key != 'step' else 'cpu')
            else:
                moved[key] = copy.deepcopy(value)
        optimizer.state[parameter] = moved
    model.visual_stage_transfer.update(restored_visual_optimizer_states=len(by_name),
        active_visual_states=51, frozen_graph_states_preserved=8,
        new_joint_optimizer_states='initialized lazily on first gradient')
    return model.visual_stage_transfer
