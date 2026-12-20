"""Strict continuation of the visual-only warmup, preserving all training state."""
from pathlib import Path
import json
import os

import torch

from visual_warmup import ARCHITECTURE, tensor_digest


def load_bundle(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    model = torch.load(checkpoint / 'sgin_tag_warmup.pt', map_location='cpu', weights_only=False)
    trainer = torch.load(checkpoint / 'trainer_state.pt', map_location='cpu', weights_only=False)
    if model['architecture'] != ARCHITECTURE or int(model['epoch']) != int(trainer['epoch']):
        raise ValueError('Visual model/trainer architecture or epoch mismatch')
    epoch = int(model['epoch'])
    if trainer['global_step'] != epoch * 67:
        raise ValueError('Saved update count differs from 67 per complete epoch')
    if not trainer.get('optimizer_parameter_names') or not trainer.get('rng_state') or trainer.get('data_generator_state') is None:
        raise ValueError('Full optimizer parameter names, RNG and loader state are mandatory')
    if trainer.get('scheduler_warmup_steps') != 0 or trainer.get('scheduler_total_steps') != 67:
        raise ValueError('Restore the original constant schedule metadata, do not recalculate it')
    root = checkpoint.parent
    # The parent last may itself be a link to an epoch directory.
    if not (root / 'epoch_metrics.json').exists():
        raise FileNotFoundError('Parent epoch history not found alongside the checkpoint')
    history = json.loads((root / 'epoch_metrics.json').read_text())
    history = [r for r in history if int(r['epoch']) <= epoch]
    if [int(r['epoch']) for r in history] != list(range(1, epoch + 1)):
        raise ValueError('Incomplete parent epoch history')
    return {'checkpoint': checkpoint, 'root': root, 'model': model, 'trainer': trainer,
            'history': history, 'epoch': epoch}


def restore_model_optimizer(bundle, model, optimizer, scheduler, catalog, cache):
    saved = bundle['model']
    if [tuple(x) for x in saved['catalog']] != list(catalog):
        raise ValueError('Tag order/catalog changed')
    if tensor_digest(saved['model_state']['query_embeddings']) != tensor_digest(cache['embeddings']):
        raise ValueError('Frozen Tag query embeddings changed')
    model.load_state_dict(saved['model_state'], strict=True)
    names = {id(p): n for n, p in model.named_parameters()}
    current = [[names[id(p)] for p in g['params']] for g in optimizer.param_groups]
    if current != bundle['trainer']['optimizer_parameter_names']:
        raise ValueError('Optimizer parameter groups/order changed')
    optimizer.load_state_dict(bundle['trainer']['optimizer'])
    scheduler.load_state_dict(bundle['trainer']['scheduler'])
    if len(optimizer.state) != len(bundle['trainer']['optimizer']['state']):
        raise ValueError('Optimizer moments were not fully restored')
    return {'completed_epoch': bundle['epoch'], 'next_epoch': bundle['epoch'] + 1,
            'global_step': bundle['trainer']['global_step'],
            'restored_optimizer_states': len(optimizer.state),
            'optimizer_group_sizes': [len(g['params']) for g in optimizer.param_groups],
            'scheduler_total_steps': 67, 'scheduler_warmup_steps': 0,
            'option_changes': {}}


def point_checkpoint(alias, target):
    alias, target = Path(alias), Path(target)
    if alias.parent.resolve() != target.parent.resolve() or not target.is_dir():
        raise ValueError('Checkpoint aliases must point to an existing sibling epoch directory')
    if alias.exists() and not alias.is_symlink():
        raise ValueError('Refusing to replace a regular checkpoint directory')
    temporary = alias.with_name(alias.name + '.next')
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(target.name, target_is_directory=True)
    os.replace(temporary, alias)
