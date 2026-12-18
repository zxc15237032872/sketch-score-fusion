"""Image-level optimization shared by CLI checks and the training loop."""
from itertools import islice
import math


LEGACY_PROTOCOL_DEFAULTS = {
    'gradient_accumulation_steps': 1,
    'sgin_weight_decay': None,
    'sgin_train_augmentation': 'none',
}


def optimizer_steps_per_epoch(num_batches, max_batches=0, accumulation_steps=1):
    if accumulation_steps < 1:
        raise ValueError('gradient_accumulation_steps must be positive')
    count = min(num_batches, max_batches) if max_batches > 0 else num_batches
    return math.ceil(count / accumulation_steps)


def accumulation_groups(loader, accumulation_steps=1, max_batches=0):
    """Buffer only batch metadata, never multiple live model computation graphs."""
    if accumulation_steps < 1:
        raise ValueError('gradient_accumulation_steps must be positive')
    iterator = iter(loader)
    remaining = max_batches if max_batches > 0 else len(loader)
    while remaining:
        group = list(islice(iterator, min(accumulation_steps, remaining)))
        if not group:
            return
        yield group
        remaining -= len(group)


def optimizer_parameter_groups(model, args):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError('No trainable parameters')
    if args.scoring_model != 'sgin':
        return trainable
    # Retain the original group/order and Adam moments for either freeze scope.
    # AdamW skips parameters whose grad is None, including weight decay.
    native = [p for p in model.sgin.parameters()
              if p.requires_grad or getattr(model, 'freeze_sgin', False)
              or getattr(model, 'freeze_sgin_backbone', False)
              or getattr(model, 'sgin_graph_only', False)]
    native_ids = {id(p) for p in native}
    decay = getattr(args, 'sgin_weight_decay', None)
    return [
        {'params': [p for p in trainable if id(p) not in native_ids],
         'lr': args.lr, 'weight_decay': args.weight_decay},
        {'params': native, 'lr': args.sgin_lr,
         'weight_decay': args.weight_decay if decay is None else decay},
    ]
