"""One fresh visual-only epoch from the complete expert; use the dedicated Notebook."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score
from tqdm import tqdm

from checkpoint_selection import ATTRIBUTES, SELECTION_RULE, with_selection_metrics
from feedback_diagnostics import module_state_digest
from followup_variants import begin_graph_only_audit, graph_only_gradient_metrics, update_graph_only_audit
from query_bridges import original_sgin_objective
from sgin_teacher import build_training_transform, build_transform, normalize_image_key
from swanlab_tracking import SwanLabTracker
from train_two_pass_grounded import (load_image_score_targets, load_tag_rows, select_fold_image_keys,
    TwoPassImageDataset, collate_two_pass_images, calculate_tag_pos_weights,
    calculate_validation_metrics, load_live_sgin, set_seed)
from training_protocol import accumulation_groups
from training_resume import capture_training_state
from visual_warmup import (ARCHITECTURE, TRANSFER_PARTS, SGINTagWarmup,
                           build_query_cache, tag_to_graph_gradient_audit)


REFERENCE = Path('/workspace/runs/description21/sgin_qwen_qformer_full_sgin_aligned_v2_f0_s42_20261206_232148_f6d977/checkpoints/grounded_fold0_20261206_232207/split_manifest.json')


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_data(args):
    all_rows, targets = load_image_score_targets(args.all_csv)
    rows = load_tag_rows(args.per_defect_csv, targets)
    train, val = select_fold_image_keys(all_rows, rows['image_key'], args.fold, args.seed, False, 0)
    reference = json.loads(REFERENCE.read_text())
    if train != set(reference['train_images']) or val != set(reference['val_images']):
        raise ValueError('Warmup split differs from the original Fold0')
    for name, key in [('all_csv', 'all_csv_sha256'), ('per_defect_csv', 'tag_csv_sha256')]:
        if sha(getattr(args, name)) != reference[key]:
            raise ValueError('Warmup data hash differs: ' + name)
    train_rows = rows[rows.image_key.isin(train)].copy()
    val_rows = rows[rows.image_key.isin(val)].copy()
    catalog = sorted(set(zip(train_rows['dimension'], train_rows['tag'])), key=lambda x: x[1])
    if len(catalog) != 25 or set(zip(val_rows.dimension, val_rows.tag)) != set(catalog):
        raise ValueError('Expected exactly the same 25 Tag definitions in each split')
    wanted = set(catalog)
    for _, group in rows.groupby('image_key'):
        if len(group) != 25 or set(zip(group.dimension, group.tag)) != wanted:
            raise ValueError('Each image must contain all 25 Tags exactly once')
    if len(train) != 1071 or len(val) != 268:
        raise ValueError('Unexpected full-fold image counts')
    weights, statistics = calculate_tag_pos_weights(train_rows, 1., 10.)
    return (TwoPassImageDataset(train_rows, targets), TwoPassImageDataset(val_rows, targets),
            catalog, weights, statistics, {'seed': args.seed, 'fold': args.fold, 'folds': 5,
            'train_images': sorted(train), 'val_images': sorted(val),
            'all_csv_sha256': sha(args.all_csv), 'tag_csv_sha256': sha(args.per_defect_csv),
            'sgin_initialization_sha256': sha(args.sgin_checkpoint)})


class ImageReader:
    def __init__(self, directory):
        from PIL import Image
        self.Image = Image
        self.files = {normalize_image_key(p.name): p for p in Path(directory).iterdir()
                      if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')}
        self.transforms = {True: build_training_transform(horizontal_flip=True), False: build_transform()}

    def read(self, sample, train, device):
        with self.Image.open(self.files[sample['image_key']]) as image:
            return self.transforms[train](image.convert('L')).unsqueeze(0).to(device)


def labels(sample, catalog, device):
    mapping = {(r['dimension'], r['tag']): r['has_defect'] for r in sample['tag_rows']}
    return torch.tensor([mapping[pair] for pair in catalog], device=device)


@torch.no_grad()
def evaluate(model, dataset, reader, device, directory=None, prefix='epoch1'):
    model.eval()
    preds, totals, actual, actual_total, hard, tag_logits, tag_targets, names = [], [], [], [], [], [], [], []
    score_records, tag_records = [], []
    for sample in tqdm(dataset, desc='Validate ' + prefix):
        output = model(reader.read(sample, False, device))
        truth = labels(sample, model.catalog, device).cpu().numpy()
        logits = output['tag_logits'].cpu().numpy()
        attrs = output['attributes'][0].cpu().numpy()
        levels = output['ordinal_attributes'][0].cpu().numpy()
        total = float(output['total'][0])
        preds.append(attrs); totals.append(total); actual.append(sample['gt_scores'].numpy())
        actual_total.append(float(sample['gt_total_score'])); hard.append(levels)
        tag_logits.extend(logits); tag_targets.extend(truth); names.extend(t for d, t in model.catalog)
        score_records.append({'image_key': sample['image_key'], 'image_name': sample['image_name'],
                              'gt_total': actual_total[-1], 'pred_total': total,
                              'gt_attributes': actual[-1].tolist(), 'pred_attributes': attrs.tolist(),
                              'pred_ordinal_attributes': levels.tolist()})
        for (dimension, tag), value, target in zip(model.catalog, logits, truth):
            probability = float(torch.tensor(value).sigmoid())
            tag_records.append({'image_key': sample['image_key'], 'dimension': dimension, 'tag': tag,
                                'has_defect': float(target), 'probability': probability,
                                'prediction': int(probability >= .5)})
    actual = np.stack(actual); hard = np.stack(hard)
    metrics = calculate_validation_metrics(np.stack(preds), actual, np.array(totals),
                                          np.array(actual_total), np.array(tag_logits),
                                          np.array(tag_targets), names)
    for i, name in enumerate(ATTRIBUTES):
        metrics[f'Val_SGIN_Ordinal_Attr_{name}_QWK'] = float(cohen_kappa_score(
            actual[:, i].round(), hard[:, i], labels=[1, 2, 3, 4, 5], weights='quadratic'))
    metrics = with_selection_metrics(metrics)
    if directory is not None:
        for stem, records in [('val_image_scores', score_records), ('val_tag_predictions', tag_records)]:
            (directory / f'{stem}_{prefix}.jsonl').write_text(
                ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records), encoding='utf-8')
    return metrics


def save_checkpoint(path, model, optimizer, scheduler, generator, args, metrics):
    path.mkdir(parents=True, exist_ok=False)
    torch.save({'architecture': ARCHITECTURE, 'model_state': model.state_dict(),
                'catalog': model.catalog, 'args': vars(args), 'metrics': metrics, 'epoch': 1},
               path / 'sgin_tag_warmup.pt')
    torch.save(capture_training_state(model, optimizer, scheduler, 1, 67,
                                    generator, total_steps=67, warmup_steps=0), path / 'trainer_state.pt')
    write(path / 'transfer_manifest.json', {'architecture': ARCHITECTURE,
        'transferable_parts': TRANSFER_PARTS, 'qwen_or_bridges_in_checkpoint': False,
        'initialization': 'complete_expert_plus_fresh_visual_tag_modules',
        'next_stage_requires_explicit_transfer_not_full_joint_resume': True})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['model-id', 'per-defect-csv', 'all-csv', 'img-dir', 'sgin-checkpoint', 'query-cache', 'output-dir']:
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--fold', type=int, default=0); parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sgin-lr', type=float, default=1e-5)
    parser.add_argument('--lr', type=float, default=8e-5)
    parser.add_argument('--lambda-tag', type=float, default=.3)
    parser.add_argument('--swanlab-name'); parser.add_argument('--swanlab-project', default='two_pass_collaborative')
    parser.add_argument('--check-inputs-only', action='store_true')
    args = parser.parse_args()
    if (args.epochs, args.fold, args.seed, args.sgin_lr, args.lr, args.lambda_tag) != (1, 0, 42, 1e-5, 8e-5, .3):
        parser.error('This authorized warmup is exactly one epoch, Fold0/seed42 and the fixed recipe')
    args.training_kind = ARCHITECTURE
    args.sgin_init = 'checkpoint'; args.no_swanlab = False
    args.freeze_sgin = False; args.sgin_graph_only = True; args.sgin_frozen_eval = False
    args.sgin_train_augmentation = 'first_point'; args.batch_size = 1
    args.gradient_accumulation_steps = 16; args.lambda_text = 0.
    args.scheduler_type = 'constant'; args.warmup_ratio = 0.
    args.max_train_steps = 0; args.max_val_batches = 0
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    train, val, catalog, weights, statistics, split = prepare_data(args)
    reader = ImageReader(args.img_dir)
    missing = [s['image_key'] for s in train.samples + val.samples if s['image_key'] not in reader.files]
    if missing:
        raise FileNotFoundError('Missing image files, first keys: ' + str(missing[:5]))
    cache_path = Path(args.query_cache)
    if cache_path.exists():
        cache = torch.load(cache_path, weights_only=True, map_location='cpu')
        if [tuple(x) for x in cache['catalog']] != catalog or cache['architecture'] != ARCHITECTURE:
            raise ValueError('Fixed-query cache has wrong schema or catalog')
        # Cached rows are input-only; provenance is saved with the completed run.
        from visual_warmup import tensor_digest
        if tensor_digest(cache['embeddings']) != cache['query_embeddings_sha256']:
            raise ValueError('Fixed-query cache embeddings changed')
        for name, expected in cache['tokenizer_sha256'].items():
            if sha(Path(args.model_id) / name) != expected:
                raise ValueError('Frozen query source metadata changed: ' + name)
    else:
        cache = build_query_cache(args.model_id, catalog)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_path)
    if args.check_inputs_only:
        print('[WarmupPreflight] ' + json.dumps({'train_images': len(train), 'val_images': len(val),
             'tags': len(catalog), 'optimizer_steps': 67, 'query_cache_sha256': sha(cache_path),
             'qwen_transformer_loaded': False, 'sgin_initialization_sha256': split['sgin_initialization_sha256']}))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Actual one-epoch experiment requires the available server GPU')
    if shutil.disk_usage(Path(args.output_dir).parent).free < 2 * 1024 ** 3:
        raise RuntimeError('Less than 2 GiB free for complete warmup checkpoints')
    device = torch.device('cuda')
    native = load_live_sgin(args)
    model = SGINTagWarmup(native, cache).to(device)
    assert not any('vlm_model' in name or 'lora' in name for name, _ in model.named_parameters())
    graph_count = sum(p.numel() for p in model.sgin.parameters() if p.requires_grad)
    if graph_count != 656640:
        raise ValueError('Unexpected graph-only SGIN parameter count')
    root = Path(args.output_dir) / ('grounded_fold0_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    split['source_sha256'] = {str(p.relative_to(source)).replace('\\', '/'): sha(p)
                              for p in source.rglob('*.py')}
    write(root / 'split_manifest.json', split); write(root / 'run_config.json', vars(args))
    write(root / 'tag_pos_weights.json', statistics)
    torch.save(cache, root / 'fixed_tag_query_cache.pt')
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=1, shuffle=True, generator=generator,
                        num_workers=0, collate_fn=collate_two_pass_images)
    optimizer = torch.optim.AdamW([
        {'params': [p for n, p in model.named_parameters() if not n.startswith('sgin.')],
         'lr': args.lr, 'weight_decay': .01},
        {'params': list(model.sgin.aag.parameters()), 'lr': args.sgin_lr, 'weight_decay': 2e-5}])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    audit = begin_graph_only_audit(model, args.sgin_checkpoint)
    write(root / 'sgin_graph_only_audit.json', audit)
    tracker = SwanLabTracker(args, root)
    protocol = {'architecture': ARCHITECTURE, 'fresh_epoch_count': 1, 'source': args.sgin_checkpoint,
                'score_source': 'original_sgin_heads', 'sgin_trainable_scope': 'aag_only',
                'optimizer_fresh': True, 'physical_batch': 1, 'accumulation': 16, 'updates': 67,
                'precision': 'float32', 'query_embeddings': 'fixed_qwen_word_rows_only',
                'qwen_transformer_loaded': False, 'qwen_forward_calls': 0,
                'sgin_trainable_parameters': graph_count,
                'tag_trainable_parameters': sum(p.numel() for n, p in model.named_parameters()
                                                  if not n.startswith('sgin.') and p.requires_grad),
                'lambda_text': 0, 'lambda_tag': .3,
                'objective': 'original ordinal attribute loss + 0.02 total MSE + 0.3 Tag BCE',
                'base_anchor_duplicated': False, 'no_a_or_b_bridge': True,
                'fresh_tag_initialization_not_identical_to_joint_qwen_rng_order': True,
                'query_cache_sha256': sha(cache_path)}
    write(root / 'visual_warmup_protocol.json', protocol)
    print('[WarmupProtocol] ' + json.dumps(protocol), flush=True)
    try:
        baseline = evaluate(model, val, reader, device, root, 'initial')
        write(root / 'initial_validation_metrics.json', baseline)
        tracker.log(baseline, 0, 'initial')
        model.train(); updates = 0; loss_sum = 0.; train_start = time.monotonic()
        pos_weight = torch.tensor([weights[t] for d, t in catalog], device=device)
        progress = tqdm(total=len(train), desc='Visual-only epoch 1')
        for group in accumulation_groups(loader, 16):
            optimizer.zero_grad(set_to_none=True)
            group_losses = []
            for batch in group:
                sample = batch['samples'][0]
                output = model(reader.read(sample, True, device))
                ordinal_total, ordinal, total_mse = original_sgin_objective(
                    output['attribute_logits'], output['total'], sample['gt_scores'][None].to(device),
                    sample['gt_total_score'][None].to(device), attr_weight=1., total_weight=.02, smoothing=.05)
                bce = F.binary_cross_entropy_with_logits(output['tag_logits'], labels(sample, catalog, device),
                                                         pos_weight=pos_weight)
                if updates == 0 and not group_losses:
                    gradient_proof = tag_to_graph_gradient_audit(model, bce)
                    write(root / 'tag_to_sgin_gradient_audit.json', gradient_proof)
                    print('[TagToSGIN] ' + json.dumps(gradient_proof), flush=True)
                loss = ordinal_total + args.lambda_tag * bce
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite visual warmup objective')
                (loss / len(group)).backward()
                group_losses.append({'loss': float(loss.detach()), 'loss_tag_bce': float(bce.detach()),
                                      'loss_ordinal': float(ordinal.detach()), 'loss_total_mse': float(total_mse.detach())})
                progress.update(1)
            gradient_metrics = graph_only_gradient_metrics(model)
            norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
            optimizer.step(); scheduler.step(); updates += 1
            event = {k: sum(r[k] for r in group_losses) / len(group_losses) for k in group_losses[0]}
            event.update(gradient_metrics, grad_norm=float(norm), lr=optimizer.param_groups[0]['lr'])
            tracker.log(event, updates, 'train_step')
            loss_sum += sum(r['loss'] for r in group_losses)
            progress.set_postfix(loss=event['loss'], updates=updates)
        progress.close()
        if updates != 67:
            raise RuntimeError('Expected exactly 67 optimizer updates')
        train_seconds = time.monotonic() - train_start
        row = update_graph_only_audit(model, audit, 1)
        if not row['graph_changed']:
            raise RuntimeError('SGIN graph parameters did not actually update')
        write(root / 'sgin_graph_only_audit.json', audit)
        metrics = evaluate(model, val, reader, device, root)
        metrics.update(epoch=1., Train_Loss=loss_sum / len(train),
                       Train_Seconds=train_seconds, Train_Optimizer_Steps=float(updates))
        tracker.log(metrics, 1, 'val')
        save_checkpoint(root / 'last', model, optimizer, scheduler, generator, args, metrics)
        shutil.copytree(root / 'last', root / 'best')
        write(root / 'best_selection.json', {'epoch': 1, 'rule': SELECTION_RULE,
               'direction': 'maximize', 'score': metrics['Val_Selection_Score'], 'checkpoint_saved': True})
        write(root / 'epoch_metrics.json', [metrics])
        write(root / 'initial_to_epoch1_comparison.json', {'initial': baseline, 'epoch1': metrics,
              'note': 'Initial evaluation is not a trained epoch; Tag head was randomly initialized.'})
        print('[WarmupCompleted] ' + json.dumps({k: metrics[k] for k in ['Val_Avg_Attr_QWK',
              'Val_Image_Total_SROCC', 'Val_Selection_Score', 'Val_Tag_F1', 'Train_Seconds']}), flush=True)
    finally:
        tracker.finish()


if __name__ == '__main__':
    main()
