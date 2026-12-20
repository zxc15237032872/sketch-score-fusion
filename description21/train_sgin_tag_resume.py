"""Resume the existing visual-only epoch1 to a bounded cumulative epoch target."""
import argparse
import csv
import datetime as dt
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from checkpoint_selection import SELECTION_RULE, best_epoch, selection_score
from followup_variants import begin_graph_only_audit, graph_only_gradient_metrics, update_graph_only_audit
from query_bridges import original_sgin_objective
from swanlab_tracking import SwanLabTracker
from train_sgin_tag_warmup import (prepare_data, ImageReader, labels, evaluate, write, sha,
                                  load_live_sgin, set_seed, ARCHITECTURE, TRANSFER_PARTS)
from training_protocol import accumulation_groups
from training_resume import capture_training_state, restore_training_randomness
from visual_warmup import SGINTagWarmup, tag_to_graph_gradient_audit
from visual_warmup_resume import load_bundle, restore_model_optimizer, point_checkpoint


def save_epoch(path, model, optimizer, scheduler, generator, args, metrics, epoch):
    path.mkdir(exist_ok=False)
    torch.save({'architecture': ARCHITECTURE, 'model_state': model.state_dict(), 'catalog': model.catalog,
                'args': vars(args), 'metrics': metrics, 'epoch': epoch}, path / 'sgin_tag_warmup.pt')
    torch.save(capture_training_state(model, optimizer, scheduler, epoch, epoch * 67, generator,
               total_steps=67, warmup_steps=0), path / 'trainer_state.pt')
    write(path / 'transfer_manifest.json', {'architecture': ARCHITECTURE,
          'transferable_parts': TRANSFER_PARTS, 'qwen_or_bridges_in_checkpoint': False,
          'next_stage_requires_explicit_transfer_not_full_joint_resume': True})


def export_history(root, history):
    write(root / 'epoch_metrics.json', history)
    fields = list(dict.fromkeys(k for row in history for k in row))
    temporary = root / 'epochs1_10_metrics.csv.tmp'
    with temporary.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields); writer.writeheader(); writer.writerows(history)
    temporary.replace(root / 'epochs1_10_metrics.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-checkpoint', required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--swanlab-name'); parser.add_argument('--swanlab-project', default='two_pass_collaborative')
    parser.add_argument('--check-resume-only', action='store_true')
    requested = parser.parse_args()
    if not 2 <= requested.epochs <= 10:
        parser.error('Cumulative target must be 2..10, never add epoch11 automatically')
    bundle = load_bundle(requested.resume_checkpoint)
    if bundle['epoch'] >= requested.epochs:
        parser.error('The parent has already reached this cumulative target')
    args = SimpleNamespace(**bundle['model']['args'])
    args.epochs = requested.epochs; args.output_dir = requested.output_dir
    args.resume_checkpoint = str(bundle['checkpoint'])
    args.swanlab_name = requested.swanlab_name; args.swanlab_project = requested.swanlab_project
    args.no_swanlab = False
    set_seed(args.seed)
    train, val, catalog, weights, statistics, split = prepare_data(args)
    parent_split = json.loads((bundle['root'] / 'split_manifest.json').read_text())
    for k in ['train_images', 'val_images', 'all_csv_sha256', 'tag_csv_sha256', 'sgin_initialization_sha256']:
        if split[k] != parent_split[k]:
            raise ValueError('Parent resource/split changed: ' + k)
    cache = torch.load(bundle['root'] / 'fixed_tag_query_cache.pt', map_location='cpu', weights_only=True)
    device = torch.device('cpu' if requested.check_resume_only else 'cuda')
    if not requested.check_resume_only and not torch.cuda.is_available():
        raise RuntimeError('Server GPU is required')
    model = SGINTagWarmup(load_live_sgin(args), cache).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=1, shuffle=True, generator=generator,
                        num_workers=0, collate_fn=lambda batch: batch)
    optimizer = torch.optim.AdamW([
        {'params': [p for n, p in model.named_parameters() if not n.startswith('sgin.')],
         'lr': args.lr, 'weight_decay': .01},
        {'params': list(model.sgin.aag.parameters()), 'lr': args.sgin_lr, 'weight_decay': 2e-5}])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
    resume = restore_model_optimizer(bundle, model, optimizer, scheduler, catalog, cache)
    resume.update(target_epoch=args.epochs, rng_available=True, loader_state_available=True)
    if requested.check_resume_only:
        print('[VisualResumePreflight] ' + json.dumps(resume), flush=True)
        return
    if shutil.disk_usage(Path(args.output_dir).parent).free < (args.epochs - bundle['epoch'] + 2) * 1024 ** 3:
        raise RuntimeError('Insufficient space for every full epoch checkpoint')
    root = Path(args.output_dir) / ('grounded_fold0_' + dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parent
    split['source_sha256'] = {str(p.relative_to(source)): sha(p) for p in source.rglob('*.py')}
    write(root / 'split_manifest.json', split); write(root / 'run_config.json', vars(args))
    torch.save(cache, root / 'fixed_tag_query_cache.pt'); write(root / 'tag_pos_weights.json', statistics)
    history = list(bundle['history'])
    selected = best_epoch(history)
    # This launch starts specifically from the existing warmup epoch1.
    if bundle['epoch'] != 1:
        raise ValueError('This authorized run must fork from the original visual epoch1 last')
    shutil.copytree(bundle['checkpoint'], root / 'epoch1')
    for filename in ['val_image_scores_epoch1.jsonl', 'val_tag_predictions_epoch1.jsonl',
                     'initial_validation_metrics.json']:
        if (bundle['root'] / filename).is_file():shutil.copy2(bundle['root'] / filename, root / filename)
    point_checkpoint(root / 'last', root / 'epoch1'); point_checkpoint(root / 'best', root / 'epoch1')
    write(root / 'best_selection.json', {'epoch': int(selected['epoch']), 'rule': SELECTION_RULE,
        'direction': 'maximize', 'score': selection_score(selected), 'checkpoint_saved': True,
        'inherited_from': args.resume_checkpoint})
    export_history(root, history)
    reader = ImageReader(args.img_dir)
    audit = begin_graph_only_audit(model, args.resume_checkpoint)
    tracker = SwanLabTracker(args, root)
    try:
        replay = evaluate(model, val, reader, device, root, 'resume_replay_epoch1')
        for name in ['Val_Avg_Attr_QWK', 'Val_Image_Total_SROCC', 'Val_Image_Total_RMSE', 'Val_Tag_F1']:
            if abs(replay[name] - history[-1][name]) > 1e-7:
                raise ValueError('Restored epoch1 validation does not replay: ' + name)
        write(root / 'resume_replay_audit.json', {'passed': True, 'metrics': replay})
        for old in history:tracker.log(old, int(old['epoch']), 'val')
        rng = restore_training_randomness({'trainer': bundle['trainer'], 'epoch': bundle['epoch']}, loader, args.seed, 0)
        if not rng['rng_restored']:
            raise RuntimeError('Never silently reset RNG for an ordinary continuation')
        resume.update(rng)
        write(root / 'resume_manifest.json', {**resume, 'checkpoint': args.resume_checkpoint})
        write(root / 'visual_warmup_protocol.json', {'architecture': ARCHITECTURE,
            'new_epochs': args.epochs - bundle['epoch'], 'completed_epoch': bundle['epoch'],
            'target_epoch': args.epochs, 'optimizer_fresh': False, 'qwen_transformer_loaded': False,
            'sgin_trainable_scope': 'aag_only', 'precision': 'float32', 'lambda_text': 0., 'lambda_tag': .3,
            'validation_every_epoch': True, 'full_checkpoint_every_epoch': True})
        print('[VisualResume] ' + json.dumps(resume), flush=True)
        pos_weight = torch.tensor([weights[t] for d, t in catalog], device=device)
        step = bundle['trainer']['global_step']
        for epoch in range(bundle['epoch'] + 1, args.epochs + 1):
            model.train(); loss_sum = 0.; updates = 0; started = time.monotonic()
            progress = tqdm(total=len(train), desc=f'Visual-only epoch {epoch}')
            for group in accumulation_groups(loader, 16):
                optimizer.zero_grad(set_to_none=True); group_losses = []
                for batch in group:
                    sample = batch[0]; output = model(reader.read(sample, True, device))
                    score, ordinal, mse = original_sgin_objective(output['attribute_logits'], output['total'],
                        sample['gt_scores'][None].to(device), sample['gt_total_score'][None].to(device),
                        attr_weight=1., total_weight=.02, smoothing=.05)
                    bce = F.binary_cross_entropy_with_logits(output['tag_logits'], labels(sample, catalog, device), pos_weight=pos_weight)
                    if epoch == 2 and updates == 0 and not group_losses:
                        proof = tag_to_graph_gradient_audit(model, bce)
                        write(root / 'tag_to_sgin_gradient_audit.json', proof)
                    loss = score + .3 * bce
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                    (loss / len(group)).backward()
                    group_losses.append({'loss': float(loss.detach()), 'loss_tag_bce': float(bce.detach()),
                                         'loss_ordinal': float(ordinal.detach()), 'loss_total_mse': float(mse.detach())})
                    progress.update(1)
                gradient = graph_only_gradient_metrics(model)
                norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1., error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); updates += 1; step += 1
                event = {k: sum(v[k] for v in group_losses) / len(group_losses) for k in group_losses[0]}
                tracker.log({**event, **gradient, 'grad_norm': float(norm), 'lr': optimizer.param_groups[0]['lr']}, step, 'train_step')
                loss_sum += sum(v['loss'] for v in group_losses)
                progress.set_postfix(loss=event['loss'], updates=updates)
            progress.close()
            if updates != 67 or step != epoch * 67:raise RuntimeError('Incomplete optimizer epoch')
            train_seconds = time.monotonic() - started
            row = update_graph_only_audit(model, audit, epoch)
            if not row['graph_changed']:raise RuntimeError('Graph did not update')
            write(root / 'sgin_graph_only_audit.json', audit)
            metrics = evaluate(model, val, reader, device, root, f'epoch{epoch}')
            metrics.update(epoch=float(epoch), Train_Loss=loss_sum / len(train), Train_Seconds=train_seconds,
                           Train_Optimizer_Steps=float(updates))
            tracker.log(metrics, epoch, 'val')
            archive = root / f'epoch{epoch}'
            save_epoch(archive, model, optimizer, scheduler, generator, args, metrics, epoch)
            point_checkpoint(root / 'last', archive)
            if selection_score(metrics) > selection_score(selected):
                selected = dict(metrics); point_checkpoint(root / 'best', archive)
            write(root / 'best_selection.json', {'epoch': int(selected['epoch']), 'rule': SELECTION_RULE,
                'direction': 'maximize', 'score': selection_score(selected), 'checkpoint_saved': True})
            history.append(metrics); export_history(root, history)
            write(root / f'epoch{epoch}_metrics.json', metrics)
            print(f'[Epoch {epoch}] ' + json.dumps({k: metrics[k] for k in ['Val_Avg_Attr_QWK',
                  'Val_Image_Total_SROCC', 'Val_Selection_Score', 'Val_Tag_F1', 'Train_Seconds']}), flush=True)
    finally:
        tracker.finish()


if __name__ == '__main__':main()
