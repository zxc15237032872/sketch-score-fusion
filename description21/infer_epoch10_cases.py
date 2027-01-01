"""Export reproducible validation cases using a complete SGIN/Qwen checkpoint.

Reference scores and descriptions are attached only after inference. No optimizer
is created and no model weights are changed. Run from run_epoch10_cases.ipynb.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import random
import traceback
import zipfile


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def select_keys(validation, training, count, seed):
    validation, training = set(validation), set(training)
    if validation & training:
        raise ValueError('Training and validation images overlap')
    if not 0 < count <= len(validation):
        raise ValueError('Invalid case count')
    return random.Random(seed).sample(sorted(validation), count)


def restore_case_args(saved_args):
    """Supply only the historical default for the later ablation declaration.

    Full checkpoints predate this declaration. None means no declaration; the
    saved bridge switches and all architecture values remain unchanged, and the
    strict checkpoint loader still checks their equality.
    """
    values = dict(saved_args)
    values.setdefault('visual_ablation', None)
    return argparse.Namespace(**values)


def main(default_epoch=10):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', '--output-dir', dest='output', required=True)
    parser.add_argument('--expected-epoch', type=int, choices=[5,10], default=default_epoch)
    parser.add_argument('--swanlab-name', default=None)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-new-tokens', type=int, default=128)
    parser.add_argument('--execution-mode', choices=['notebook'], required=True)
    cli = parser.parse_args()
    root, checkpoint = Path(cli.output).resolve(), Path(cli.checkpoint).resolve()
    root.mkdir(parents=True, exist_ok=True)
    status_path = root / 'status.json'
    if status_path.exists():
        raise RuntimeError('Output already has a run; inspect status instead of starting twice')
    status = dict(state='starting', checkpoint=str(checkpoint), execution_mode=cli.execution_mode,
                  started_at=dt.datetime.now(dt.timezone.utc).isoformat(), completed_images=0,
                  completed_tags=0)
    dump(status_path, status)
    tracker = None
    try:
        import torch
        from PIL import Image
        from train_two_pass_grounded import (
            ATTRIBUTE_COLUMNS, TwoPassImageDataset, build_tag_plan, prepare_image_evidence,
            prepare_tag_microbatch, forward_grounded_two_pass, load_image_score_targets,
            load_tag_rows, select_fold_image_keys, prepare_model, load_checkpoint_for_evaluation,
            load_grounding_records, normalize_image_key, set_seed,
        )
        from feedback_diagnostics import sgin_state_digest
        from swanlab_tracking import SwanLabTracker

        saved = torch.load(checkpoint / 'grounded_two_pass_heads.pt', map_location='cpu',
                           weights_only=False, mmap=True)
        args = restore_case_args(saved['args'])
        epoch = saved.get('epoch')
        if epoch != cli.expected_epoch or args.fold != 0 or args.seed != 42 or args.scoring_model != 'sgin':
            raise ValueError(f'Expected Fold0/seed42 SGIN epoch{cli.expected_epoch}; got epoch={epoch}')
        args.no_swanlab = False
        args.swanlab_name = cli.swanlab_name or f'epoch{epoch}_validation_{cli.count}_cases_seed42'
        args.case_inference = vars(cli)
        set_seed(cli.seed)
        _, targets = load_image_score_targets(args.all_csv)
        rows = load_tag_rows(args.per_defect_csv, targets)
        # Reproduce the exact saved training protocol and require manifest agreement.
        all_frame, _ = load_image_score_targets(args.all_csv)
        train_keys, val_keys = select_fold_image_keys(
            all_frame, set(rows['image_key']), args.fold, args.seed, args.small, args.small_n)
        manifest = json.loads((checkpoint.parent / 'split_manifest.json').read_text())
        # Actual manifest field names are validated rather than guessed silently.
        for name, keys in [('train_images', train_keys), ('val_images', val_keys)]:
            if name not in manifest or set(manifest[name]) != keys:
                raise ValueError(f'Saved split manifest mismatch: {name}; keys={list(manifest)}')
        selected = select_keys(val_keys, train_keys, cli.count, cli.seed)
        dataset = TwoPassImageDataset(rows[rows.image_key.isin(selected)].reset_index(drop=True), targets)
        samples = {str(sample['image_key']): sample for sample in dataset.samples}
        for key in selected:
            tags = samples[key]['tag_rows']
            if len(tags) != 25 or len({row['tag'] for row in tags}) != 25:
                raise ValueError(f'{key} does not have exactly 25 unique Tags')
        reference_scores = {r['image_key']: r for r in
                            map(json.loads, (checkpoint.parent / f'val_scores_epoch{epoch}.jsonl').read_text().splitlines())}
        metadata = dict(checkpoint=str(checkpoint), epoch=epoch, fold=args.fold, seed=args.seed,
                        sampling='random.Random(42).sample(sorted(validation_keys), 10)',
                        selected_image_keys=selected, total_images=cli.count, tags_per_image=25,
                        attribute_order=list(ATTRIBUTE_COLUMNS), max_new_tokens=cli.max_new_tokens,
                        decoding='greedy; do_sample=False; use_cache=True',
                        reference_text_used_as_input=False, reference_scores_used_as_input=False,
                        scoring='original SGIN attr_heads and total_head; native ordinal attributes 1..5',
                        annotation_csv=args.per_defect_csv, image_dir=args.img_dir,
                        annotation_sha256=hashlib.sha256(Path(args.per_defect_csv).read_bytes()).hexdigest())
        dump(root / 'provenance.json', metadata)
        tracker = SwanLabTracker(args, root)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, _ = prepare_model(args, device)
        load_checkpoint_for_evaluation(model, str(checkpoint), args)
        del saved
        model.eval()
        model.requires_grad_(False)
        digest_before = sgin_state_digest(model)
        metadata['sgin_digest_before'] = digest_before
        metadata['swanlab_url'] = tracker.state.get('url')
        dump(root / 'provenance.json', metadata)
        records = load_grounding_records(args.pass1_cache, normalize_key=normalize_image_key, max_regions=1)
        (root / 'images').mkdir(exist_ok=True)
        cases = []
        status['state'] = 'running'
        dump(status_path, status)
        with torch.no_grad():
            for case_index, key in enumerate(selected, 1):
                sample = samples[key]
                plan = build_tag_plan({'samples': [sample]})
                evidence = prepare_image_evidence(plan, records, {}, device, model)
                features, logits, generated = [], [], []
                for start in range(0, 25, args.tag_micro_batch_size):
                    stop = min(start + args.tag_micro_batch_size, 25)
                    prepared = prepare_tag_microbatch(plan, evidence, start, stop, device, None, False)
                    if {'target_text', 'has_defect', 'tag_pos_weight'} & prepared.keys():
                        raise RuntimeError('Reference information leaked into inference')
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=device.type == 'cuda'):
                        out = forward_grounded_two_pass(model, prepared, train=False,
                                                       generate_text=True, max_new_tokens=cli.max_new_tokens)
                    if out.generated_text is None or len(out.generated_text) != stop-start:
                        raise RuntimeError('Missing generated descriptions')
                    features.append(out.tag_feature)
                    logits.append(out.tag_logits.float())
                    generated.extend(out.generated_text)
                    status.update(completed_tags=(case_index-1)*25+stop, current_image=key)
                    dump(status_path, status)
                    print(f'[Cases] image {case_index}/{cli.count}; Tags {stop}/25', flush=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == 'cuda'):
                    fused, _ = model.aggregate_tag_features(torch.cat(features),
                        plan['image_indices'].to(device), 1, score_evidence=evidence)
                    scores = model.predict_image_outputs(fused, score_evidence=evidence)
                total = float(scores['total'][0])
                ordinal = scores['ordinal_attributes'][0].cpu().tolist()
                recorded = reference_scores[key]
                difference = abs(total - recorded['total_pred'])
                if difference > 0.001 or ordinal != recorded['attributes_ordinal']:
                    raise RuntimeError(f'Epoch{epoch} saved validation replay differs for {key}: {difference}')
                probs = torch.cat(logits).sigmoid().reshape(-1).cpu().tolist()
                tag_records = [dict(dimension=row['dimension'], tag=row['tag'],
                                    reference_text=row['target_text'], generated_text=generated[i],
                                    has_defect=row['has_defect'], predicted_defect_probability=probs[i])
                               for i, row in enumerate(sample['tag_rows'])]
                image_path = model.image_index[normalize_image_key(sample['image_name'])]
                thumbnail = f'images/case_{case_index:02d}.png'
                with Image.open(image_path) as im:
                    im = im.convert('RGB')
                    im.thumbnail((1000, 1000))
                    im.save(root / thumbnail)
                case = dict(case_index=case_index, image_key=key, image_name=sample['image_name'],
                            image=thumbnail, attributes_gt=sample['gt_scores'].tolist(),
                            attributes_ordinal=ordinal, attributes_soft=scores['attributes'][0].float().cpu().tolist(),
                            total_gt=float(sample['gt_total_score']), total_pred=total,
                            score_source=model.score_source, saved_validation_total_difference=difference,
                            tags=tag_records)
                cases.append(case)
                dump(root / 'cases.json', cases)
                status.update(completed_images=case_index)
                dump(status_path, status)
                tracker.log({'images_complete': case_index, 'tags_complete': case_index*25,
                             'saved_validation_total_difference': difference}, case_index, 'case_inference')
                print(f'[Cases] completed {case_index}/{cli.count}; total={total:.6f}; reference={case["total_gt"]}', flush=True)
        metadata['sgin_digest_after'] = sgin_state_digest(model)
        if metadata['sgin_digest_after'] != digest_before:
            raise RuntimeError('SGIN weights or buffers changed during inference')
        dump(root / 'provenance.json', metadata)
        tracker.finish()
        with zipfile.ZipFile(root / f'epoch{epoch}_cases_data.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in [root/'cases.json', root/'provenance.json', *sorted((root/'images').glob('*.png'))]:
                archive.write(path, path.relative_to(root))
        status.update(state='completed', finished_at=dt.datetime.now(dt.timezone.utc).isoformat())
        dump(status_path, status)
        print('[Cases] COMPLETE: 10 images / 250 descriptions; all score replays checked.', flush=True)
    except BaseException as error:
        status.update(state='failed', error=str(error), traceback=traceback.format_exc())
        dump(status_path, status)
        if tracker is not None:
            tracker.state.update(state='failed')
            tracker._save_status()
        raise


if __name__ == '__main__':
    main()
