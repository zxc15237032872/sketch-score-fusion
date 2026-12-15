"""Read-only verification of backbone-only initialization before a fresh run."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ssl-backbone', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--reference-split', required=True)
    parser.add_argument('--all-csv', required=True)
    parser.add_argument('--tag-csv', required=True)
    args = parser.parse_args()
    import torch
    from SGIN.models.sgin_network import SGINet
    from train_fusion import load_sketchsiam_backbone, _unwrap_state_dict, _strip_resnet_prefixes
    from train_two_pass_grounded import load_image_score_targets, load_tag_rows, select_fold_image_keys

    torch.manual_seed(42)
    model = SGINet(pretrained=False)
    before = {k:v.clone() for k,v in model.state_dict().items() if not k.startswith('backbone.')}
    matched, total = load_sketchsiam_backbone(model, args.ssl_backbone)
    assert all(torch.equal(v, model.state_dict()[k]) for k,v in before.items()), 'Non-backbone state changed'
    assert any(k.startswith('attr_heads.') for k in before) and any(k.startswith('total_head.') for k in before)
    source = _unwrap_state_dict(torch.load(args.ssl_backbone, map_location='cpu', weights_only=False))
    state = model.backbone.state_dict()
    covered, channel_mean = set(), False
    for key,value in source.items():
        if not torch.is_tensor(value):
            continue
        name = _strip_resnet_prefixes(str(key))
        if name not in state:
            continue
        expected = value
        if name == 'conv1.weight' and value.shape[1] == 3 and state[name].shape[1] == 1:
            expected = value.mean(dim=1, keepdim=True)
            channel_mean = True
        if state[name].shape == expected.shape:
            assert torch.equal(state[name], expected), 'Loaded tensor differs: '+name
            covered.add(name)
    missing_parameters = sorted(set(dict(model.backbone.named_parameters())) - covered)
    # SGIN.encode_image calls conv1/layer1..4 directly. The torchvision fc
    # classifier remains in the state dict for compatibility but is never used.
    missing_feature_parameters = [name for name in missing_parameters if not name.startswith('fc.')]
    assert not missing_feature_parameters, missing_feature_parameters
    all_frame, targets = load_image_score_targets(args.all_csv)
    rows = load_tag_rows(args.tag_csv, targets)
    train, val = select_fold_image_keys(all_frame, set(rows.image_key), 0, 42, False, 100)
    reference = json.loads(Path(args.reference_split).read_text())
    assert train == set(reference['train_images']) and val == set(reference['val_images'])

    def sha(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as handle:
            for block in iter(lambda:handle.read(1024*1024), b''):
                digest.update(block)
        return digest.hexdigest()

    assert sha(args.all_csv) == reference['all_csv_sha256']
    assert sha(args.tag_csv) == reference['tag_csv_sha256']
    report = dict(training=False, seed=42, fold=0, initialization='sketchsiam_backbone_only',
                  ssl_backbone=str(args.ssl_backbone), ssl_sha256=sha(args.ssl_backbone),
                  matched_backbone_tensors=matched, total_backbone_tensors=total,
                  loaded_tensors_verified=len(covered), missing_backbone_parameters=missing_parameters,
                  missing_feature_parameters=missing_feature_parameters,
                  unused_classifier_missing=[name for name in missing_parameters if name.startswith('fc.')],
                  missing_backbone_buffers=sorted(set(dict(model.backbone.named_buffers()))-covered),
                  rgb_to_gray_mean=channel_mean,
                  non_backbone_unchanged=True, scoring_heads_from_constructor=True,
                  full_sgin_checkpoint_loaded=False, train_images=len(train), val_images=len(val),
                  exact_split_matches_reference=True, reference_split=args.reference_split,
                  note='Loader audit before training; RNG ordering of the full Qwen assembly may differ.')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('[SketchSiamAudit] '+json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
