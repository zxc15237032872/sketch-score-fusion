"""Read-only full-fold replay of the exact visual checkpoint before Qwen transfer."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from train_sgin_tag_warmup import prepare_data, ImageReader, evaluate, write, load_live_sgin, set_seed
from visual_warmup import SGINTagWarmup
from visual_to_qwen import parent_bundle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    requested = parser.parse_args()
    bundle = parent_bundle(requested.checkpoint)
    args = SimpleNamespace(**bundle['model']['args'])
    set_seed(args.seed)
    train, val, catalog, _, _, split = prepare_data(args)
    parent_bundle(requested.checkpoint, args, split['train_images'], split['val_images'])
    cache = torch.load(bundle['root'] / 'fixed_tag_query_cache.pt', map_location='cpu', weights_only=False)
    if catalog != [tuple(x) for x in bundle['model']['catalog']]:
        raise ValueError('Parent Tag catalog changed')
    model = SGINTagWarmup(load_live_sgin(args), cache)
    model.load_state_dict(bundle['model']['model_state'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    metrics = evaluate(model, val, ImageReader(args.img_dir), device, prefix='visual_epoch4_read_only_replay')
    for key in ('Val_Avg_Attr_QWK', 'Val_Image_Total_SROCC', 'Val_Image_Total_RMSE', 'Val_Tag_F1'):
        if abs(metrics[key] - bundle['model']['metrics'][key]) > 1e-7:
            raise ValueError('Parent full validation replay mismatch: ' + key)
    output = Path(requested.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {'training': False, 'parent_checkpoint': str(bundle['checkpoint']),
              'parent_epoch': 4, 'parent_global_step': bundle['trainer']['global_step'],
              'images': len(val), 'tag_rows': len(val) * len(catalog),
              'full_validation_replay_equal': True, 'metrics': metrics, 'split': split}
    write(output, report)
    print('[VisualParentReplay] ' + json.dumps({k:v for k,v in report.items() if k != 'split'}), flush=True)


if __name__ == '__main__':
    main()
