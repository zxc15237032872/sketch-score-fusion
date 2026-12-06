"""
SGIN 教师的离线导出与缓存。

为什么离线: SGIN 在 description2 的训练里从不被实例化。它只在导出脚本里跑一次
(1339 张图, 224x224 单通道, 约 1 分钟), 把每张图的三个量写进一个 .pt 缓存;
训练循环按 image_name 查表。这样 Qwen 的训练图不依赖 SGIN 的代码、权重或显存,
也不会因为教师被冻结而省下的梯度换来"其实根本没参与"的误解。

缓存里每张图的核心项 (张量全部 half, CPU):
  F4:          [2048, 7, 7]  layer4 的最后一个卷积输出, 未池化
  graph_nodes: [6, 512]      AAG 精炼图节点，顺序为 [global, 5 个属性节点]
  attr_nodes:  [5, 512]      AAG 精炼后的属性节点 (顺序 = SGIN.attr_names)
  attr_logits: [5, 4]        每个属性头输出的 4 个累积阈值 logit
  total:       scalar        total_head 的原始输出 (已经是 60-100 的分数, 未过 sigmoid)

只依赖 torch / torchvision / pandas / PIL, 不 import SGIN 之外的任何项目内模块。

用法:
    python export_sgin_teacher.py \
        --sgin-root   ./SGIN \
        --checkpoint  ./SGIN/checkpoints/model_evaluation/SGINet_Fold0_xxx_best_expert.pth \
        --csv         ./all.csv \
        --img-dir     /workspace/data/unpack_5be0a/alter_sketch1 \
        --out         /workspace/cache/sgin_teacher_fold0.pt
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image


# SGIN.attr_names 的顺序, 不要改成字典字面量顺序。
ATTR_ORDER = ['artistic_infectivity', 'composition', 'details_and_texture', 'light', 'structure']

# 学生端的 4 个属性通道 → SGIN 的节点下标。
# 学生的 DIM_NAME_TO_CHANNEL 是 构图0/明暗1/质感2/结构3, 必须按这个映射取教师通道。
# artistic_infectivity 在下游没有对应通道, 保留在缓存里只是为了消融和诊断。
STUDENT_CHANNEL_TO_TEACHER_INDEX = [1, 3, 2, 4]


def normalize_image_key(name):
    """
    对齐两边的图像键。SGIN 的 dataset 用 os.path.splitext 去掉扩展名,
    description2 的 图像名称 列直接来自 augmented.csv, 有时带扩展名。
    统一成不带扩展名的 basename, 这样查表两边都能命中。
    """
    base = os.path.basename(str(name).replace('\\', '/'))
    stem, ext = os.path.splitext(base)
    return stem if ext.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff') else base


def build_transform():
    from torchvision import transforms
    # 必须与 SGIN dataloaders/data_processor.py 的 val_transform 完全一致:
    # 单通道灰度 + Resize 224 + [0.5]/[0.5]。预处理一旦不同, 教师特征就带上了
    # 学生侧永远不会出现的分布偏移, 后续所有融合结论都会失真。
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])


def build_training_transform(*, horizontal_flip=False):
    """Original SGIN augmentation, with an explicit horizontal-flip switch.

    first_point enables the original flip and jitter; photometric omits the flip.
    The dataset's 273 left/right substring matches are one symmetric sentence,
    not directional defect labels, and do not justify disabling the flip.
    """
    from torchvision import transforms
    steps = [transforms.Resize((224, 224))]
    if horizontal_flip:
        steps.append(transforms.RandomHorizontalFlip())
    steps.extend([
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    return transforms.Compose(steps)


def load_sgin(sgin_root, checkpoint_path, device):
    sys.path.insert(0, os.path.abspath(sgin_root))
    from models.sgin_network import SGINet  # noqa: E402

    model = SGINet(pretrained=False)
    state = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "SGIN checkpoint 与当前 SGINet 结构不兼容；"
            "请上传与该 checkpoint 同版本的 SGIN 目录。"
        ) from error
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model


class ForwardTap:
    """
    SGINet.forward 内部算出了 l4 和 AAG 精炼后的节点, 但只返回
    (total_score, attrs_output)。用 forward hook 抓这两个中间张量, 不改 SGIN 源码:
      - backbone.layer4 的输出 = [B, 2048, 7, 7]
      - aag 的输出 = [B, 6, 512], 第 0 个是全局节点, 1..5 是属性节点
    """

    def __init__(self, module):
        self.value = None
        self.handle = module.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.value = output

    def pop(self):
        value, self.value = self.value, None
        return value

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def export(sgin_root, checkpoint_path, csv_path, img_dir, out_path,
           device='cuda', batch_size=32, limit=None):
    model = load_sgin(sgin_root, checkpoint_path, device)
    tap_l4 = ForwardTap(model.backbone.layer4)
    tap_aag = ForwardTap(model.aag)

    df = pd.read_csv(csv_path)
    name_col = 'image_name' if 'image_name' in df.columns else '图像名称'
    keys = [normalize_image_key(n) for n in df[name_col].tolist()]
    keys = list(dict.fromkeys(keys))  # 去重且保序
    if limit is not None:
        keys = keys[:limit]

    # 建索引: 磁盘上的真实文件名可能和 csv 里的扩展名不一致 (SGIN 也做同样的映射)
    on_disk = {}
    for fn in os.listdir(img_dir):
        if fn.startswith('.'):
            continue
        on_disk[os.path.splitext(fn)[0]] = fn

    transform = build_transform()
    cache = {}
    missing = []

    for start in range(0, len(keys), batch_size):
        chunk = keys[start:start + batch_size]
        tensors, kept_keys = [], []
        for key in chunk:
            fn = on_disk.get(key)
            if fn is None:
                missing.append(key)
                continue
            image = Image.open(os.path.join(img_dir, fn)).convert('L')
            tensors.append(transform(image))
            kept_keys.append(key)
        if not tensors:
            continue

        batch = torch.stack(tensors, dim=0).to(device)
        total_score, attrs_output = model(batch)
        f4 = tap_l4.pop()          # [B, 2048, 7, 7]
        refined = tap_aag.pop()    # [B, 6, 512]

        attr_logits = torch.stack(
            [attrs_output[name] for name in ATTR_ORDER], dim=1
        )  # [B, 5, 4], 顺序固定为 ATTR_ORDER
        graph_nodes = refined  # [B, 6, 512]，保留 global 节点供 Two-Pass Cross-Attention 使用
        attr_nodes = refined[:, 1:, :]  # 保留历史字段，兼容已有 ExpertEvidenceRouter

        for i, key in enumerate(kept_keys):
            cache[key] = {
                'F4': f4[i].detach().to(torch.float16).cpu(),
                'graph_nodes': graph_nodes[i].detach().to(torch.float16).cpu(),
                'attr_nodes': attr_nodes[i].detach().to(torch.float16).cpu(),
                'attr_logits': attr_logits[i].detach().to(torch.float16).cpu(),
                'total': float(total_score[i].detach().float().cpu().item()),
            }
        print(f'[export] {min(start + batch_size, len(keys))}/{len(keys)}', end='\r')

    tap_l4.remove()
    tap_aag.remove()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    torch.save(cache, out_path)

    sample = next(iter(cache.values())) if cache else None
    manifest = {
        'out': out_path,
        'num_images': len(cache),
        'missing': missing,
        'checkpoint': checkpoint_path,
        'csv': csv_path,
        'img_dir': img_dir,
        'attr_order': ATTR_ORDER,
        'student_channel_to_teacher_index': STUDENT_CHANNEL_TO_TEACHER_INDEX,
        'F4_shape': list(sample['F4'].shape) if sample else None,
        'graph_nodes_shape': list(sample['graph_nodes'].shape) if sample else None,
        'total_range_observed': (
            [min(v['total'] for v in cache.values()),
             max(v['total'] for v in cache.values())] if cache else None
        ),
    }
    with open(out_path + '.manifest.json', 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f'\n[export] 已写入 {len(cache)} 张图 → {out_path}')
    if missing:
        print(f'[export] 警告: {len(missing)} 张图在 {img_dir} 里找不到, 前几个: {missing[:10]}')
    if sample is not None:
        print(f'[export] F4={tuple(sample["F4"].shape)}, '
              f'graph_nodes={tuple(sample["graph_nodes"].shape)}, '
              f'total 范围 {manifest["total_range_observed"]}')
    return manifest


def load_teacher_cache(path, dtype=torch.float16):
    """训练脚本用这个而不是 torch.load 裸调, 保证键的规范化规则只有一处在定义。"""
    raw = torch.load(path, map_location='cpu', weights_only=False)
    normalized = {}
    for key, value in raw.items():
        image_key = normalize_image_key(key)
        if image_key in normalized:
            raise ValueError(f"Teacher cache contains colliding image keys: {image_key}")
        normalized[image_key] = value
    return normalized


def gather_teacher_batch(cache, image_names, device=None, dtype=torch.float32):
    """
    按 batch 的 image_name 取出教师张量, 堆成 batch。

    返回 (F4 [B,2048,7,7], attr_logits [B,5,4], total [B]), 全部转换到指定
    device 和 dtype。缺失的键直接报错而不是静默填零 —— 静默填零会让教师在某些
    batch 上等于"什么都没说", 但 loss 仍然在算, 属于最难查的那类 bug。
    """
    f4_list, logit_list, total_list = [], [], []
    missing = []
    for name in image_names:
        key = normalize_image_key(name)
        entry = cache.get(key)
        if entry is None:
            missing.append(key)
            continue
        f4_list.append(entry['F4'])
        logit_list.append(entry['attr_logits'])
        total_list.append(entry['total'])
    if missing:
        raise KeyError(
            f'教师缓存里缺少 {len(missing)} 张图, 前几个: {missing[:5]}; '
            f'请确认导出脚本的 --csv / --img-dir 覆盖了训练集'
        )
    if dtype == torch.float16 and device is not None:
        return (
            torch.stack(f4_list).to(device),
            torch.stack(logit_list).to(device),
            torch.tensor(total_list, device=device),
        )
    return (
        torch.stack(f4_list).to(dtype=dtype, device=device),
        torch.stack(logit_list).to(dtype=dtype, device=device),
        torch.tensor(total_list, device=device, dtype=dtype),
    )


def gather_two_pass_batch(cache, image_names, device=None, dtype=torch.float32):
    """
    为 Two-Pass 训练按图片名读取 SGIN 图节点与五维属性分。

    返回:
      graph_nodes: [B, 6, 512]，包含全局节点与五个属性节点；
      attr_scores: [B, 5]，由 SGIN 的 cumulative ordinal logits 解码到 [1, 5]。

    旧缓存没有 graph_nodes 字段，不能静默退化为 attr_nodes；新架构明确需要
    global 节点参与 Cross-Attention，因此必须重新运行本脚本导出缓存。
    """
    graph_node_list, attr_score_list = [], []
    missing, outdated = [], []
    for name in image_names:
        key = normalize_image_key(name)
        entry = cache.get(key)
        if entry is None:
            missing.append(key)
            continue
        if 'graph_nodes' not in entry:
            outdated.append(key)
            continue
        if 'attr_logits' not in entry:
            raise KeyError(
                f'教师缓存 {key} 缺少 attr_logits，无法解码 SGIN 五维属性分'
            )

        graph_nodes = entry['graph_nodes']
        attr_logits = entry['attr_logits'].float()
        if tuple(graph_nodes.shape) != (6, 512):
            raise ValueError(
                f'教师缓存 {key} 的 graph_nodes 应为 [6, 512]，'
                f'实际为 {tuple(graph_nodes.shape)}'
            )
        if tuple(attr_logits.shape) != (5, 4):
            raise ValueError(
                f'教师缓存 {key} 的 attr_logits 应为 [5, 4]，'
                f'实际为 {tuple(attr_logits.shape)}'
            )

        graph_node_list.append(graph_nodes)
        attr_score_list.append(1.0 + torch.sigmoid(attr_logits).sum(dim=-1))

    if missing:
        raise KeyError(
            f'教师缓存里缺少 {len(missing)} 张图, 前几个: {missing[:5]}; '
            f'请确认导出缓存覆盖当前训练集'
        )
    if outdated:
        raise KeyError(
            f'教师缓存中有 {len(outdated)} 张图缺少 graph_nodes, 前几个: {outdated[:5]}; '
            '请重新运行 sgin_teacher.py 生成支持 Two-Pass 的新缓存'
        )

    return (
        torch.stack(graph_node_list).to(dtype=dtype, device=device),
        torch.stack(attr_score_list).to(dtype=dtype, device=device),
    )


def gather_grounded_two_pass_batch(cache, image_names, device=None, dtype=torch.float32):
    """
    为稠密 Patch MIL Two-Pass 训练读取完整教师证据。

    返回:
      f4:          [B, 2048, 7, 7]，完整 7×7 网格作为 Tag 条件化 MIL 的空间实例；
      graph_nodes: [B, 6, 512]，用于属性语义图证据路由；
      attr_scores: [B, 5]，由冻结 SGIN 的 ordinal logits 解码而来。

    与 ``gather_two_pass_batch`` 不同，此函数不允许忽略 F4。当前 Tag 会直接在完整
    网格中选择局部视觉证据，而不依赖无监督生成框。
    """
    f4_list, graph_node_list, attr_score_list = [], [], []
    missing, outdated = [], []
    for name in image_names:
        key = normalize_image_key(name)
        entry = cache.get(key)
        if entry is None:
            missing.append(key)
            continue
        required_fields = {"F4", "graph_nodes", "attr_logits"}
        missing_fields = required_fields - set(entry)
        if missing_fields:
            outdated.append(f"{key} 缺少 {sorted(missing_fields)}")
            continue

        f4 = entry["F4"]
        graph_nodes = entry["graph_nodes"]
        attr_logits = entry["attr_logits"].float()
        if tuple(f4.shape) != (2048, 7, 7):
            raise ValueError(
                f"教师缓存 {key} 的 F4 应为 [2048, 7, 7]，"
                f"实际为 {tuple(f4.shape)}"
            )
        if tuple(graph_nodes.shape) != (6, 512):
            raise ValueError(
                f"教师缓存 {key} 的 graph_nodes 应为 [6, 512]，"
                f"实际为 {tuple(graph_nodes.shape)}"
            )
        if tuple(attr_logits.shape) != (5, 4):
            raise ValueError(
                f"教师缓存 {key} 的 attr_logits 应为 [5, 4]，"
                f"实际为 {tuple(attr_logits.shape)}"
            )

        f4_list.append(f4)
        graph_node_list.append(graph_nodes)
        attr_score_list.append(1.0 + torch.sigmoid(attr_logits).sum(dim=-1))

    if missing:
        raise KeyError(
            f"教师缓存里缺少 {len(missing)} 张图, 前几个: {missing[:5]}; "
            "请确认导出缓存覆盖当前训练集"
        )
    if outdated:
        raise KeyError(
            f"教师缓存有 {len(outdated)} 张图缺少 Grounded Two-Pass 所需字段，"
            f"前几个: {outdated[:5]}；请重新运行 sgin_teacher.py"
        )

    return (
        torch.stack(f4_list).to(dtype=dtype, device=device),
        torch.stack(graph_node_list).to(dtype=dtype, device=device),
        torch.stack(attr_score_list).to(dtype=dtype, device=device),
    )


def main():
    parser = argparse.ArgumentParser(description='导出 SGIN 教师缓存')
    _HERE = os.path.dirname(os.path.abspath(__file__))
    parser.add_argument('--sgin-root', default=os.path.join(_HERE, 'SGIN'))
    parser.add_argument('--checkpoint', default='/workspace/ckpt/_model_tavar_geye37_nossl_Fold020260308_133317_best_expert.pth')
    parser.add_argument('--csv', default='/workspace/data/csv_data/all.csv')
    parser.add_argument('--img-dir', default='/workspace/data/unpack_5be0a/alter_sketch1')
    parser.add_argument('--out', default='/workspace/cache/sgin_teacher_fold0.pt')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--limit', type=int, default=None,
                        help='只导出前 N 张, 用于冒烟测试')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    export(
        sgin_root=args.sgin_root,
        checkpoint_path=args.checkpoint,
        csv_path=args.csv,
        img_dir=args.img_dir,
        out_path=args.out,
        device=args.device,
        batch_size=args.batch_size,
        limit=args.limit,
    )


if __name__ == '__main__':
    main()
