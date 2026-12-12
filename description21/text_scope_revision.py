"""Versioned repair of negative-answer scope; never changes scores or labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

POLICY = 'negative_tag_scope_v3'
SUBJECTS = {
    '头顶天': '头顶留白', '动态僵硬': '人物动态', '空间感缺失': '空间感表现',
    '极大极小': '主体与画幅的比例', '视觉留白不足': '视觉留白',
    '头发明暗处理欠佳': '头发明暗处理', '明暗交界线处理欠佳': '明暗交界线处理',
    '脖子明暗处理欠佳': '脖子明暗处理', '色调没有拉开': '色调层次区分',
    '衣服明暗处理欠佳': '衣服明暗处理', '整体明暗不一致': '整体明暗一致性',
    '嘴部质感塑造欠佳': '嘴部质感塑造', '眼睛质感塑造欠佳': '眼睛质感塑造',
    '耳朵质感塑造欠佳': '耳朵质感塑造', '鼻子质感塑造欠佳': '鼻子质感塑造',
    '颧骨质感塑造欠佳': '颧骨质感塑造', '轮廓线质感塑造欠佳': '轮廓线质感塑造',
    '整体质感塑造欠佳': '整体质感塑造', '画面质感塑造欠佳': '画面质感塑造',
    '头部结构把控不准': '头部结构', '嘴部结构把控不准': '嘴部结构',
    '眼睛结构把控不准': '眼睛结构', '鼻子结构把控不准': '鼻子结构',
    '耳朵结构把控不准': '耳朵结构', '脸部轮廓把控不准': '脸部轮廓结构',
}
NEGATIVE_TEMPLATES = (
    '未观察到明显的{s}问题。', '没有发现明显的{s}问题。', '未见明显的{s}问题。',
    '针对{s}，未发现明显问题。', '就{s}而言，未观察到明显问题。',
    '当前未发现明显的{s}问题。', '在{s}方面，未见明显问题。',
    '对{s}进行观察，未发现明显问题。', '未观察到{s}方面的明显问题。',
    '目前未见{s}方面的明显问题。', '检查{s}时，未发现明显问题。',
    '关于{s}，暂未发现明显问题。', '从{s}来看，未观察到明显问题。',
    '本项{s}检查未见明显问题。', '对当前的{s}，未观察到明显问题。',
    '未发现{s}存在明显问题。', '对于{s}这一项，未见明显问题。',
    '在本项检查中，未发现明显的{s}问题。', '当前观察未见明显的{s}问题。',
    '此次检查未观察到明显的{s}问题。',
)


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)


def revised_rows(fields, rows):
    required = {'图像名称', 'dimension', 'tag', 'has_defect', 'target_text'}
    if not required.issubset(fields):
        raise ValueError('缺少文本范围修正所需字段')
    families = defaultdict(set)
    for row in rows:
        if row['tag'] not in SUBJECTS or row['has_defect'] not in ('0', '1'):
            raise ValueError('存在未知Tag或非二元标签')
        if row['has_defect'] == '0':
            families[row['dimension']].add(row['target_text'])
    if any(len(texts) != len(NEGATIVE_TEMPLATES) for texts in families.values()):
        raise ValueError('v3策略要求每维度原负例20种句式；新数据需另设版本')
    indexes = {d: {text: i for i, text in enumerate(sorted(texts))} for d, texts in families.items()}
    output = []
    for row in rows:
        new = dict(row)
        if row['has_defect'] == '0':
            template = NEGATIVE_TEMPLATES[indexes[row['dimension']][row['target_text']]]
            new['target_text'] = template.format(s=SUBJECTS[row['tag']])
        output.append(new)
    return output


def validate_revision(source, target):
    fields, before = read_rows(source)
    new_fields, after = read_rows(target)
    expected = revised_rows(fields, before)
    if new_fields != fields or after != expected:
        raise ValueError('v3数据不是原数据的确定性负例范围修正；禁止改变分数、标签、顺序或阳性文本')
    return {'policy': POLICY, 'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            'target_sha256': hashlib.sha256(Path(target).read_bytes()).hexdigest(),
            'rows': len(before), 'images': len({r['图像名称'] for r in before}),
            'changed_negative_rows': sum(a['target_text'] != b['target_text'] for a, b in zip(before, after)),
            'positive_rows_unchanged': sum(r['has_defect'] == '1' for r in before),
            'other_columns_and_order_unchanged': True}


def build_revision(source, target, audit):
    source, target, audit = map(Path, (source, target, audit))
    if source.resolve() == target.resolve():
        raise ValueError('不得覆盖原数据')
    fields, before = read_rows(source)
    after = revised_rows(fields, before)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fields, lineterminator='\n')
    writer.writeheader(); writer.writerows(after)
    payload = buffer.getvalue().encode('utf-8-sig')
    if target.exists() and target.read_bytes() != payload:
        raise FileExistsError('目标已存在且内容不同，不覆盖：' + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(payload)
    record = validate_revision(source, target)
    record.update(source=str(source), target=str(target),
                  changed_by_dimension=dict(Counter(r['dimension'] for r in before if r['has_defect'] == '0')),
                  unique_text_before=len({r['target_text'] for r in before}),
                  unique_text_after=len({r['target_text'] for r in after}),
                  limitation='Rule-based scope repair, not new expert image annotation.')
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True); parser.add_argument('--output', required=True)
    parser.add_argument('--audit', required=True)
    args = parser.parse_args()
    print(json.dumps(build_revision(args.source, args.output, args.audit), ensure_ascii=False))
