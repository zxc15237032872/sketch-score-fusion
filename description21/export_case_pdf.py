"""Render complete, untruncated case inference artifacts to a vector PDF."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader

LABELS = ['艺术感染力', '构图', '细节与质感', '光影', '结构']
BLUE = colors.HexColor('#176A9B')
ORANGE = colors.HexColor('#C26729')
INK = colors.HexColor('#203347')
GRAY = colors.HexColor('#64748B')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--font', default='C:/Windows/Fonts/simsun.ttc')
    cli = parser.parse_args()
    root = Path(cli.data)
    cases = json.loads((root/'cases.json').read_text(encoding='utf-8'))
    provenance = json.loads((root/'provenance.json').read_text(encoding='utf-8'))
    assert len(cases) == 10 and all(len(case['tags']) == 25 for case in cases)
    assert provenance['epoch'] == 10 and not provenance['reference_text_used_as_input']
    assert provenance['sgin_digest_before'] == provenance['sgin_digest_after']
    pdfmetrics.registerFont(TTFont('CaseCJK', cli.font, subfontIndex=0))
    output = Path(cli.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(output), pagesize=landscape(A4), pageCompression=1)
    pdf.setTitle('Epoch10 素描评分与缺陷描述：10图完整案例')
    pdf.setAuthor('SGIN + Qwen experiment report')
    width, height = landscape(A4)
    page_count = 0
    style = ParagraphStyle('body', fontName='CaseCJK', fontSize=10.2, leading=15,
                           textColor=INK, wordWrap='CJK', spaceAfter=0)
    small = ParagraphStyle('small', parent=style, fontSize=9, leading=13)
    title = ParagraphStyle('title', parent=style, fontSize=11, leading=16)

    def text(x, y, value, size=10, color=INK):
        pdf.setFont('CaseCJK', size)
        pdf.setFillColor(color)
        pdf.drawString(x, y, str(value))

    def paragraph(value, x, y, w, chosen=style):
        p = Paragraph(value, chosen)
        _, h = p.wrap(w, 10000)
        p.drawOn(pdf, x, y-h)
        return h

    def footer(label):
        nonlocal page_count
        page_count += 1
        pdf.setStrokeColor(colors.HexColor('#CBD5E1'))
        pdf.line(30, 32, width-30, 32)
        text(30, 18, label, 8, GRAY)
        text(width-85, 18, f'第 {page_count} 页', 8, GRAY)

    def radar(case):
        cx, cy, radius = 683, 140, 77
        angles = [math.pi/2-2*math.pi*i/5 for i in range(5)]

        def polygon(values, stroke, fill=None, dash=None):
            path = pdf.beginPath()
            for i, (v, a) in enumerate(zip(values, angles)):
                x, y = cx+radius*v/5*math.cos(a), cy+radius*v/5*math.sin(a)
                (path.moveTo if i == 0 else path.lineTo)(x, y)
            path.close()
            pdf.setStrokeColor(stroke)
            pdf.setFillColor(fill or colors.white)
            pdf.setDash(dash or [])
            pdf.drawPath(path, stroke=1, fill=bool(fill))
            pdf.setDash([])

        pdf.setLineWidth(.5)
        for level in range(1, 6):
            polygon([level]*5, colors.HexColor('#CFD8E3'))
            text(cx+4, cy+radius*level/5-3, level, 7, GRAY)
        for label, angle in zip(LABELS, angles):
            pdf.setStrokeColor(colors.HexColor('#CFD8E3'))
            pdf.line(cx, cy, cx+radius*math.cos(angle), cy+radius*math.sin(angle))
            lx, ly = cx+(radius+24)*math.cos(angle), cy+(radius+20)*math.sin(angle)
            pdf.setFont('CaseCJK', 9)
            pdf.setFillColor(INK)
            pdf.drawCentredString(lx, ly, label)
        pdf.setLineWidth(1.8)
        polygon(case['attributes_gt'], BLUE, dash=[4, 2])
        polygon(case['attributes_ordinal'], ORANGE)
        pdf.setFillColor(BLUE)
        pdf.rect(586, 42, 10, 3, stroke=0, fill=1)
        text(601, 40, '真实等级', 9, BLUE)
        pdf.setFillColor(ORANGE)
        pdf.rect(680, 42, 10, 3, stroke=0, fill=1)
        text(695, 40, 'SGIN预测', 9, ORANGE)

    def right_panel(case):
        pdf.setFillColor(colors.HexColor('#F4F7FA'))
        pdf.roundRect(551, 36, 262, 490, 6, fill=1, stroke=0)
        image = ImageReader(str(root/case['image']))
        iw, ih = image.getSize()
        scale = min(210/iw, 160/ih)
        dw, dh = iw*scale, ih*scale
        pdf.drawImage(image, 682-dw/2, 356+(160-dh)/2, dw, dh)
        text(569, 340, f'总分：真实 {case["total_gt"]:.2f}  /  预测 {case["total_pred"]:.2f}', 10)
        text(570, 319, '属性（1-5级）', 9, GRAY)
        text(707, 319, '真实 / 预测', 9, GRAY)
        for i, label in enumerate(LABELS):
            y = 303-i*14
            text(570, y, label, 9)
            text(721, y, f'{int(case["attributes_gt"][i])} / {int(case["attributes_ordinal"][i])}', 9)
        radar(case)

    text(30, height-48, 'Epoch10 素描评分与缺陷描述', 22)
    text(30, height-75, '10张验证图片 · 每图25项 · 共250组完整参考/预测描述', 13, BLUE)
    y = height-112
    for value in [
        '模型：冻结SGIN分支累计epoch10的 last 权重；不是按评分联合指标选择的epoch2 best。',
        '数据：Fold0（第一折）、seed42；从268张验证图的排序名单中固定随机抽取10张，不按预测好坏筛选。',
        '评分：最终分数来自原SGIN评分头。雷达图使用五属性原生序数等级（1-5），总分单独列示。',
        '文本：参考描述来自原002标注CSV；预测描述为Qwen贪心生成，最多128个新token，原文完整展示。',
        '输入隔离：真实分数、参考描述和缺陷标签不作为推理输入。分类概率与生成描述可能不一致。',
        '核验：本次10图分数逐图回放核对epoch10验证记录；SGIN参数及缓冲区哈希推理前后相同。',
        '阅读：每张图允许跨页，右侧重复图片、属性分数和雷达图；左侧按原Tag顺序展示全部25项。',
        '这10张图片用于定性展示，不代替全验证集指标，也不自动证明描述可靠或语言反馈提高评分。',
    ]:
        y -= paragraph(escape(value), 30, y, 780, style)+8
    y -= 10
    text(30, y, '案例索引', 12, BLUE)
    y -= 24
    for case in cases:
        text(30, y, f'{case["case_index"]:02d}  {case["image_name"]}', 9)
        text(560, y, f'总分 {case["total_gt"]:.2f} → {case["total_pred"]:.2f}', 9)
        y -= 17
    footer('设置与来源说明 | 生成结果原文展示，包含匹配与不匹配案例')
    pdf.showPage()

    layout = []
    for case in cases:
        blocks = []
        for index, tag in enumerate(case['tags'], 1):
            has_defect = '存在缺陷' if tag['has_defect'] >= .5 else '无该项缺陷'
            probability = tag['predicted_defect_probability']
            content = [
                (f'{index:02d}  {escape(tag["dimension"])} / {escape(tag["tag"])}', title),
                (f'<font color="#176A9B">参考描述：</font>{escape(tag["reference_text"])}', style),
                (f'<font color="#C26729">预测描述：</font>{escape(tag["generated_text"]) or "（空输出）"}', style),
                (f'标注：{has_defect}；分类头缺陷概率：{probability:.3f}（非文本质量分）', small),
            ]
            prepared = [(Paragraph(value, sty), sty) for value, sty in content]
            total = sum(p.wrap(500, 10000)[1]+3 for p, _ in prepared)+13
            if total > 460:
                raise ValueError('One Tag block exceeds a page; add paragraph-level pagination')
            blocks.append((index, prepared, total))
        groups, group, used = [], [], 0
        for block in blocks:
            if group and used+block[2] > 460:
                groups.append(group)
                group, used = [], 0
            group.append(block)
            used += block[2]
        if group:
            groups.append(group)
        for subpage, group in enumerate(groups, 1):
            text(30, height-33, f'案例 {case["case_index"]:02d} | {case["image_name"]}', 15)
            text(30, height-55, f'Epoch10 · Fold0 · 本图第{subpage}/{len(groups)}页 · Tag {group[0][0]:02d}-{group[-1][0]:02d}/25', 9, GRAY)
            right_panel(case)
            y = 520
            for index, prepared, _ in group:
                for p, _ in prepared:
                    _, h = p.wrap(500, 10000)
                    p.drawOn(pdf, 30, y-h)
                    y -= h+3
                y -= 6
                pdf.setStrokeColor(colors.HexColor('#DCE3EB'))
                pdf.setLineWidth(.4)
                pdf.line(30, y, 530, y)
                y -= 7
            assert y >= 42, f'Content clipped at y={y}'
            layout.append(dict(case_index=case['case_index'], page=page_count+1,
                               tags=[block[0] for block in group], bottom_y=y))
            footer('参考描述仅用于对照；预测描述未人工改写 | 五属性整数等级与总分分别展示')
            pdf.showPage()
    pdf.save()
    assert sum(len(page['tags']) for page in layout) == 250
    output.with_suffix('.layout.json').write_text(json.dumps(layout, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'pdf': str(output.resolve()), 'pages': page_count, 'images': len(cases), 'tags': 250}))


if __name__ == '__main__':
    main()
