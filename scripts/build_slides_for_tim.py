"""Builds sbatch/presentation/slides_for_tim.pptx from the notes, the figures and the numbers of the final model.

Run with the system python3 (python-pptx): python3 scripts/build_slides_for_tim.py
"""
import os
from PIL import ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

DIR = 'sbatch/presentation'
NAVY, ORANGE, GREY, LIGHT = '1B1F3B', 'C2410C', '5A6072', 'EEF0F7'
PALE_OR, MID, WHITE, SOFT = 'FBE5D8', '8A93B2', 'FFFFFF', 'C9CEE6'
HEAD, BODY = 'Cambria', 'Calibri'
W, H = 13.333, 7.5
MX = 0.6

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
LAYOUT = prs.slide_layouts[5]       # title only, so every slide has a real title
warnings = []
_ttf = '/home/denis93/anaconda3/envs/wagglenet/lib/python3.1/site-packages/matplotlib/mpl-data/fonts/ttf/'
_font_path = _ttf + 'DejaVuSans.ttf' if os.path.exists(_ttf + 'DejaVuSans.ttf') else None
_bold = [_ttf + 'DejaVuSans-Bold.ttf']


def rgb(h):
    return RGBColor.from_string(h)


def est_height(text, w_in, size, bold=False):
    """rough text height in inches. DejaVu is wider than Calibri, so 0.84 x its width is used"""
    if _font_path is None:
        return 0
    font = ImageFont.truetype(_bold[0] if (bold and _bold) else _font_path, 100)
    lines = 0
    for para in text.split('\n'):
        words, cur, n = para.split(' '), '', 1
        for word in words:
            t = (cur + ' ' + word).strip()
            if font.getlength(t) * 0.84 * size / 100 / 72 > w_in:
                n += 1
                cur = word
            else:
                cur = t
        lines += n
    return lines * size * 1.2 / 72


def check(tag, text, w_in, h_in, size, bold=False):
    need = est_height(text, w_in - 0.2, size, bold)
    if need > h_in:
        warnings.append(f'{tag}: needs {need:.2f} in, box {h_in:.2f} in: {text[:50]!r}')


def new_slide(title, dark=False, notes=None):
    s = prs.slides.add_slide(LAYOUT)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(NAVY if dark else WHITE)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(MX), Inches(0.4), Inches(W - 2 * MX), Inches(0.9)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.text = title
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    f = p.runs[0].font
    f.name, f.size, f.bold = HEAD, Pt(32), True
    f.color.rgb = rgb(WHITE if dark else NAVY)
    check('title', title, W - 2 * MX, 0.9, 32, True)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    n = len(prs.slides)
    if not dark and n > 1:
        text(s, W - 1.3, 7.05, 0.7, 0.3, str(n), 12, GREY, align=PP_ALIGN.RIGHT)
    return s


def text(s, x, y, w, h, content, size=16, color=NAVY, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, bullets=False, space=6, name=None):
    """content: a string or a list of paragraphs; a paragraph is a string or a list of (text, {bold, color}) runs"""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.margin_top = tf.margin_bottom = Inches(0.05)
    paras = content if isinstance(content, list) else [content]
    flat = []
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        runs = para if isinstance(para, list) else [(para, {})]
        line = ''
        for rt, o in runs:
            r = p.add_run()
            r.text = rt
            r.font.name = o.get('font', font)
            r.font.size = Pt(o.get('size', size))
            r.font.bold = o.get('bold', bold)
            r.font.color.rgb = rgb(o.get('color', color))
            line += rt
        if bullets:
            _bullet(p)
        flat.append(line)
    check('text', '\n'.join(flat), w - (0.3 if bullets else 0), h, size, bold)
    return tb


def _bullet(p):
    from lxml import etree
    pPr = p._p.get_or_add_pPr()
    pPr.set('marL', str(Inches(0.28)))
    pPr.set('indent', str(-Inches(0.28)))
    for tag in ('a:buNone', 'a:buChar'):
        for e in pPr.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}' + tag.split(':')[1]):
            pPr.remove(e)
    bu = etree.SubElement(pPr, '{http://schemas.openxmlformats.org/drawingml/2006/main}buChar')
    bu.set('char', '•')


def card(s, x, y, w, h, fill=LIGHT, line=None, radius=0.06, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if line:
        sh.line.color.rgb = rgb(line)
        sh.line.width = Pt(1.5)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def stat(s, x, y, w, h, big, label, fill=LIGHT, big_color=NAVY, label_color=GREY, big_size=48, label_size=14):
    card(s, x, y, w, h, fill)
    text(s, x + 0.1, y + 0.12, w - 0.2, h * 0.5, big, big_size, big_color, True, HEAD, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(s, x + 0.1, y + h * 0.58, w - 0.2, h * 0.4, label, label_size, label_color, align=PP_ALIGN.CENTER)


def picture(s, name, x, y, w=None, h=None):
    return s.shapes.add_picture(os.path.join(DIR, name), Inches(x), Inches(y),
                                Inches(w) if w else None, Inches(h) if h else None)


# ---------------------------------------------------------------- video autoplay (start automatically, loop)
from lxml import etree
P_NS = 'http://schemas.openxmlformats.org/presentationml/2006/main'


def autoplay(slide, movies):
    """Videos start by themselves when the slide opens and loop (PowerPoint: Start automatically, Loop until stopped)."""
    calls, nodes, n = [], [], 5
    for k, m in enumerate(movies):
        spid, a, b = m.shape_id, n, n + 1
        calls.append(f'<p:par><p:cTn id="{a}" presetID="1" presetClass="mediacall" presetSubtype="0" fill="hold" nodeType="{"afterEffect" if k == 0 else "withEffect"}">'
                     f'<p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst><p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr>'
                     f'<p:cTn id="{b}" dur="1" fill="hold"/><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd></p:childTnLst></p:cTn></p:par>')
        nodes.append(f'<p:video><p:cMediaNode vol="0" showWhenStopped="0"><p:cTn id="{n + 2}" repeatCount="indefinite" fill="hold" display="0">'
                     f'<p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="{a}"/></p:cond></p:stCondLst>'
                     f'<p:endSync evt="end" delay="0"><p:rtn val="all"/></p:endSync></p:cTn><p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cMediaNode></p:video>')
        n += 3
    xml = (f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst>'
           '<p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst>'
           '<p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>'
           '<p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>' + ''.join(calls) +
           '</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn>'
           '<p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
           '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
           + ''.join(nodes) + '</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>')
    slide._element.append(etree.fromstring(xml))



def table(s, x, y, col_w, rows, row_h=0.6, size=14, header_fill=NAVY, highlight=None, first_col_bold=True):
    shape = s.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * len(rows)))
    t = shape.table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h if i else 0.5)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = rgb(header_fill)
            elif highlight == i:
                c.fill.fore_color.rgb = rgb(PALE_OR)
            else:
                c.fill.fore_color.rgb = rgb(LIGHT if i % 2 == 0 else WHITE)
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(0.04)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = val
            for p in tf.paragraphs:
                for r in p.runs:
                    r.font.name = BODY
                    r.font.size = Pt(size)
                    r.font.bold = (i == 0) or (j == 0 and first_col_bold) or (highlight == i)
                    r.font.color.rgb = rgb(WHITE if i == 0 else NAVY)
            if i:
                check(f'table r{i}c{j}', val, col_w[j], row_h, size, j == 0)
    return t


def chart_style(ch, size=12):
    ch.font.size = Pt(size)
    ch.font.name = BODY
    ch.font.color.rgb = rgb(NAVY)


# ---------------------------------------------------------------- 1 title
s = new_slide('WaggleNet', dark=True,
              notes='Five parts: model, loss, data, post-processing, results. Roughly 1.5 minutes per slide.')
s.shapes.title.top, s.shapes.title.height = Inches(2.3), Inches(1.3)
s.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(54)
text(s, MX, 3.7, 11, 0.8, 'End-to-End Video Based Action Detection of Honey Bee Waggle Dances', 24, SOFT)
for k, name in enumerate(['Model', 'Loss', 'Data', 'Post-processing', 'Results']):
    x = MX + k * 2.45
    card(s, x, 5.2, 2.25, 0.8, NAVY, ORANGE, 0.3)
    text(s, x, 5.2, 2.25, 0.8, f'{k + 1}  {name}', 16, WHITE, True, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)

# ---------------------------------------------------------------- 2 overview
s = new_slide('Where we are now', notes='Old number is what the first runs logged. It is not a fair comparison, see the results part.')
stats = [('≈ 0.29', 'crop mAP of the old loss (logged in the run)', LIGHT, NAVY),
         ('0.60', 'crop mAP now', LIGHT, NAVY),
         ('0.57', 'full frame on the crop windows (main result)', PALE_OR, ORANGE),
         ('0.43', 'whole video (a lower bound)', LIGHT, NAVY)]
for k, (big, lab, fill, col) in enumerate(stats):
    stat(s, MX + k * 3.05, 1.45, 2.85, 1.9, big, lab, fill, col)
rows = [('1  Model', 'layer4, 3D GELAN-PAN neck, BatchNorm, temporal positional encoding, binary classification (0 / 1) per frame: is a bee waggling in frame f?'),
        ('2  Loss', 'YOLO-style confidence, faded loss weights near a target cell, all waggle runs are positives'),
        ('3  Data', 'label and duplicate fixes, 20 % empty windows, bee length per lab, reviewed validation set'),
        ('4  Post-processing', 'no overlap averaging, bee table, union boundary, minimum run length 0.2 s'),
        ('5  Results', 'crops, full frame on the crop windows, whole video, per lab')]
ys, hs = [3.55, 4.4, 4.99, 5.58, 6.17], [0.8, 0.55, 0.55, 0.55, 0.55]
for k, (a, b) in enumerate(rows):
    text(s, MX, ys[k], 2.6, hs[k], a, 16, ORANGE, True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, MX + 2.7, ys[k], 9.4, hs[k], b, 16, NAVY, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 3 architecture
s = new_slide('Model: backbone, new neck, three heads',
              notes='Red star = new since the first model. Input is 3 x 16 x 224 x 224 (channels, frames, height, width); the example is a real Berlin validation window with the detection of the model drawn on. Numbers in the boxes are channels x time steps x height x width of the feature map after that stage. Output is a 28 x 28 grid with one detection per cell.')
picture(s, 'architecture.png', (W - 10.4) / 2, 1.4, w=10.4)

# ---------------------------------------------------------------- 4 model table
s = new_slide('Model: what is new compared with the first model',
              notes='Compare with the first model row by row.')
table(s, MX, 1.5, [2.3, 4.0, 5.8], [
    ['', 'First model', 'Now'],
    ['Backbone', 'R(2+1)D-18 up to layer3', 'with layer4 (+ 23.5 M parameters), Kinetics-pretrained'],
    ['Neck', 'none', 'SPPELAN3D + 3D GELAN-PAN after layer4 (merges layer2, layer3 and layer4 features), + 3.0 M parameters'],
    ['Norm after backbone', 'GroupNorm', 'BatchNorm (a cell output no longer depends on the input size)'],
    ['Heads', 'transformer over the time steps, cross-attention', 'same, plus a learned temporal positional encoding in front of every head'],
    ['Time output', 'start and end (2 values)', 'binary classification (0 / 1) per frame: is a bee waggling in frame f? (16 logits)'],
    ['Parameters', '15.8 M', '42.3 M (+ 26.5 M: layer4 23.5 M, neck 2.3 M, SPPELAN3D 0.7 M)'],
], row_h=0.72)

# ---------------------------------------------------------------- 5 old loss
s = new_slide('Old loss: target cells counted 470,000 times more',
              notes='Per cell: lambda_obj 12 on the mean over target cells, lambda_noobj 0.02 on the mean over empty cells. There are about 780 empty cells per target cell, so 12 / 0.02 x 780 is about 470,000.')
picture(s, 'loss_old.png', 0.45, 1.4, h=5.1)
text(s, 6.4, 1.45, 6.4, 5.0, [
    [('One target per crop. ', {'bold': True}), ('Only one waggle run is marked, other annotated runs count as empty cells.', {})],
    [('Weights 12 and 0.02, each a mean. ', {'bold': True}),
     ('Per cell, a target cell counted ((28 × 28 − 1) × 12) / 0.02 = 469,800 ≈ 470,000 times an empty cell (one target cell per window).', {})],
    [('The confidence saturated. ', {'bold': True}), ('98.6 % of the top crop detections had confidence ≥ 0.99, in full frames all of them, with or without a waggle run.', {})],
    [('Time as start and end ', {'bold': True}), ('with a squared error.', {})],
], 18, NAVY, bullets=True, space=14)
card(s, MX - 0.15, 6.55, W - 2 * MX + 0.3, 0.55, LIGHT)
text(s, MX - 0.05, 6.55, W - 2 * MX + 0.1, 0.55, [[
    ('Notation: ', {'bold': True}),
    ('i = grid cell (28 × 28). Indicator obj / noobj = 1 if cell i is a target / empty cell, N = number of such cells. '
     'C = confidence, BCE = binary cross-entropy. (x, y) = position in the cell, d = direction, (s, e) = start and end of the run; a hat means the prediction.', {})]],
    11, GREY, anchor=MSO_ANCHOR.MIDDLE, space=0)

# ---------------------------------------------------------------- 6 new loss
s = new_slide('New loss: YOLO confidence, fading, frame time',
              notes='Orange = changed. Position and direction are unchanged.')
picture(s, 'loss_new.png', 0.45, 1.4, h=5.0)
text(s, 6.5, 1.45, 6.3, 5.0, [
    [('Confidence as in YOLOv8/v9: ', {'bold': True, 'color': ORANGE}), ('BCE over all cells divided by the number of target cells, no separate empty-cell weight.', {})],
    [('Faded loss weights: ', {'bold': True, 'color': ORANGE}), ('empty cells next to a target cell are punished less. Their label stays 0, only the weight fades.', {})],
    [('Time per frame: ', {'bold': True, 'color': ORANGE}), ('binary classification (0 / 1) for each of the 16 frames (is a bee waggling in frame f?) instead of start and end.', {})],
    [('Multi-target: ', {'bold': True, 'color': ORANGE}), ('every annotated waggle run is a positive.', {})],
    [('Position and direction ', {'bold': True}), ('are unchanged.', {})],
], 18, NAVY, bullets=True, space=12)
card(s, MX - 0.15, 6.45, W - 2 * MX + 0.3, 0.65, LIGHT)
text(s, MX - 0.05, 6.45, W - 2 * MX + 0.1, 0.65, [[
    ('Notation: ', {'bold': True}),
    ('i = grid cell (28 × 28), N_obj = number of target cells, C = confidence, BCE = binary cross-entropy, g = confidence gain (0.5), '
     'w(i) = loss weight of cell i, fade(i) = Gaussian fade of the distance δ between cell i and the target cell, i.e. the cell of the annotated waggle run (formula below the equations), (x, y) = position in the cell, d = direction, hat = prediction, '
     'p(i,f) and y(i,f) = predicted probability and target (1 = waggling) of frame f of 16.', {})]],
    11, GREY, anchor=MSO_ANCHOR.MIDDLE, space=0)

# ---------------------------------------------------------------- 7 fade
s = new_slide('Faded loss weights: cells next to the bee are not wrong',
              notes='Left: the old weights, every empty cell has weight 1. Middle: faded weights (the label stays 0, only its weight changes). Right: the weight as a function of the distance to the target cell, for the smallest and the largest radius. Generated with the real loss code.')
picture(s, 'fade_vs_nofade.png', (W - 10.2) / 2, 1.35, w=10.2)
text(s, MX, 5.7, W - 2 * MX, 1.3, [
    [('w = (1 − fade)⁴ ', {'bold': True}),
     ('for an empty cell, with fade = exp(−δ² / (2 (r/2)²)) for δ ≤ r and 0 beyond. δ = Euclidean distance in grid cells between the empty cell and the target cell (the cell of the annotated waggle run). The target cell keeps w = 1.', {})],
    [('r = 0.5 × bee length in px / 8 px per cell, ', {'bold': True}),
     ('kept between 1 and 3 cells (bee length per lab).', {})],
    [('Example r = 3: ', {'bold': True}),
     ('w = 0.002, 0.12, 0.56 at δ = 1, 2, 3 and 1 from δ = 4.  Confidence loss = g · Σ w · BCE / N_obj, g = 0.5.', {})],
], 14, NAVY, space=4)

# ---------------------------------------------------------------- 8 multi target
s = new_slide('Multi-target: all annotated bees are positives',
              notes='18 % of the training windows show a second annotated run at the same time. The old loss punished the model for detecting them.')
card(s, MX, 1.5, 5.95, 2.5, LIGHT)
text(s, MX + 0.2, 1.6, 5.55, 0.5, 'Old', 20, GREY, True, HEAD)
text(s, MX + 0.2, 2.15, 5.55, 1.8, 'One waggle run per crop. A second annotated run in the same window was trained as an empty cell.', 18, NAVY)
card(s, MX + 6.15, 1.5, 5.95, 2.5, PALE_OR)
text(s, MX + 6.35, 1.6, 5.55, 0.5, 'New', 20, ORANGE, True, HEAD)
text(s, MX + 6.35, 2.15, 5.55, 1.8, 'Every annotated waggle run in the crop is a positive. The number of positives counts all of them.', 18, NAVY)
for k, (big, lab) in enumerate([('18 %', 'of all training windows show a second annotated run'),
                                ('34 %', 'of the Sharoni windows'), ('25 %', 'of the Bristol windows')]):
    stat(s, MX + k * 4.07, 4.4, 3.95, 2.3, big, lab, LIGHT, ORANGE, big_size=54, label_size=16)

# ---------------------------------------------------------------- 9 data fixes
s = new_slide('Data: errors we found and fixed',
              notes='Old runs were tested on videos they had seen in training (Berlin copies, shared Nieh videos), so their numbers were too high. The new numbers are on the cleaned data.')
table(s, MX, 1.4, [2.2, 5.1, 4.8], [
    ['Topic', 'What was wrong', 'What we did'],
    ['Berlin 2024 labels', 'Rotated twice by the converter: 32 % of Berlin training and 73 % of Berlin test windows',
     'Converter fixed, 12,186 rows corrected, crop cache rebuilt'],
    ['Duplicate Berlin recordings', '77 numbered recordings are copies of berlin2024; 14 pairs split train / test (93 % of Berlin test windows)',
     '77 copies removed; training windows that show test footage skipped (2,468)'],
    ['Nieh shared videos', '517 annotation names show only 223 videos; 51 videos mixed train and test (654 of 1,973 test runs)',
     'Names that share a video all go to training'],
    ['Bad training annotations', 'Off-screen run, runs without direction, impossible tracks, Nieh timing errors',
     '876 runs excluded from training (240 + 636 after the Nieh review)'],
    ['Crop position', 'Bug in the validation crop origin: 155,303 of 159,324 windows misplaced in two logged runs',
     'Fixed and checked on pixels'],
], row_h=1.0, size=14)

# ---------------------------------------------------------------- 10 data added
s = new_slide('Data: what we added and reviewed',
              notes='Bee length per lab comes from a comb search; it sets the fading radius and the clustering radius.')
cards = [('All waggle runs', 'Every annotated waggle run in a crop is marked, not only one.'),
         ('20 % random windows', 'per lab: empty comb and off-centre runs. Before, every training window contained a waggle run.'),
         ('Bee length per lab', 'Berlin 59 px, Bristol 40 px, Sharoni 36 px, Nieh 97 px (T1-T8) and 54 px (T9-T14). Used for fading and clustering.')]
for k, (a, b) in enumerate(cards):
    x = MX + k * 4.07
    card(s, x, 1.45, 3.95, 2.6, LIGHT)
    text(s, x + 0.15, 1.55, 3.65, 0.5, a, 20, ORANGE, True, HEAD)
    text(s, x + 0.15, 2.1, 3.65, 1.9, b, 16, NAVY)
text(s, MX, 4.3, W - 2 * MX, 0.5, 'Validation labels reviewed in the viewer', 20, NAVY, True, HEAD)
for k, (big, lab) in enumerate([('127', 'recordings reviewed (4 clips dropped, 7 runs ignored, 1 deleted)'),
                                ('+94', 'runs added in the review'),
                                ('+51', 'runs added from model suggestions'),
                                ('1,831', 'true runs in 123 labelled recordings (before: 1,780)')]):
    stat(s, MX + k * 3.05, 4.85, 2.85, 2.0, big, lab, LIGHT if k < 3 else PALE_OR, NAVY if k < 3 else ORANGE, big_size=40, label_size=14)

# ---------------------------------------------------------------- 11 post-processing steps
s = new_slide('Post-processing: detections become waggle runs',
              notes='Overlap averaging averaged detections of neighbouring windows in the same cell and glued separate runs together. Full frame mAP was 0.36 with it, 0.57 without.')
steps = [('Map to the frame', 'Detections of every window go to frame coordinates. Full frame: 640 px, a window every 4 frames.'),
         ('Cluster windows', 'DBSCAN on position, time and direction. Radius in bee lengths of the lab.'),
         ('Merge each cluster', 'Mean position and direction, earliest start and latest end (union).'),
         ('Filter', 'Minimum run length 0.2 s. A final conf. thresh. (after clustering) is for reporting only.')]
for k, (a, b) in enumerate(steps):
    x = MX + k * 3.05
    card(s, x, 1.5, 2.85, 2.9, LIGHT)
    text(s, x + 0.1, 1.55, 2.65, 0.5, f'{k + 1}', 28, ORANGE, True, HEAD)
    text(s, x + 0.1, 2.1, 2.65, 0.5, a, 18, NAVY, True)
    text(s, x + 0.1, 2.65, 2.65, 1.7, b, 15, GREY)
text(s, MX, 4.65, W - 2 * MX, 0.5, 'What changed', 20, NAVY, True, HEAD)
text(s, MX, 5.15, W - 2 * MX, 1.8, [
    [('Overlap averaging off: ', {'bold': True}), ('full frame mAP 0.36 → 0.57.', {})],
    [('Bee table per lab ', {'bold': True}), ('instead of one fixed radius; union instead of mean for start and end.', {})],
    [('Tuned separately ', {'bold': True}), ('for crops, full frame and whole video on all 123 validation recordings, checked by tuning on one half and scoring on the other (next slide).', {})],
], 16, NAVY, bullets=True, space=6)

# ---------------------------------------------------------------- 12 settings
s = new_slide('Post-processing: settings and two new rules',
              notes='Held-out check: crop 0.595 / 0.597, full frame 0.581 / 0.555, whole video 0.40 / 0.39 on the two halves (fit on all 0.41; whole video rerun on 2026-12-23 with the corrected labels, 1,831 runs, no minimum run length and no final conf. thresh.). The settings in the config are fit on all 123 recordings. 0.2 s is the 5th percentile of the annotated run lengths.')
table(s, MX, 1.5, [2.9, 1.3, 1.5, 1.6], [
    ['Setting', 'Crop', 'Full frame', 'Whole video'],
    ['Temporal radius', '947 ms', '407 ms', '102 ms'],
    ['Conf. thresh. (before clustering)', '0.033', '0.0185', '0.064'],
    ['Min. detections per cluster', '2', '2', '3'],
    ['Direction threshold', '30°', '30°', '15°'],
    ['Radius in bee lengths', '1.02', '1.04', '1.94'],
], row_h=0.7)
text(s, MX, 5.8, 7.3, 1.0, 'Held-out check (tuned on one half, scored on the other): crop 0.595 / 0.597, full frame 0.581 / 0.555, whole video 0.40 / 0.39 mAP.', 15, GREY)
stat(s, 8.4, 1.5, 4.35, 2.55, '0.2 s', 'minimum run length (full frame, crop windows): mAP 0.565 → 0.567, recall 0.82 → 0.81, precision 0.28 → 0.39',
     PALE_OR, ORANGE, big_size=44, label_size=15)
stat(s, 8.4, 4.25, 4.35, 2.55, '10', 'max detections per window: no effect on mAP',
     LIGHT, NAVY, big_size=44, label_size=15)

# ---------------------------------------------------------------- 13 results table
s = new_slide('Results now: crops, full frame, whole video',
              notes='123 labelled validation recordings, corrected labels, epoch-5 checkpoint. mAP over waggle runs: position within 1 / 2 / 3 bee sizes, time IoU 0.3-0.7, direction 10 / 20 / 30 degrees.')
table(s, MX, 1.5, [5.6, 2.0, 2.0, 2.5], [
    ['View', 'mAP', 'Recall', 'Precision'],
    ['Crops (cut around the annotated bee, no conf. thresh.)', '0.602', '0.83', '0.64'],
    ['Full frame on the crop windows (no conf. thresh.)', '0.567', '0.81', '0.39'],
    ['Full frame on the crop windows, conf. thresh. 0.5', '0.559', '0.80', '0.63'],
    ['Whole video, conf. thresh. 0.3', '0.425', '0.77', '0.24'],
], row_h=0.72, highlight=2)
text(s, MX, 5.0, W - 2 * MX, 0.6,
     'Main result: full frame on the crop windows (highlighted). 123 labelled validation recordings, corrected labels, epoch-5 checkpoint. Minimum run length 0.2 s, at most 10 detections per window.', 14, GREY)
card(s, MX, 5.65, W - 2 * MX, 1.2, PALE_OR)
text(s, MX + 0.2, 5.65, W - 2 * MX - 0.4, 1.2,
     [[('Precision is a lower bound: ', {'bold': True, 'color': ORANGE}),
       ('a real waggle run that nobody annotated counts as a false positive. Reviewing the model suggestions added 51 true runs and raised the whole-video mAP by 0.025.', {})]],
     16, NAVY, anchor=MSO_ANCHOR.MIDDLE)

# ---------------------------------------------------------------- 14 per lab chart
s = new_slide('Results per lab (mAP, conf. thresh. 0.3)',
              notes='Nieh is close to the crop result in full frame. Berlin and Bristol lose most when the whole frame has to be searched.')
cd = CategoryChartData()
cd.categories = ['Nieh', 'Berlin', 'Sharoni', 'Bristol']
cd.add_series('Crops', (0.660, 0.473, 0.552, 0.526))
cd.add_series('Full frame, crop windows', (0.650, 0.302, 0.475, 0.311))
cd.add_series('Whole video', (0.442, 0.202, 0.326, 0.236))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(MX), Inches(1.4), Inches(W - 2 * MX), Inches(5.4), cd)
ch = gf.chart
chart_style(ch, 14)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
for ser, col in zip(ch.plots[0].series, (NAVY, ORANGE, MID)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(col)
pl = ch.plots[0]
pl.gap_width, pl.overlap = 60, -5
pl.has_data_labels = True
pl.data_labels.number_format, pl.data_labels.number_format_is_linked = '0.00', False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(13)
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 0.8, 0
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb('DDDFE8')
va.format.line.fill.background()
va.tick_labels.font.size = Pt(13)
ch.category_axis.tick_labels.font.size = Pt(15)

# ---------------------------------------------------------------- real time
s = new_slide('Real time: reading the video was the bottleneck',
              notes='Full-frame inference from the video file to the detections, one H100, fp16, stride 8 (60 fps needs 7.5 clips/s, one clip = 16 frames). Measured 2026-12-16 with the epoch-6 start/end checkpoint on 3 videos at 960 x 540 (scripts/realtime_pipeline.py); the final per-frame model has the same backbone and neck and was not re-measured. Full-frame mAP unchanged (0.1179 / 0.1179 / 0.1175 on the 3 videos). The model alone (plain / torch.compile / TensorRT) at 960 x 544: 12.6 / 21 / 38 clips/s. Cross-window clustering not timed.')
cd = CategoryChartData()
cd.categories = ['960 x 540', '1224 x 1024']
cd.add_series('Before', (54.4, 24.8))
cd.add_series('+ faster data loading', (98.4, 41.6))
cd.add_series('+ TensorRT', (281.6, 118.4))
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(MX), Inches(1.4), Inches(6.6), Inches(5.4), cd)
ch = gf.chart
chart_style(ch, 13)
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.TOP
ch.legend.include_in_layout = False
for ser, col in zip(ch.plots[0].series, (NAVY, MID, ORANGE)):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = rgb(col)
pl = ch.plots[0]
pl.gap_width, pl.overlap = 60, -5
pl.has_data_labels = True
pl.data_labels.number_format, pl.data_labels.number_format_is_linked = '0', False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(13)
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 300, 0
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb('DDDFE8')
va.format.line.fill.background()
va.has_title = True
va.axis_title.text_frame.text = 'video frames per second (fps)'
va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.category_axis.tick_labels.font.size = Pt(14)
text(s, 7.5, 1.4, W - 7.5 - MX, 5.5, [
    [('Data loading (the bottleneck): ', {'bold': True}), ('before, everything ran one step after the other: read a frame, grayscale with PIL and normalise on the CPU, then the model, so the GPU sat idle. Now the video is read in a second thread while the model runs, grayscale uses the faster cv2, and the frames go to the GPU as small integers (uint8) and are normalised there.', {})],
    [('TensorRT: ', {'bold': True}), ('NVIDIA inference compiler. It merges BatchNorm into the convolutions, fuses layers and runs them in fp16 with kernels picked for this GPU and input size. The model alone gets about 3x faster (960 x 544: 12.6 to 38 clips/s).', {})],
    [('Real time: ', {'bold': True}), ('fps = video frames processed per second (a new window every 8 frames). A 60 fps video needs 60 fps.', {})],
    [('Same detections: ', {'bold': True}), ('full-frame mAP unchanged. The engine is specific to the GPU and input size (about 6 min to compile). Measured on an H100 with the earlier start/end model, not re-measured for the final one.', {})],
], 15, NAVY, bullets=True, space=8)

# ---------------------------------------------------------------- 15 before
s = new_slide('Before: the logged mAP of each step',
              notes='These are the numbers logged in the training runs. They are not strictly comparable: older runs used a test set with leakage, the mean time boundary and uncorrected labels. The last bar is the final model with tuned post-processing, corrected labels and the union boundary.')
steps = [('First model (from scratch)', 0.160), ('+ Berlin labels fixed', 0.170), ('+ neck', 0.168),
         ('+ SPPELAN3D and GELAN-PAN', 0.296), ('+ temporal positional encoding', 0.323), ('+ YOLO loss, cleaned data', 0.289),
         ('+ faded loss weights', 0.367), ('+ BatchNorm, 20 % random windows', 0.440), ('+ per-frame time head', 0.486),
         ('Final, tuned post-processing', 0.602)]
cd = CategoryChartData()
cd.categories = [a for a, _ in steps]
cd.add_series('mAP', [b for _, b in steps])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(MX), Inches(1.4), Inches(8.0), Inches(5.5), cd)
ch = gf.chart
chart_style(ch, 13)
ch.has_legend = False
pl = ch.plots[0]
pl.gap_width = 45
pl.has_data_labels = True
pl.data_labels.number_format, pl.data_labels.number_format_is_linked = '0.00', False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.data_labels.font.size = Pt(13)
ser = pl.series[0]
for k in range(len(steps)):
    pt = ser.points[k]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(ORANGE if k == len(steps) - 1 else MID)
ch.category_axis.reverse_order = True
ch.category_axis.tick_labels.font.size = Pt(13)
va = ch.value_axis
va.maximum_scale, va.minimum_scale = 0.7, 0
va.tick_label_position = XL_TICK_LABEL_POSITION.HIGH      # keeps the numbers at the bottom with the reversed order
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = rgb('DDDFE8')
va.format.line.fill.background()
va.tick_labels.font.size = Pt(12)
card(s, 8.9, 1.5, 3.85, 5.3, PALE_OR)
text(s, 9.05, 1.6, 3.55, 0.5, 'Not strictly comparable', 18, ORANGE, True, HEAD)
text(s, 9.05, 2.2, 3.55, 4.5, [
    'Older runs were tested on videos they had seen in training.',
    'Older runs used the mean time boundary, now the union.',
    'Older runs used the uncorrected labels.',
    'Last bar: tuned post-processing on the corrected labels.',
], 15, NAVY, bullets=True, space=8)

# ---------------------------------------------------------------- 16 false positive next to an annotated run (video) (video)
import csv, glob
GH = 'sbatch/clips/berlin_fp_near_run'
clips = sorted(glob.glob(os.path.join(GH, '*.mp4')))
if clips:
    row = list(csv.DictReader(open(os.path.join(GH, 'index.csv'))))[0]
    s = new_slide('Berlin: a false positive next to an annotated run',
                  notes='Played at one third speed. Green: annotated run. Red: model runs. The false positive is a confident run at the same spot as an annotated run, a fraction of a second before or after it, often pointing the other way. In this example it is a real waggle run that nobody annotated. More clips are in sbatch/clips/berlin_fp_near_run.')
    side = 5.3
    mv = s.shapes.add_movie(clips[0], Inches(MX), Inches(1.45), Inches(side), Inches(side), poster_frame_image=clips[0][:-4] + '.png', mime_type='video/mp4')
    autoplay(s, [mv])
    when = 'before' if int(row['fp_start']) < int(row['true_start']) else 'after'
    text(s, MX + side + 0.5, 1.5, W - 2 * MX - side - 0.5, 4.9, [
        [('What to look for: ', {'bold': True}), (f"green is the annotated waggle run. Red is a model run at the same spot, {row['gap_s']} s {when} it, pointing {row['angle']} degrees the other way (confidence {row['conf']}).", {})],
        [('Missed annotation: ', {'bold': True}), (f"the red run is a real waggle run that nobody annotated, so it counts as a false positive. It is only {row['dist_px']} px from the annotated position.", {})],
        [('Berlin: ', {'bold': True}), ('288 of 302 confident false positives lie within 1 s of an annotated run at the same spot, 65 % point the other way. Not all of them need to be missed annotations: the other clips are still to be checked.', {})],
        [('Clip: ', {'bold': True}), ('one third speed, plays by itself and loops.', {})],
    ], 17, NAVY, bullets=True, space=10)
else:
    print('WARN no clips found, slide skipped')

# ---------------------------------------------------------------- 16 open points
s = new_slide('Open points and next steps',
              notes='Berlin: 288 of 302 confident false positives are within 1 s of an annotated run at the same spot, 187 of them (65 %) point the other way. At least the example on the previous slide is a missed annotation. Suppressing opposite runs lowered mAP, which fits: some of them are real runs.')
for k, (big, lab) in enumerate([('0.76 / 0.34', 'precision Nieh / Berlin (conf. thresh. 0.5)'),
                                ('65 %', 'of the Berlin false positives next to an annotated run point the other way'),
                                ('≈ 300', 'model-suggested runs to annotate (about 50 done, validation set only), then tune the post-processing again')]):
    stat(s, MX + k * 4.07, 1.5, 3.95, 2.3, big, lab, LIGHT if k < 2 else PALE_OR, NAVY if k < 2 else ORANGE, big_size=40, label_size=15)
text(s, MX, 4.2, W - 2 * MX, 2.7, [
    [('Berlin false positives: ', {'bold': True}), ('288 of 302 confident false positives lie within 1 s of an annotated run at the same spot, mostly pointing the other way (see the previous slide). At least some are missed annotations, so review the others before deciding whether it is a model or a label problem.', {})],
    [('More labels: ', {'bold': True}), ('annotate model suggestions (validation set only), then re-run the post-processing tuning. No retraining needed.', {})],
    [('Out-of-distribution test: ', {'bold': True}), ('Konstanz data (downloaded, not checked yet). Select the videos with the fewest missed annotations.', {})],
], 18, NAVY, bullets=True, space=12)

# ---------------------------------------------------------------- 18-21 one example per lab
from PIL import Image
EX = 'sbatch/presentation/examples'
for lab, name in (('berlin', 'Berlin'), ('bristol', 'Bristol'), ('sharoni', 'Sharoni'), ('nieh', 'Nieh')):
    if not os.path.exists(f'{EX}/{lab}_segment.mp4'):
        print('WARN no example clips for', lab); continue
    info = open(f'{EX}/{lab}_info.txt').read().split('\n')
    conf = [x for x in info if x.startswith('confidence')][0]
    cc, cf, cv_ = [x.split()[-1].rstrip(',') for x in conf.replace('confidence crop', 'crop').replace('full frame', 'full').replace('whole video', 'video').split(',')]
    s = new_slide(f'Example: {name}', notes='Validation example found by crop, full frame and whole video, the one in the middle by confidence (not the best one). ' + ' | '.join(x for x in info if x))
    fw, fh = Image.open(f'{EX}/{lab}_full.png').size
    a = fw / fh
    hh = min(3.6, 11.7 / (1 + 2 * a))
    xs = [MX, MX + hh + 0.2, MX + hh + 0.2 + hh * a + 0.2]
    ws = [hh, hh * a, hh * a]
    caps = [f'Crop (224 px), 16 frames, 1/3 speed. Confidence {cc}', f'Same frames, whole frame (cyan box = crop), 1/3 speed. Confidence {cf}', f'Whole video, 3 s before and after, real time. Confidence {cv_}']
    movies = []
    for x, w_, kind, cap in zip(xs, ws, ('crop', 'full', 'segment'), caps):
        movies.append(s.shapes.add_movie(f'{EX}/{lab}_{kind}.mp4', Inches(x), Inches(1.5), Inches(w_), Inches(hh), poster_frame_image=f'{EX}/{lab}_{kind}.png', mime_type='video/mp4'))
        text(s, x, 1.5 + hh + 0.1, w_, 0.9, cap, 13, GREY)
    autoplay(s, movies)
    text(s, MX, 1.5 + hh + 1.2, W - 2 * MX, 1.2, [
        [('Green: ', {'bold': True}), ('annotated run. ', {}), ('Red: ', {'bold': True}), ('model run, the number is the confidence.', {})],
        [('Example: ', {'bold': True}), ('a validation run that crop, full frame and whole video all find; the one in the middle by confidence, not the best.', {})],
    ], 15, NAVY, bullets=True, space=4)


out = os.path.join(DIR, 'slides_for_tim.pptx')
prs.save(out)
print('saved', out, len(prs.slides), 'slides')
for w in warnings:
    print('WARN', w)
print('END')
