from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


deck = Presentation()
deck.slide_width, deck.slide_height = Inches(13.333), Inches(7.5)
INK, MUTED, BLUE, GREEN, AMBER = '172932', '4B606A', '185B83', '216149', '84431B'


def box(slide, x, y, w, h, fill, kind=MSO_SHAPE.RECTANGLE):
    shape = slide.shapes.add_shape(kind, *map(Inches, (x, y, w, h)))
    shape.fill.solid()
    shape.fill.fore_color.rgb = RGBColor.from_string(fill)
    shape.line.fill.background()


def text(slide, x, y, w, h, value, size, color=INK, bold=False):
    tf = slide.shapes.add_textbox(*map(Inches, (x, y, w, h))).text_frame
    tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = Pt(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = False
    for i, line in enumerate(value.split('\n')):
        p = tf.add_paragraph() if i else tf.paragraphs[0]
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = line
        r.font.name, r.font.size, r.font.bold = 'Microsoft YaHei', Pt(size), bold
        r.font.color.rgb = RGBColor.from_string(color)
        ea = OxmlElement('a:ea')
        ea.set('typeface', 'Microsoft YaHei')
        r._r.get_or_add_rPr().append(ea)


def page(n, section, title, subtitle, notes):
    s = deck.slides.add_slide(deck.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = RGBColor.from_string('F8FAFB')
    box(s, .72, .49, .42, .06, BLUE)
    text(s, 1.26, .35, 11, .32, f'CAD VERIFIER  /  {section}', 13, BLUE, True)
    text(s, .72, .89, 11.9, .64, title, 31, INK, True)
    text(s, .74, 1.62, 11.85, .42, subtitle, 17, MUTED)
    box(s, .72, 6.92, 11.89, .015, 'C9D6DB')
    text(s, .72, 7.02, 8, .25, 'CAD 验证 Agent  /  几何与运动学验收', 10, MUTED)
    text(s, 12.03, 7.02, .55, .25, f'{n:02d}', 10, MUTED)
    s.notes_slide.notes_text_frame.text = notes
    return s


s = page(1, '问题与输入', '把 CAD 需求变成可复核的验收证据',
         '能打开、能转动，不代表尺寸、运动或干涉满足原始需求。',
         '约 30 秒：能看到滑杆运动，不等于知道行程符合要求，也不等于检查过穿透。项目把需求转换为可执行测量，并保留判据、证据和结论。')
for i, (label, heading, body, fill, color) in enumerate([
    ('输入', '模型与需求', 'task.md：原始需求\n.blend：待验模型\n可选：CAD 与装配声明', 'E6F0F8', BLUE),
    ('验证对象', '几何与运动学', '尺寸、位姿与行程\n固定视图与剖切\n采样姿态下的干涉', 'E8F1EB', GREEN),
    ('输出', '可追溯的结论', '冻结计划与判据\n测量、截图与检查点\n验收报告（Markdown / JSON）', 'E9EEF0', INK),
]):
    x = .72 + 4.09*i
    box(s, x, 2.45, 3.70, 2.74, fill)
    text(s, x+.23, 2.66, 3.25, .28, label, 13, color, True)
    text(s, x+.23, 3.04, 3.25, .45, heading, 23, color, True)
    text(s, x+.23, 3.65, 3.25, 1.21, body, 15)
box(s, .72, 5.64, .06, .61, AMBER)
text(s, .96, 5.69, 11.5, .50, '验收边界：不验证实际载荷响应，也不把离散采样当作连续行程证明。', 17, AMBER)

s = page(2, '系统流程', '模型负责规划审查，执行器负责取证',
         '计划冻结后，补测仍按原判据重判。',
         '约 50 秒：勘察后再筛选需求。模型拟定、审查计划，执行器校验和采样。静态几何检查通常在冻结后、正式取证前；若有 v1 装配声明，则在装配核验前先做。')
for i, (label, heading, body, fill, color) in enumerate([
    ('01  勘察与筛选', '界定验收范围', '勘察 Blender 场景\n提取、校验并筛选需求', 'E9EEF0', INK),
    ('02  模型', '生成并审查计划', '用预检证据设计实验\n逐条、分批和跨批核对', 'E6F0F8', BLUE),
    ('03  执行器', '冻结并取证', '校验计划、静态检查\n合并工况并测量采样', 'E8F1EB', GREEN),
    ('04  判定与报告', '按冻结判据汇总', '保留结论和证据引用\n写出验收报告', 'E9EEF0', INK),
]):
    x = .72 + 3.02*i
    box(s, x, 2.47, 2.83, 2.37, fill)
    text(s, x+.15, 2.66, 2.52, .34, label, 13, color, True)
    text(s, x+.15, 3.15, 2.52, .38, heading, 19, color, True)
    text(s, x+.15, 3.81, 2.52, .72, body, 13)
    if i < 3:
        box(s, x+2.79, 3.48, .27, .18, MUTED, MSO_SHAPE.RIGHT_ARROW)
for x, label, detail in [(.72, '审查未通过', '退回修订；发现漏项则补提需求并筛选'),
                         (6.79, '证据不足', '针对缺口补测，合并有效证据后按原判据重判')]:
    box(s, x, 5.18, 5.82, 1.08, 'FFF0DD')
    text(s, x+.16, 5.30, 5.49, .30, label, 14, AMBER, True)
    text(s, x+.16, 5.68, 5.49, .35, detail, 15)

s = page(3, '示例与结论', '以滑杆为例：行程够不够，移动时会不会穿透？',
         '示意：设定控制量并采样，读取实际位姿，测量相关零件的干涉。',
         '约 40 秒：这是方法示例，不是某次运行结果。零穿透只覆盖实际检查的采样姿态。四种状态是需求汇总口径，非咨询性装配核验可能改变最终报告状态。')
for i, (status, detail, color, fill) in enumerate([
    ('PASS', '必测项非空且全部通过', GREEN, 'E8F1EB'),
    ('FAIL', '至少一项必测要求存在确证违例', '92382E', 'F8E9E5'),
    ('INCONCLUSIVE', '无法判通过，也没有确证违例（例如缺证）', AMBER, 'FFF0DD'),
    ('NOT_APPLICABLE', '没有范围内的需求条目', MUTED, 'E9EEF0'),
]):
    y = 2.38 + .78*i
    box(s, .72, y, 3.26, .63, fill)
    text(s, .89, y+.10, 2.92, .41, status, 16, color, True)
    text(s, 4.22, y+.10, 8.28, .41, detail, 18)
text(s, .74, 5.70, 11.85, .34, '采样不等于连续证明；非咨询性装配结论可能改变最终报告状态。', 15, AMBER)
text(s, .74, 6.18, 11.85, .34, '追溯入口：acceptance-plan.json  →  工况证据与检查点  →  report.md / report.json', 14, MUTED)

deck.save(Path(__file__).with_name('cad-verifier-3slides.pptx'))
