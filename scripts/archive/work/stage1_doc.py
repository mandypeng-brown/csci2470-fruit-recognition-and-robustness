from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT

d=Document()
section=d.sections[0]
section.top_margin=Inches(.73)
section.bottom_margin=Inches(.65)
section.left_margin=section.right_margin=Inches(.8)
for name,size,color in [('Normal',11,'24322F'),('Title',29,'000000'),('Heading 1',17,'164B3D')]:
 s=d.styles[name]
 s.font.name='Arial'
 s.font.size=Pt(size)
 s.font.color.rgb=RGBColor.from_string(color)
 fonts=s.element.get_or_add_rPr().rFonts
 for attr in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
  fonts.attrib.pop(qn('w:'+attr),None)
 fonts.set(qn('w:eastAsia'),'Arial Unicode MS')
 s.paragraph_format.space_after=Pt(7)
s=d.styles['Normal']
s.paragraph_format.line_spacing=1.22
d.styles['Heading 1'].paragraph_format.space_before=Pt(14)
d.styles['Title'].paragraph_format.space_after=Pt(11)
for border in d.styles['Title'].element.xpath('.//w:pBdr'):
 border.getparent().remove(border)
footer=section.footer.paragraphs[0]
footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
run=footer.add_run('CSCI 2470  ·  Stage 1     ')
run.font.size=Pt(9)
run.font.color.rgb=RGBColor.from_string('566861')
field=OxmlElement('w:fldSimple')
field.set(qn('w:instr'),'PAGE')
footer._p.append(field)

def p(text): d.add_paragraph(text)
def h(text): d.add_heading(text,1)
def table(headers,rows,widths):
 t=d.add_table(rows=0,cols=len(headers))
 t.alignment=WD_TABLE_ALIGNMENT.CENTER
 t.autofit=False
 for col,width in zip(t.columns,widths): col.width=Inches(width)
 for i,values in enumerate([headers,*rows]):
  row=t.add_row()
  for j,value in enumerate(values):
   c=row.cells[j]
   c.width=Inches(widths[j])
   c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   color='154B3D' if i==0 else 'ECF3EF' if i%2 else 'F7F9F7'
   sh=OxmlElement('w:shd');sh.set(qn('w:fill'),color)
   c._tc.get_or_add_tcPr().append(sh)
   para=c.paragraphs[0]
   para.paragraph_format.space_before=Pt(5)
   para.paragraph_format.space_after=Pt(5)
   para.paragraph_format.left_indent=Pt(6)
   para.paragraph_format.right_indent=Pt(6)
   r=para.add_run(value)
   r.bold=i==0
   if i==0:r.font.color.rgb=RGBColor(255,255,255)
 return t

d.add_heading('Stage 1 水果识别基线方案',0)
p('在同一批无展签的历史画作上比较五个基线。每个基线都预测苹果、梨、桃、葡萄、柠檬是否存在，最后用相同的测试图片和人工复核标签计算指标。')
h('1 固定数据划分')
p('从 labels_reviewed.json 读取最终 targets。每张图有五个独立的 0/1 标签，五类均为 0 的图保留为负样本。建议沿用原来的 80 张测试图，从训练池划出验证集。')
table(['分区','建议数量','用途'],[
 ('Train','约 489 张','训练 Linear Probe 的分类头'),
 ('Validation','约 120 张','选择超参数和五类阈值'),
 ('Clean Test','80 张','统一评估五个基线')],[1.45,1.12,4.0])
p('保留测试侧的 test:1 和 test:99，将它们的重复版本 train:2689 和 train:791 移出训练池。剩下 609 张再划分 Train 和 Validation。其余确认属于同一画面的版本放在同一个分区。')
p('固定随机种子并核对各分区的每类正样本数。当前测试集有 9 张梨的正样本，结果表应附上各类正样本数。保存 splits.csv 和类别映射，CSV 每行包含图片 ID、路径、实验分区和五类最终标签。')
h('2 确认模型和实验组合')
table(['模型','Zero-shot','Linear Probe'],[
 ('CLIP','运行','运行'),
 ('SigLIP 2','运行','运行'),
 ('DINOv3','—','运行')],[2.5,2.0,2.07])
p('启动前确定三个预训练 checkpoint。同一模型的 Zero-shot 和 Linear Probe 使用同一个 checkpoint，各模型沿用自己的图像预处理。')
d.add_page_break()
h('3 运行五个基线')
p('Zero-shot。把水果 prompt 输入 CLIP 或 SigLIP 2 的文本端，对无展签原图输出五个独立的连续分数。保留各类别的分数，避免用五类 softmax 或只取分数最高的一类。用 Validation 分别选择五类的判定阈值，记录 prompt 和阈值。')
p('Linear Probe。冻结三个预训练图像编码器，提取并缓存原图特征。每个编码器训练一个输出五个 logits 的线性层，损失函数使用 BCEWithLogitsLoss。只用 Train 拟合线性层，在 Validation 选超参数和阈值。')
h('4 统一评估和交付')
p('五个基线使用相同的 80 个 Clean Test 图片 ID 和人工复核标签。评估前固定 prompt、训练配置和阈值。保存每张测试图的五类分数和二值预测。')
table(['产出','完成标准'],[
 ('数据划分','splits.csv、类别映射和各分区的每类正样本数。'),
 ('逐图预测','五个基线各输出一份预测文件，按图片 ID 对齐。'),
 ('五行结果表','每个基线一行，报告 mAP、Macro-F1，并附各类 AP、F1 和测试正样本数。')],[1.6,4.97])
p('mAP 用每类的连续分数计算 AP 后取平均。Macro-F1 用验证集选好的阈值得到二值预测，计算每类 F1 后取平均。')
d.save('outputs/Stage 1 水果识别基线方案.docx')
