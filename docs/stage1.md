# Stage 1 项目文件索引

脚本按用途整理在 `scripts/data_preparation/` 与 `scripts/stage1/`。Stage 1 的主流程和共用模块在同一层，补充实验位于 `scripts/stage1/experiments/`。运行命令仍从仓库根目录执行，数据和结果目录保持原位。

## 当前数据和结果

训练和评估统一使用下表中的人工复核标签。691 张画作按固定划分分为训练集 494 张、验证集 120 张、测试集 77 张。最近确认的 5 张有梨图均在测试集，修正后测试集共有 14 张有梨图。

| 要做的事 | 文件 |
|---|---|
| 查看每张图的最终标签 | [人工复核标签 JSON](../data/processed/fruit_691/labels_reviewed.json) |
| 查找原画及训练、验证、测试归属 | 本地原图目录 `data/processed/fruit_691/images/` · [逐图划分和标签 CSV](../data/processed/fruit_691/stage1/splits.csv) |
| 比较模型整体表现和梨的识别结果 | [最新测试结果汇总](../results/stage1/summary.csv) |
| 查看主基线 SigLIP 2 Linear 的逐图判断 | [测试集预测](../results/stage1/siglip2/linear/test_predictions.csv) · [验证集预测](../results/stage1/siglip2/linear/validation_predictions.csv) |
| 获取各模型的指标、逐图预测和训练好的分类头 | [最新实验结果目录](../results/stage1) |

汇总表有六行，涵盖 CLIP 和 SigLIP 2 各自的 zero-shot 与 linear probe，以及 DINOv3 的原始和调参版 linear probe。DINOv3 使用纯视觉编码器。

## 运行实验

[基线脚本](../scripts/stage1/run_stage1.py) · [超参数搜索](../scripts/stage1/experiments/tune_stage1.py) · [当前全数据分组五折](../scripts/stage1/run_grouped_oof.py) · [历史分类头五折比较](../scripts/stage1/experiments/grouped_probe_cv.py) · [依赖版本](../scripts/archive/work/requirements-stage1.txt)

先按仓库说明准备原图，再在仓库根目录使用已安装上述依赖的 Python 环境运行以下命令，可复跑 SigLIP 2 的两条基线。预训练权重首次运行时按脚本指定的版本下载到本地缓存。结果写入单独的 rerun_siglip2 目录。

```sh
HF_HUB_CACHE="$PWD/scripts/archive/work/stage1-models" python scripts/stage1/run_stage1.py --dataset data/processed/fruit_691 --output-dir results/rerun_siglip2 --model siglip2 --method both
```

## 历史实验和人工看图材料

以下文件记录当时的实验和讨论。梨标签修正前生成的错误图集仍按当时的标签展示误报和漏报。引用当前指标时，请使用上方的最新测试结果汇总。

| 用途 | 文件 |
|---|---|
| 查看历史模型对照 | [初始基线](../results/stage1/experiments/stage1) · [整图补边](../results/stage1/experiments/stage1_letterbox) · [384 分辨率](../results/stage1/experiments/stage1_384) · [微调](../results/stage1/experiments/stage1_siglip2_finetune) · [分组五折](../results/stage1/experiments/stage1_group_cv) |
| 回看当时判错的梨图片 | [梨预测错误图集](review_gallery/梨预测错误图集.html) · [诊断报告](../results/stage1/experiments/stage1_audit/diagnostics.html) |
| 并排核对雷同画作 | [重复图片对照页](review_gallery/重复图片对照页.html) |
| 查阅团队逐图复核记录 | [会议复核页](review_gallery/水果标签会议复核.html) · [逐图审核明细](review_gallery/水果标签逐图审核明细.txt) |

历史辅助脚本的工作目录为 `scripts/archive/`。其中部分脚本使用实验时的本机路径，复用时请先核对输入和输出位置。

## 全数据分组五折（OOF）

从仓库根目录运行。需要当前审核标签和完整的 691 张原图。首次运行下载固定版本的模型权重。

```sh
python -m pip install -r requirements.txt
python scripts/stage1/make_grouped_folds.py
python scripts/stage1/run_grouped_oof.py
```

[五折汇总](../results/summary.csv) · [折与角色](../results/stage1/grouped_oof/folds.csv) · [运行校验](../results/stage1/grouped_oof/verification.json)

每个编码器按其原生输入尺寸制作无牌灰边画布，等比例保留整画。三个编码器各编码一次，缓存保存在 `checkpoints/grouped_oof/`。缓存键包含权重版本、提示词、画布实现、输入尺寸及有序原图摘要。每个模型目录的 `predictions.csv` 包含 691 行折外预测。每个 `fold_N/settings.json` 记录该折的校准范围、五类阈值及所选超参数。

已知的八组雷同或疑似雷同作品绑定，其余图片各自成组。内外层均按梨分层，在预设的种子候选中按样本量和五类阳性数的均衡度选择划分。每个外折运行对每张图记录一个角色。两个 zero-shot 基线固定提示词，在整个外层训练折选逐类 F1 阈值。三个 linear probe 在内层训练集拟合 L2 归一化的线性头，在内层验证集按 mAP 选训练轮数和权重衰减，再按各类 F1 选阈值。列名以 `_sd` 结尾的是五折样本标准差。

Stage 2 使用同一图片的外折编号、该折分类头及阈值。画布函数的 blank 和 text 条件共享画作位置和牌面大小。比较错误牌与空白牌时记录配对转变的分子和分母，置信区间按原作组有放回抽样，保留组内图片及配对条件，再在每次抽样上重算变化量。当前结果只包含无牌条件。
