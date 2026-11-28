# Stage 1 项目文件索引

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

[基线脚本](../scripts/run_stage1.py) · [超参数搜索](../scripts/tune_stage1.py) · [分组五折](../scripts/grouped_probe_cv.py) · [依赖版本](../scripts/archive/work/requirements-stage1.txt)

先按仓库说明准备原图，再在仓库根目录使用已安装上述依赖的 Python 环境运行以下命令，可复跑 SigLIP 2 的两条基线。预训练权重首次运行时按脚本指定的版本下载到本地缓存。结果写入单独的 rerun_siglip2 目录。

```sh
HF_HUB_CACHE="$PWD/scripts/archive/work/stage1-models" python scripts/run_stage1.py --dataset data/processed/fruit_691 --output-dir results/rerun_siglip2 --model siglip2 --method both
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
