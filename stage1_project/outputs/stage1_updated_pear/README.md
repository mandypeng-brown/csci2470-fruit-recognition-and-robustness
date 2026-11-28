# Stage 1 最新测试结果

[六组结果汇总 CSV](summary.csv) 覆盖 77 张测试图，其中 14 张有梨。mAP 和 macro-F1 汇总苹果、梨、桃子、葡萄、柠檬五类；pear_AP、TP、FP、FN 只统计梨。

| 模型 | Zero-shot | Linear probe |
|---|---|---|
| CLIP | [指标与逐图预测](clip_zero_shot/) | [指标、分类头与逐图预测](clip_linear/) |
| SigLIP 2 | [指标与逐图预测](siglip2_zero_shot/) | [主基线](siglip2_linear/) |
| DINOv3 | 纯视觉编码器 | [原始分类头](dinov3_linear/) · [调参版](tuned/dinov3_linear/) |

## 如何查看一张图

在模型目录中打开 `test_predictions.csv` 或 `validation_predictions.csv`，按图片 `key` 找到对应行。每种水果都有人工标签（`label_`）、模型分数（`score_`）和最终判断（`prediction_`）。0 表示无，1 表示有。各类阈值见同目录的 `metrics.json`。

[当前审核标签](../../../data/processed/fruit_691/labels_reviewed.json) · [Stage 1 运行说明和历史实验](../../README.md)
