# Stage 1 项目文件索引

## 当前数据和结果

训练和评估统一使用下表中的人工复核标签。691 张画作按固定划分分为训练集 494 张、验证集 120 张、测试集 77 张。最近确认的 5 张有梨图均在测试集，修正后测试集共有 14 张有梨图。

| 要做的事 | 文件 |
|---|---|
| 查看每张图的最终标签 | [人工复核标签 JSON](../data/processed/fruit_691/labels_reviewed.json) |
| 查找原画及训练、验证、测试归属 | 本地原图目录 `data/processed/fruit_691/images/` · [逐图划分和标签 CSV](../data/processed/fruit_691/stage1/splits.csv) |
| 比较模型整体表现和梨的识别结果 | [最新测试结果汇总](outputs/stage1_updated_pear/summary.csv) |
| 查看主基线 SigLIP 2 Linear 的逐图判断 | [测试集预测](outputs/stage1_updated_pear/siglip2_linear/test_predictions.csv) · [验证集预测](outputs/stage1_updated_pear/siglip2_linear/validation_predictions.csv) |
| 获取各模型的指标、逐图预测和训练好的分类头 | [最新实验结果目录](outputs/stage1_updated_pear/) |

汇总表有六行，涵盖 CLIP 和 SigLIP 2 各自的 zero-shot 与 linear probe，以及 DINOv3 的原始和调参版 linear probe。DINOv3 使用纯视觉编码器。

## 运行实验

[基线脚本](outputs/run_stage1.py) · [超参数搜索](outputs/tune_stage1.py) · [分组五折](outputs/grouped_probe_cv.py) · [依赖版本](work/requirements-stage1.txt)

先按仓库说明准备原图，再在本目录使用已安装上述依赖的 Python 环境运行以下命令，可复跑 SigLIP 2 的两条基线。预训练权重首次运行时按脚本指定的版本下载到本地缓存。结果写入单独的 rerun_siglip2 目录。

```sh
HF_HUB_CACHE="$PWD/work/stage1-models" python outputs/run_stage1.py --dataset ../data/processed/fruit_691 --output-dir outputs/rerun_siglip2 --model siglip2 --method both
```

## 历史实验和人工看图材料

以下文件记录当时的实验和讨论。梨标签修正前生成的错误图集仍按当时的标签展示误报和漏报。引用当前指标时，请使用上方的最新测试结果汇总。

| 用途 | 文件 |
|---|---|
| 查看历史模型对照 | [初始基线](outputs/stage1/) · [整图补边](outputs/stage1_letterbox/) · [384 分辨率](outputs/stage1_384/) · [微调](outputs/stage1_siglip2_finetune/) · [分组五折](outputs/stage1_group_cv/) |
| 回看当时判错的梨图片 | [梨预测错误图集](outputs/梨预测错误图集.html) · [诊断报告](outputs/stage1_audit/diagnostics.html) |
| 并排核对雷同画作 | [重复图片对照页](outputs/重复图片对照页.html) |
| 查阅团队逐图复核记录 | [会议复核页](outputs/水果标签会议复核.html) · [逐图审核明细](outputs/水果标签逐图审核明细.txt) |

部分历史辅助脚本使用实验时的本机路径，复用时请先核对输入和输出位置。
