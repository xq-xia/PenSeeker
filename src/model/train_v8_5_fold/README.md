# V8 个体 GAT：训练集五折交叉验证 + 最终验证

本目录自包含模型和训练代码。将目录放在项目的 `src/model/` 下，从项目根目录使用 `python -m`，无需旧版训练模块。数据不在本目录。环境依赖 Python、PyTorch、numpy、scipy、scikit-learn、openpyxl。

## 排除名单（不随仓库发布）

运行前，将 `V8_EXCLUDED_SAMPLES_FILE` 设为授权环境中排除名单的绝对路径，格式为 UTF-8、每行一个样本编号。要复现已记录的结果，必须使用原实验的排除名单。仅当队列确实没有需排除的样本时，才使用空文件。缺少该设置或文件时程序会报错，不会默默跳过过滤。

## 本地复现（WSL Ubuntu）

```bash
conda activate penseeker
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
entry=src.model.train_v8_5_fold.train_v8_5_fold
archive=data/variants_10000.npz
python -m "$entry" --archive "$archive" --limit 1000 --device cuda --out runs/v8cv_1k
python -m "$entry" --archive "$archive" --limit 10000 --device cuda --out runs/v8cv_10k
python -m "$entry" --archive "$archive" --limit 10000 --arm 1000 --device cuda --out runs/v8cv_10k_small
```

输出目录须为空或尚未创建。`--check-only` 只检查输入和分组，不训练。`--models gat+self-only` 可额外跑仅自环对照。默认 GAT，五折，分组种子和模型基础种子均为 42，最多 40 轮，早停 5 轮，batch 128，学习率 0.0007。

- `--limit` 是有效队列人数，0 为全部。约 20% 按家系留作最终验证；约 80% 用于五折，每折训练约占总人数 64%。
- `--arm all` 默认使用其余四折全部样本。`--arm 1000` 或 `--arm 10000` 要求每折精确抽取相应人数，无法整家系满足则报错。两种数值模式在同一大队列、相同 seed 下嵌套。每折要有一万训练者，源队列建议至少 1.6 万人且向量覆盖完整；本地 10k NPZ 不支持此设置。
- 每折独立估计家系频数、权重、先验和标准化参数。折内验证用于早停，OOF 用于选阈值，最终验证只对固定模型做评估。五个模型的概率取平均，不是重新用全训练集拟合一个模型。

## 集群（仅在集群提交）

只上传本目录代码和脚本，保留原项目数据布局，勿上传 `results_*`、`__pycache__`。脚本设置 `V8_DATA_LAYOUT=cluster`，使用原集群绝对路径；从 ASDSeeker 根目录提交：

```bash
export V8_EXCLUDED_SAMPLES_FILE=/path/to/authorized_exclusions.txt
sbatch src/model/train_v8_5_fold/train_v8_5_fold.sh all 0
```

位置参数依次为每折训练人数（all/1000/10000）、队列人数、可选的新输出目录。全量会重复五次处理向量，需预留充足时间和内存。集群脚本没有在本地执行。

## 输出

`split_assignments.csv` 中 validation_fold=0 为最终验证，1–5 表示该样本在哪折产生 OOF 预测。`cv_fold_metrics.csv` 含实际训练人数，`epochs.csv` 是训练过程，`cv_summary.csv` 区分平均折 AUC 与汇总 OOF AUC。`final_validation.csv` 为最终指标，`final_validation_by_sex.csv` 用统一阈值，`final_validation_separate_thresholds.csv` 用分性别阈值。`models.pt` 保存模型、训练索引、预处理参数和阈值。预测和模型含个体级信息，仅限授权环境使用。

本次另在 `results_10000/paired_vs_arm1000.csv` 保存两组相同验证家系的配对比较（事后用 cohort_utils.paired_intervals，seed=42，1000次），非单次训练默认输出。
