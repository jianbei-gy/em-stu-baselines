# MovieLens 100K · SASRec

用用户的观影序列预测下一部电影。在相同的 30 个训练 epoch 内，让候选方案的验证集 HR@10 超过原版 SASRec，对应的预设目标为 **0.17**。每轮同时记录验证集 NDCG@10。

## 实测参照

| 模型 | 训练预算 | 验证 HR@10 ↑ | 验证 NDCG@10 ↑ |
| --- | --- | ---: | ---: |
| 原版 SASRec | 30 个 epoch，240 次参数更新 | 0.160127（151/943） | 0.081660 |

基线使用 seed 42、batch 128、Adam 0.001、hidden 64、序列长度 50 和 2 层 2 头。训练跑满 30 个 epoch，根据验证 HR@10 选择 checkpoint，同分时比较验证 NDCG@10，再同分取较早的 epoch。本次选中第 30 个 epoch。逐轮指标、完整精度与运行环境见[参照记录](./runs/epoch-30/results.json)。

## 验证一个想法

1. 在本机先复现原版对照。对照和候选沿用同一划分、随机种子、训练样本顺序、batch 大小和 240 次参数更新。
2. 给出一个可验证的改动，例如检验输入端的近期位置权重能否改善下一物品预测。每轮说明改了哪里，记录候选相对同预算对照的验证 HR@10 和 NDCG@10。达标需要候选验证 HR@10 达到 0.17，且超过同轮原版对照。
3. 按验证成绩冻结方案及 checkpoint 后，做一次最终测试，报告测试 HR@10 和 NDCG@10。在 943 名验证用户上，达到 0.17 至少要命中 161 人。

## 数据与评估口径

使用 GroupLens MovieLens 100K 的 100,000 条评分作为隐式反馈，按用户时间顺序留出倒数第二次交互作验证、最后一次作测试。训练部分有 98,114 次交互。验证时对全部 943 名用户和 1,682 部电影做全物品排序，屏蔽各用户的训练交互。最终测试另屏蔽已用于验证的交互。数据下载和文件校验见[数据说明](./DATA.md)。

## 复现与最终测试

EM_stu 下载预制项目时会准备 `data/u.data`。从源码开始时请先按数据说明准备该文件。项目参照环境为 Python 3.12.12、PyTorch 2.12.0、NumPy 2.4.2，使用 CPU 和两个计算线程。在项目根目录运行以下命令，训练及单独复评都会给出验证集指标。

```bash
bash setup_env.sh
.venv/bin/python scripts/train.py --epochs 30 --batch-size 128 --seed 42 --num-threads 2 --checkpoint-dir runs/control --output runs/control/results.json
.venv/bin/python scripts/eval.py --split val --ckpt runs/control/best.pt
```

为候选方案指定独立的 checkpoint 和结果目录，例如 `runs/candidate/`。冻结最终方案后，用选中的 checkpoint 路径执行测试。

```bash
.venv/bin/python scripts/eval.py --split test --ckpt runs/candidate/best.pt
```

模型采用因果自注意力和下一物品交叉熵。原论文在其他数据集使用采样负例评估，本例采用 MovieLens 100K 的全物品排序。[SASRec 论文](https://arxiv.org/abs/1808.09781)
