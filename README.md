# EM_stu 学生版

EM_stu 是一个 VS Code 插件。选一个机器学习项目，设定要改进的指标，即可在编辑器里查看候选方案、论文依据，以及每轮实测值和对照。

**[下载 EM_stu 1.0.60 安装包（VSIX）](https://anonymous.4open.science/api/repo/em-stu-1-0-25-6E0B/file/em_stu_1.0.60.vsix)**

项目准备、任务配置和运行任务共用带 1、2、3 编号的全宽步骤栏，当前任务选择放在步骤栏下方。任务配置页的 Python 安装提示旁有设置入口。

用方案目录浏览候选，运行页用分隔线区分轮次和执行节点。点击「灵感来源」可展开说明和编号论文。每轮的「详情文件」集中提供各阶段的报告。

## 一次 SASRec 实验

任务是在 MovieLens 100K 上把验证集 HR@10 从 **0.1601** 提到 **0.18**。入选方案之一是在 SASRec 的用户表示里加回最近看过的电影向量。先把该向量缩放到与用户表示相同的范数，再以 0.5 的权重相加，给最近一次交互一条直接路径，无需引入新的可训练参数。方案详情展示了模型改动的出发点，并列出会话推荐和 SASRec 的两篇背景论文。

![SASRec 方案目录和最近电影向量残差的详情，含灵感来源和两篇编号论文](./docs/screenshots/experiment-ideas.png)

第 4 轮选中该方案，沿用原版的时间划分、随机种子、样本顺序和 30 个 epoch 的训练预算。在 943 名验证用户上对全部候选电影排序，并屏蔽已看电影。HR@10 表示下一部电影进入推荐前十的用户比例。

| 方法 | 验证集 HR@10 ↑ | 验证集 NDCG@10 ↑ |
| --- | ---: | ---: |
| 随示例提供的原版 SASRec | 0.160127 | 0.081660 |
| 加入最近电影向量残差 | **0.195122** | **0.104762** |

命中用户由 **151** 名增至 **184** 名。验证集 HR@10 达到目标后，本次运行在第 4 轮停止。展开「灵感来源」可按编号查看论文，点击「详情文件」可打开当轮报告。

![第 4 轮展示选中的候选方案、可展开的论文和验证集 HR@10 对照，复盘结论为达标停止](./docs/screenshots/round-evaluation.png)

## 安装并运行

1. 在 VS Code 桌面版（1.99 或更高的 1.x 版本）打开「扩展」，点击右上角「…」→「从 VSIX 安装…」，选择 `em_stu_1.0.60.vsix`。安装后在命令面板执行 `Developer: Reload Window`。
2. 打开并信任工作目录。在左侧打开 **EM_stu**，点右上角「设置」→「安装 Python 环境」，然后配置并登录 Codex CLI 或 Qoder CLI。
3. 在「项目准备」打开「新手科研入门」。选择 **MovieLens 100K · SASRec**，核对基线、目标和任务 Prompt，点「确认下载」。也可从远程仓库或本地项目开始。
4. 在「任务配置」核对主指标、基线和目标，设置最大迭代轮数。点「校验并继续」，然后点「启动任务」。运行期间可查看「运行流程」和「日志」，结束后可在「历史」重新打开。

![MovieLens 100K · SASRec 的预制项目卡片，显示 30 个 epoch 的验证基线及目标](./docs/screenshots/project-setup.png)

SASRec 示例默认沿用 `runs/epoch-30/results.json` 的实测验证基线，直接训练候选。如果需要同机重跑对照，可在任务 Prompt 中写「先重跑原版 SASRec，再按相同预算验证候选」。[下载 SASRec 示例源码](https://anonymous.4open.science/api/repo/em-stu-1-0-25-6E0B/file/examples/sasrec-ml100k-d21e4200d2df.zip)

| 任务 | 预制项目与模型 | 主指标 |
| --- | --- | --- |
| 图像分类 | MNIST · SmallCNN、Fashion-MNIST · SmallCNN、CIFAR-10 · ResNet-18、CIFAR-100 · SmallCNN | Top-1 准确率 |
| 点击率预估 | Frappe · FM、MovieLens Latest · DeepFM | AUC |
| 序列推荐 | MovieLens 100K · SASRec | 验证集 HR@10 |

## 下载校验与许可

安装包的 SHA-256 为 `e99be64faa3a0707c9727f3acd98fd479febbc72581089c5c9ff0b8fa38c7f4f`。

插件原创代码和文档采用 Apache License 2.0。安装包中的 `LICENSE.txt`、`NOTICE` 和 `THIRD_PARTY_NOTICES.md` 收录许可条款、项目与数据署名及第三方组件声明。
