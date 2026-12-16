# ZuCo EEG → English | BART 自由生成与配对对照

**研究问题**　在相同被试、阅读任务和注视词数条件下，给 EEG 编码器增加正确的句子级对齐监督，能否让英语自由生成更依赖当前句的 EEG？

主数据为 [ZuCo 1.0](https://osf.io/q3zws/)，基线使用课程指定的 [NeuSpeech 修正版 BrainTranslator](https://github.com/NeuSpeech/EEG-To-Text/tree/01582402809aa4fd8079dfb397faf04babc5d9e8)。这里提供生成实验，ZuCo 2.0、ROAMM 和早期从文本预测 EEG 的任务没有混入训练。没有预填任何 4090 成绩。

## 1 · 新机器准备

Linux x86-64、Python 3.11、curl、flock、支持 PyTorch cu128 的 NVIDIA 驱动。四张独占 RTX 4090，每个进程一张卡，保持每组总 batch 32。建议为主实验留 80 GiB、三种子完整矩阵留 200 GiB，另算原始数据。使用独立虚拟环境。不要在已有任务使用的卡上运行。

```bash
git clone https://github.com/ShuKK777/zuco-eeg-bart.git
cd zuco-eeg-bart
bash setup.sh
source .venv/bin/activate
curl -fL --retry 4 -o zuco1-compact-v1.tar.gz https://github.com/ShuKK777/zuco-eeg-bart/releases/download/data-v1/zuco1-compact-v1.tar.gz
python prepare.py --data zuco1-compact-v1.tar.gz --fetch-models
python test_reporting.py
CUDA_VISIBLE_DEVICES=0,1,2,3 bash four_gpu.sh smoke
```

本地迁移包已有模型时，可用以下一条替换上面的数据下载和 prepare 命令。两个归档都按 SHA-256 核验。环境安装仍需软件源。

```bash
python prepare.py --data ../zuco1-compact-v1.tar.gz --models ../zuco-models-v1.tar
```

也可以从官方数据重建。在未含 data 的全新目录执行以下命令。36 个文件合计 29,723,647,188 字节。若已有 MATLAB 文件，用 `python rebuild.py --raw /path/to/mat` 替代下载步骤。可设 HF_ENDPOINT 指向可用的模型镜像，校验值保持不变。

```bash
python -c "from prepare import models; models()"
python rebuild.py --download
python prepare.py
```

## 2 · 四卡运行

```bash
# 两套划分各四个训练组，先按预定种子 312 跑完整实验
CUDA_VISIBLE_DEVICES=0,1,2,3 bash four_gpu.sh main
# 完成后追加种子 313、314，不按第一批成绩筛组
CUDA_VISIBLE_DEVICES=0,1,2,3 bash four_gpu.sh replicate
# 或在新目录直接运行全矩阵
# CUDA_VISIBLE_DEVICES=0,1,2,3 bash four_gpu.sh all
```

| GPU | 组 | 改动 | 对照问题 |
|---|---|---|---|
| 0 | base | 原始 EEG + BART 全参交叉熵 | 课程基线 |
| 1 | clip | 仅添加全局梯度范数裁剪 1.0 | 是否减轻训练失稳 |
| 2 | align | clip 加正确配对的辅助对比损失 | 正确配对能否增加 EEG 贡献 |
| 3 | placebo | 与 align 等预算，仅错配辅助目标 | 一般正则化能否解释差异 |

每一轮四组先通过冒烟，按未见文本、未见被试顺序训练。每个任务训练后自动自由生成和评分。失败返回非零，后续批次不启动。共 8 次单种子训练或 24 次完整训练。各实验单独保存权重、优化器、调度器、随机状态、日志和预测。每轮更新该组 last.pt，保留验证最优权重。相同命令重启会跳过有校验记录的完成项，从上一个完整 epoch 恢复未完成训练，已有生成分片不重复计算。首轮未保存即失败时保留原输出，先检查日志，再用新工作目录重试。不要跨版本接续旧 CPU 权重。不同平台的 BF16 和采样不保证逐位相同。

单组命令示例（不要与四卡脚本在同一目录同时运行）：

```bash
export CUDA_VISIBLE_DEVICES=0
python runner.py smoke by_text base 312
python runner.py train by_text base 312
# 仅训练中断时使用 python runner.py resume by_text base 312
python runner.py test by_text base 312
python score.py by_text base 312
```

## 3 · 验收和提交

- `prepare.py` 检查输入哈希、划分互斥、置乱来源、掩码与配对覆盖。`selftest.py` 检查生成接口、优化器恢复与指标边界。`test_reporting.py` 只测试人工构造的配对统计和 BERT 语义评分，打印的示例数字不可引用。
- `runs/<split>/<arm>/<seed>/` 中的 config、history、trained、generation 文件分别记录配置、损失、所选模型和生成校验。results 中有逐样本、逐被试、逐被试配对差、均值与样本标准差、固定样例。真实子集行仅为等长对照复制，统计时不要与全量真实行合并。
- `python report.py` 按已结束的完整矩阵生成 `reports/<seeds>/`。查看 course_table.csv、paired_tests.csv、individual_changes.csv、by_seed.csv、cost.csv 和 diagnostics.png。训练成本为每轮训练与验证计时之和，生成计时为当次执行时间，不含环境准备和独立打分。中断重跑时另报实际墙钟时间。
- [设计、假设与判定](DESIGN.md) · [数据、采集与署名](DATA.md) · [来源及已做验证](VERIFICATION.md)。依赖版本见 requirements.txt 和 setup.sh。cci-environment.txt 只保留原环境快照，不要整份安装。当前代码不含其他服务器的密钥、SSH 入口、机内路径或项目数据。
