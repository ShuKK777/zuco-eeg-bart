# 验收记录

- 校验了既有 CCI 冻结代码与原实验划分。在独立目录从 36 个原始 MATLAB 文件逐个验证 SHA-256 并重建，返回 REBUILD_OK。紧凑数组和 manifest 与 assets.json 逐字节一致。
- 将两个离线归档解到新目录，检查全部文件哈希、划分、组内错配、等长子集，返回 AUDIT_OK。源 GD 中 129 个无效的回填词位已置零，被排除的呈现不进入模型。
- 使用真实 BART 和训练样本对 align 做独立 CPU 冒烟。执行一次梯度更新、模型和优化器保存及恢复、随机状态检查、验证损失与四种输入生成，返回 SMOKE_OK。没有在这个步骤读取测试分数。
- SELFTEST_OK 覆盖辅助配对损失、生成参数检查、指标边界和小模型恢复下一步的一致性。SYNTHETIC_REPORT_OK 覆盖真实 BERT 的同句、空句、异句检查，以及合成数据上的汇总、配对差和绘图。合成统计量不代表实验结果。
- 尚未在 RTX 4090 上实测安装、峰值显存、吞吐和完整训练。新机先运行 smoke，不应将旧 CPU 结果冒充四卡实验结果。若 CUDA 版本、驱动或依赖有差异，保存日志后再处理。旧 CPU 任务独立运行。

原始实现 [NeuSpeech/EEG-To-Text](https://github.com/NeuSpeech/EEG-To-Text/blob/01582402809aa4fd8079dfb397faf04babc5d9e8/model_decoding.py) 由脚本按固定提交取得并校验。生成时绕过会接收目标标签的包装接口，直接调用 BART 的 generate。模型来自 [facebook/bart-large](https://huggingface.co/facebook/bart-large) 与 [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)。上游源码和模型遵循其各自的许可，未作为本项目新代码重新授权。数据处理与署名见 DATA.md。
