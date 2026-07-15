# V1 基线实验小型证据

本目录保存 V1 LoRA/SFT 基线实验中适合普通 Git 管理的小型证据文件。大型 Adapter 权重、checkpoint、optimizer、tokenizer 和训练状态二进制文件继续保留在本地 `outputs/`，不直接提交到普通 Git。

基线信息：

- Base 模型：`Qwen/Qwen2.5-0.5B-Instruct`
- 微调方式：SFT + LoRA
- LoRA rank：8
- LoRA alpha：16
- LoRA dropout：0.05
- 训练轮数：2 epoch
- 总步数：72 step
- train loss：约 3.46
- eval loss：无；该次训练未执行 evaluate
- 训练 loss 图片：`docs/images/training_loss.png`

本目录中的日志和结果只能证明训练流程完成、train loss 有下降趋势且 Adapter 已生成，不能证明 LoRA 模型优于 Base 模型。项目当前仍未完成 Base/LoRA 固定测试集公平对比。

