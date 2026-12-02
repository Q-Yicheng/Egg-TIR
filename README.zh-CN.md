# Egg-TIR

**用一张或两张 GPU，把 Agentic RL 的训练信号做成可复跑的对比实验。**

[English](README.md) · [工程报告](TECHNICAL_REPORT.md)

![字符块、翻转装置、检索卡片和状态机通过反馈回路相连的插画](docs/assets/egg-tir-editorial.webp)

Egg-TIR 从字符串翻转出发，把多轮智能体训练中的几个决策分开测量。模型可以直接倒序输出，可以决定是否把区间翻转交给工具，也可以在第一次调用之后，从观测中取得下一次调用所需的位置。每条任务都有精确验证器。对必须使用工具的任务，验证器还检查交互证据。

主实验在同一组 seed 和同一份 SFT 起点下比较 **REINFORCE、RLOO、GRPO 和 PPO**。每个算法使用相同的采样预算和保留评测题。一张 L40S 可以串行跑完整矩阵，两张卡可以并行跑独立的基准与 seed。主预设的模型为 **2,508 万参数**，训练数据、工具和知识库均在本地合成。

## 第一次运行

GPU 预设需要支持 BF16 的 NVIDIA GPU、CUDA 版 PyTorch，以及 Python 3.10 或更高版本。在现有 PyTorch 环境中安装后运行。

```bash
python -m pip install -e '.[test]'
python -m pytest -q

egg-tir suite --config configs/experiments/reverse-pilot.yaml \
  --output runs/reverse-pilot --device cuda:0
```

Pilot 使用一个训练 seed，先做 250 步 SFT，再让每条 RL 路径各更新 4 步。冻结 SFT 基线与三种算法都在开发集上评测，覆盖正常和瞬时故障条件。完成后打开运行目录中的 `report.md`，可查看各难度成功率、调用次数、配对差值、显存和耗时。相同目录保留 JSON 报告、轨迹和 checkpoint。

## 一条工具轨迹怎样变成 RL 更新

![真实翻转轨迹中的模型动作、环境观测，以及回放时的策略掩码](docs/assets/trajectory-to-update.webp)

模型逐 token 生成。一个 `<CALL>` 块结束后，沙箱用这次调用更新当前轨迹的独立状态，并把结果包装成 `<OBS>` 追加回模型。多轮翻转里的 `LOC` 会返回一个位置，下一次 `REV` 就用它作起点。模型提交 `<ANS>` 后，验证器同时检查答案和调用进度。

学习器重放整条序列，后续动作仍然能利用前面的观测。策略损失只计算模型实际生成的动作 token，Prompt、OBS 和 padding 的 mask 都是 0。终局奖励可以叠加调用成本和格式分数，再由算法转成优势。RLOO 和 GRPO 比较同一题的多条回答，PPO 用价值头估计动作优势。上图的轨迹来自冻结 SFT 的真实评测，下半部分展示同类轨迹在训练中的用法。 [推演实现](src/egg_tir/rollout.py) · [算法实现](src/egg_tir/algorithms.py)

## 三个环境怎么生成

![合成任务构造图，展示字符串与隐藏定位键、带隐藏引用的语料库，以及超时后可重试的事务](docs/assets/task-design.webp)

| 任务 | 生成方式 | 成功条件 |
| --- | --- | --- |
| **整串翻转** | 从指定字符表和长度范围采样字符串，工具注册表为空。 | 精确匹配倒序结果。 |
| **区间翻转** | 采样字符串和可见的左闭右开区间，并提供 `REV`。 | 精确匹配变换结果，允许直接计算或调用工具。 |
| **多轮翻转** | 先生成第一次翻转的区间，再从中间字符串挑一个隐藏的双字符键。`LOC` 返回键的位置。 | 按顺序完成 `REV → LOC → REV`，并返回精确结果。 |
| **多跳检索** | 合成一份索引、一份目标文档与两个干扰文档。索引内的引用可以找到目标。 | 打开目标文档后返回其中的正确代码。 |
| **有状态执行** | 采样任务号、写入值和回执，用状态机约束 `START → WRITE → COMMIT`。故障可在状态变化前触发。 | 按顺序提交并返回正确回执。 |

基准用题面内容的哈希划分 `sft`、`train`、`dev`、`test`。题面相同而隐藏值不同的变体归入同一划分。三档翻转的采样比例可配置，评测会去重并固定沙箱 seed。主翻转实验对同一批保留题运行正常调用、瞬时故障、禁用工具三个条件。禁用工具时，多轮翻转无法满足调用证据要求。

## 单卡实测看到了什么

![单张 L40S 上 SFT、RLOO、GRPO 和 PPO 的分档精确成功数，覆盖正常与瞬时故障条件](docs/assets/reversal-pilot.webp)

冻结 SFT 在正常条件下完成 **6/12** 道多轮翻转，注入故障后完成 **1/12**。同一批整串直翻题在两个条件下都是 **4/12**。四种策略评的是同一批 36 道开发题。这次只使用一个 seed，每条 RL 路径更新四步，主要用于检查训练闭环和观察失败模式。 [实测结果与 GPU 剖面](TECHNICAL_REPORT.md)

## 跑完整对比

```bash
# 查看完整配置与任务排布
egg-tir suite --config configs/experiments/reverse-l40s.yaml \
  --output runs/reverse-study --dry-run

# 一张卡串行完成
egg-tir suite --config configs/experiments/reverse-l40s.yaml \
  --output runs/reverse-study --device cuda:0

# 双卡并行执行独立实验
egg-tir suite --config configs/experiments/reverse-l40s.yaml \
  --output runs/reverse-study-dual --devices cuda:0 cuda:1
```

| 实验配置 | Seed | 比较范围 |
| --- | ---: | --- |
| `reverse-pilot.yaml` | 1 | SFT 基线、RLOO、GRPO、PPO。正常和瞬时故障。 |
| `reverse-l40s.yaml` | 3 | SFT 基线和四种 RL 算法。正常、瞬时故障、禁用工具。 |
| `agentic-l40s.yaml` | 每环境 3 个 | 检索和状态执行独立实验。设置正常与故障条件，事务另设紧预算。 |

正式翻转配方每个 seed 做 1,200 步 SFT，每条 RL 路径做 180 次迭代。一次采 32 题、每题 8 条轨迹，每个条件评测 192 道保留题。调整参数时使用 `dev`，定稿对比再评 `test`。Pilot 的任务长度和训练预算比正式配方小，实测结果和验证范围见工程报告。

## 为什么单卡可以跑完整实验

- **采样预算和显存预算独立。** `rollout_batch_size` 划分完整的同题组。每批只分配可到达的 KV 上下文，缓存用 BF16。某行返回长观测时，引擎可以把它和普通单 token 解码分开，减少 padding。
- **学习器按微批反传。** PPO 回报与组相对优势先在完整批次上计算。之后按 `learner_microbatch_size` 累积梯度，按算法的动作数或响应数归一化，最后更新一次参数。
- **更新前检查数值漂移。** 按采样时的合法 token 集合与温度重算 log-prob。BF16 超出容差时可恢复随机流，从采样到重算全程改用 FP32，待检查通过后再更新。
- **各阶段可以实测。** 每步分别记录生成、工具和学习器耗时，以及 CUDA allocated、reserved 和 KV 缓存占用。

双卡模式按「基准 × seed」分配任务，每张卡保有独立进程、随机流和工件目录。它提高比较矩阵的并行度，单个模型仍完整放在一张卡上。

## 工件、恢复与扩展

一次 suite 输出主清单、每阶段解析后的配置与命令、指标 JSONL、逐题轨迹、SFT 和 RL 权重，以及 JSON 和 Markdown 汇总。算法按 seed 与题目配对，多 seed 时报告 seed 间的不确定性。原样重跑同一条命令会校验已完成工件并从已有状态继续。更改配方、源码或设备池时请用新目录。单独重建汇总的命令是 `egg-tir report --output runs/reverse-study`。

单独训练可用 `egg-tir sft`、`egg-tir train`、`egg-tir eval`。训练加上 `--save-every N` 会周期性保存模型、优化器、参考策略与随机流。恢复时使用 `--resume path/to/checkpoint.state.pt`，`--steps` 表示目标总步数。只加载权重开始新一轮训练时使用 `--checkpoint`。

新增环境或工具只需实现环境接口和注册 handler。新增算法可接入 `prepare`、`loss` 与自定义归一化分母。示例命令使用 `--plugin` 加载注册模块。 [环境与工具示例](examples/custom_environment.py) · [算法示例](examples/custom_algorithm.py)

项目采用 [Apache-2.0](LICENSE)。[英文首页](README.md)列出了公开算法参考。
