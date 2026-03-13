# 从 0 到 1 上手 verl Agentic RL：代码学习与实操路径（中文）

> 目标读者：
> - 几乎没有 RL 工程实操经验；
> - 具备 RL 理论基础（知道 PPO/GRPO、优势函数、on-policy/off-policy 等）。
>
> 最终目标：
> 1) 能读懂 verl 的训练主链路；
> 2) 能改动 agent / 工具 / 模拟环境；
> 3) 能独立跑通一个 Agentic RL 实验。

---

## 一、总原则（先记住）

1. **先“跑通”再“看懂”再“改动”**。不要一上来就读完整仓库。
2. 在 verl 里，**GRPO 主要是配置切换，不是单独 trainer 代码路径**。
3. Agentic RL 的关键在 rollout 侧：
   - AgentLoop 产生轨迹；
   - 轨迹通过 `response_mask` 区分“模型生成 token”和“环境/工具 observation token”。

---

## 二、推荐学习路线（按阶段）

## Phase 0：先跑一个最小 Agentic RL 任务（不改代码）

### 你要做什么

- 目标：先看到“能启动、能 rollout、能训练 step 前进”的完整闭环。
- 建议跑官方多轮工具脚本（哪怕只跑很小步数）。

### 先看这些文件

1. `docs/start/agentic_rl.rst`  
   先理解框架官方定义的 Agentic RL（异步 rollout、多轮工具调用、Agent 框架）。
2. `examples/sglang_multiturn/run_qwen2.5-3b_gsm8k_tool_agent_mlflow.sh`  
   直接看一条可运行命令都传了什么。
3. `examples/sglang_multiturn/config/gsm8k_multiturn_grpo.yaml`  
   看最小的多轮配置骨架。

### 本阶段你需要搞懂的点

- 为什么要 `data.return_raw_chat=True`。
- 为什么 Agentic RL 推荐 `rollout.mode=async`。
- `agent_name` 在数据里的作用（选择哪种 agent loop）。

---

## Phase 1：读“训练主干”——知道一次训练 step 到底发生了什么

### 先看这些文件（顺序很重要）

1. `verl/trainer/main_ppo.py`  
   看入口如何初始化 Ray、构建 TaskRunner、创建 trainer。
2. `verl/trainer/ppo/ray_trainer.py`  
   重点只看两个函数：
   - `init_workers()`：角色和资源如何初始化；
   - `fit()`：每一步 rollout / reward / advantage / update 的顺序。
3. `verl/trainer/ppo/utils.py`  
   看 `need_critic / need_reference_policy` 这些“路径开关”。
4. `verl/trainer/ppo/core_algos.py`  
   重点看 `compute_grpo_outcome_advantage`，理解 GRPO 在代码里怎么计算优势。

### 本阶段你要能回答

- 一次 step 里，rollout 在哪里发生？
- reward 是什么时候并入 batch？
- actor 更新前做了哪些数据处理？
- 新权重如何同步回 rollout 引擎？

---

## Phase 2：读“Agentic rollout 主干”——多轮轨迹怎么构造

### 先看这些文件（顺序）

1. `docs/advance/agent_loop.rst`  
   先建立抽象：`AgentLoopBase`、`AgentLoopOutput`、`AsyncLLMServerManager`。
2. `verl/experimental/agent_loop/agent_loop.py`  
   看 4 件事：
   - `AgentLoopOutput` 的字段定义；
   - `AgentLoopWorker.generate_sequences()` 如何并发跑样本；
   - 默认 `agent_name` 如何回退；
   - `response_mask` 语义如何传入训练 batch。
3. `verl/experimental/agent_loop/single_turn_agent_loop.py`  
   最简单 loop，最适合读第一遍。
4. `verl/experimental/agent_loop/tool_agent_loop.py`  
   多轮状态机（`GENERATING/PROCESSING_TOOLS/INTERACTING`）是 Agentic RL 的核心。

### 本阶段你要能回答

- 为什么环境/工具返回 token 的 mask 要置 0？
- 工具调用失败时会怎样处理？
- 多轮里 prompt_ids / response_ids 是如何累积的？

---

## Phase 3：读“工具与环境扩展点”——准备改代码

### 先看这些文件

1. `docs/sglang_multiturn/multiturn.rst`  
   工具配置、interaction 配置、多模态注意事项都在这里。
2. `verl/tools/base_tool.py`  
   自定义工具必须继承的基类。
3. `examples/tutorial/agent_loop_get_started/sandbox.py`  
   看一个简化工具实现。
4. `verl/interactions/base.py`（以及对应 interaction registry 代码）
   看“模拟环境”如何抽象成 interaction。
5. `verl/trainer/config/rollout/rollout.yaml`  
   看 `multi_turn`、`agent`、`agent_loop_config_path` 等关键配置入口。

### 本阶段你要能做出来

- 新增一个工具（例如数据库查询、检索、计算器）。
- 新增一个 interaction（例如简化版环境 step/reset）。
- 在 yaml 配置中挂载并被 `tool_agent` 调用。

---

## Phase 4：第一次“安全改动”建议（低风险）

### 建议改动顺序

1. **只改配置，不改 Python**：
   - 调整 `max_user_turns / max_assistant_turns / max_parallel_calls`；
   - 调整 `rollout.n`、`train_batch_size`。
2. **只改工具文案和返回格式**：
   - 不改 trainer，不改 advantage。
3. **再改 interaction 逻辑**：
   - 增加环境反馈字段、终止条件。
4. **最后才改 AgentLoop 核心状态机**。

### 为什么这样改

- 你可以快速定位 bug 来源（配置问题 vs 逻辑问题）。
- 不容易把训练主干（fit/update）搞崩。

---

## Phase 5：第一次完整实验模板（建议）

1. 用官方 GSM8K 多轮工具数据预处理脚本准备数据。
2. 跑官方多轮工具 GRPO 脚本，先把 `total_training_steps` 调小做 smoke test。
3. 开 trace（mlflow）确认多轮轨迹正常。
4. 替换你的工具与 interaction。
5. 再扩大训练步数，做对比实验（改一个变量）。

---

## 三、你每阶段的“完成标准”

- **Phase 0 完成**：能看到训练进程稳定前进，并有 rollout 输出。
- **Phase 1 完成**：你能口述一次 step 的调用顺序。
- **Phase 2 完成**：你能解释 `response_mask` 为什么决定哪些 token 参与 RL 损失。
- **Phase 3 完成**：你能独立加一个工具和一个环境交互类。
- **Phase 4 完成**：你能在不改 trainer 主干的情况下完成一次功能定制。
- **Phase 5 完成**：你能复现实验并给出可对比指标。

---

## 四、常见误区（新手高频）

1. **一开始就改 trainer**：通常没必要，先改 rollout/agent/tool。
2. **忽略数据字段**：`agent_name`、`raw_prompt`、`tools_kwargs` 缺失会直接影响 agent loop。
3. **把 observation token 当成可学习 token**：会污染梯度，必须依赖 `response_mask` 区分。
4. **不做小步 smoke test**：上来大规模训练，排障成本会非常高。

---

## 五、建议你实际执行时的顺序（1 周版本）

- Day1：Phase0 + Phase1（只读主干）
- Day2：Phase2（读 agent loop）
- Day3：Phase3（读工具/环境扩展点）
- Day4：实现一个最小自定义 tool
- Day5：实现一个最小 interaction
- Day6：跑通自定义 Agentic RL smoke test
- Day7：整理实验记录与下一轮优化项

---

如果你按这个顺序走，通常 3~7 天就能从“会跑官方脚本”进化到“能改 agent 逻辑并稳定做实验”。
