# verl GRPO 总体架构与调用顺序（中文脑图）

> 面向第一次读代码的同学：先看模块，再看一次训练 step 的主链路。

## 1. 总体模块脑图

```text
verl（RL 训练框架）
├─ 入口与编排（trainer）
│  ├─ main_ppo.py                 # Hydra + Ray 启动、装配 TaskRunner
│  └─ ppo/ray_trainer.py          # RayPPOTrainer：init_workers / fit 主循环
├─ 配置系统（trainer/config）
│  ├─ ppo_trainer.yaml            # 顶层配置
│  └─ actor/critic/ref/reward/... # 各子模块配置
├─ 执行角色（workers）
│  ├─ ActorRollout(Ref)Worker     # 采样 + actor 更新 + (可选)ref
│  ├─ CriticWorker                # PPO/GAE 场景用，GRPO 常不启用
│  └─ RewardModelWorker           # 可选模型奖励
├─ 控制平面（single_controller/ray）
│  ├─ ResourcePoolManager         # GPU 资源池与角色映射
│  └─ RayWorkerGroup              # 一组同角色 worker 的远程调用
├─ 数据层（utils/dataset + protocol）
│  ├─ RL 数据集与 sampler
│  └─ DataProto                   # 批数据统一结构（tensor + meta）
├─ 算法层（trainer/ppo/core_algos.py）
│  ├─ advantage estimators        # grpo / gae / rloo ...
│  ├─ kl_penalty / loss 聚合
│  └─ 训练相关数学逻辑
└─ 奖励层（trainer/ppo/reward.py + utils/reward_score）
   ├─ 规则奖励（math/gsm8k/code...）
   └─ 模型奖励（reward model）
```

---

## 2. 做一次 GRPO 训练时，模块如何串起来

### 2.1 启动与装配阶段（一次性）

1. **脚本设置 GRPO 关键开关**：
   - `algorithm.adv_estimator=grpo`
   - `actor_rollout_ref.rollout.n>1`（同 prompt 多采样形成 group）
   - 常见地 `actor.use_kl_loss=True`，`algorithm.use_kl_in_reward=False`
2. **进入 `main_ppo.py`**：
   - 初始化 Ray 运行时环境；
   - `TaskRunner.run(config)` 中装配各角色 worker、资源池、tokenizer/processor、dataset/sampler；
   - 构造 `RayPPOTrainer`，执行 `init_workers()` 和 `fit()`。
3. **`init_workers()`**：
   - 根据 role-worker 映射创建 actor/rollout/(ref)/reward model/critic（按需）worker group；
   - 初始化 reward loop / agent loop / checkpoint manager。

### 2.2 每个训练 step 的主链路（`fit()` 循环）

```text
取一个 prompt batch
  -> rollout 生成 n 条 response（形成 group）
  -> 计算奖励（规则函数或 reward model）
  -> （可选）KL in reward
  -> compute_advantage(..., adv_estimator=grpo)
       -> core_algos.compute_grpo_outcome_advantage
       -> 对同组样本做均值/方差归一化，得到每条 response 的相对优势
  -> （GRPO 通常无 critic 更新）
  -> actor 更新（PPO 风格 clipped objective + 可选 KL loss）
  -> checkpoint_manager.update_weights
       -> 把 trainer 新权重同步给 rollout 侧
  -> 周期性验证 / 存档
```

---

## 3. GRPO 和 PPO 在框架里的关系（帮你快速去噪）

- verl 的 RL 主循环在工程上统一放在 `main_ppo.py + ray_trainer.py`。
- **GRPO 不是单独一套 trainer 文件**，而是通过配置切换：
  - `algorithm.adv_estimator=grpo` 让优势函数切到 GRPO；
  - `critic.enable=False`（或自动推断）即可变成“无 critic”的 GRPO 路径。
- 所以你看到大量 `ppo_` 前缀配置是正常的：它们在 GRPO 里也复用（比如 mini-batch / epochs / clip ratio 这些训练壳子）。

---

## 4. 初学者建议阅读顺序（30 分钟版本）

1. `examples/grpo_trainer/run_qwen3-8b.sh`：先看真实启动参数。  
2. `verl/trainer/main_ppo.py`：看“如何把模块装起来”。  
3. `verl/trainer/ppo/ray_trainer.py`：只盯 `init_workers()` 与 `fit()` 两个函数。  
4. `verl/trainer/ppo/core_algos.py`：重点看 `compute_grpo_outcome_advantage`。  
5. `docs/algo/grpo.md`：再回看算法解释与关键配置。

你会发现：**训练框架主干是稳定的，可替换的是 worker / rollout backend / reward / advantage estimator。**

---

## 5. 这个仓库有没有 Agentic RL（工具调用 + 多轮交互）？

有，而且是主线能力，不是临时 patch。

### 5.1 现成能力（你可以直接用）

- **Agent Loop 基础抽象**：`AgentLoopBase.run()` 已经把“LLM 生成 + 工具调用 + 环境交互 + 反思”等流程定义成统一接口，输出可训练轨迹（含 `prompt_ids / response_ids / response_mask`）。
- **内置两种 loop**：
  - `single_turn_agent`（单轮）
  - `tool_agent`（多轮工具调用 + 状态机）
- **异步推理与负载均衡**：`AsyncLLMServerManager` + `GlobalRequestLoadBalancer` 做请求级 sticky session 与并发调度，适合工具慢调用场景。
- **训练主循环已接上 AgentLoop**：`RayPPOTrainer.init_workers()` 里直接创建 `AgentLoopManager`，`fit()` 里通过 `generate_sequences()` 拿回多轮轨迹再训练。

### 5.2 你要的形态是否匹配

你描述的是：

> agent 与模拟环境多轮交互，然后把轨迹作为采样。

这和当前设计**完全匹配**：

- `ToolAgentLoop` 里已经有 `INTERACTING` 状态，可通过 `interaction_config_path` 接模拟环境；
- 回来的环境文本/观察会以 `response_mask=0` 进入轨迹（不参与 policy gradient token 损失）；
- 模型生成 token 是 `response_mask=1`，用于训练。

---

## 6. 如果你要做“自定义模拟环境 Agentic RL”，推荐改造点

### 6.1 最小改造（推荐）

1. **先用现有 ToolAgentLoop，不改 trainer 主干**。
2. 实现你自己的 `BaseInteraction`（环境 step/reset 逻辑）。
3. 在 `actor_rollout_ref.rollout.multi_turn.interaction_config_path` 指向你的环境交互配置。
4. 数据集里给样本加 `agent_name=tool_agent`（或者配 `default_agent_loop=tool_agent`）。
5. 按 GRPO 配置训练（`adv_estimator=grpo`, `rollout.n>1`）。

> 这条路径几乎不用动 `main_ppo.py` 和 `ray_trainer.py`。

### 6.2 需要新 Agent 策略时

如果你不想用 ToolAgentLoop 的状态机（比如要 LangGraph、树搜索、MCTS、自定义 memory）：

1. 新建一个类继承 `AgentLoopBase` 并实现 `run()`。
2. 用 `@register("your_agent")` 注册，或用 `agent.agent_loop_config_path` 动态注入。
3. 保证返回 `AgentLoopOutput`（尤其是 `response_mask` 正确区分“模型 token vs 环境 token”）。

### 6.3 常见踩坑提示

- 没有 `data.return_raw_chat=True`，多轮 agent loop 往往无法正常工作。
- 忘记 async rollout（`rollout.mode=async`）会降低工具调用吞吐。
- 若样本未带 `agent_name`，会退回 `default_agent_loop`（默认是单轮）。
- 多轮工具场景建议先做 SFT，让模型学会工具调用格式，再上 RL。
