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
