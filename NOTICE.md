# Third-Party Notices / 第三方来源与方法出处声明

本插件仓库：https://github.com/CoolWind-NightRain/dsh-flash1214-guard
本插件代码采用 MIT License（见 `LICENSE`）。其中引用、改写或改编自第三方的方法与素材，版权和署名权归各自原作者所有，具体来源如下。

---

## 1. karminski/deepseek-v4.1-flash-1214-issue-pov（核心方法与基向量来源，MIT）

- Source: https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov
- Commit verified: `6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2` (main at time of development, 2026-12-30)
- License: MIT (Copyright (c) 2026 karminski); full license text in `LICENSE.upstream`.

Bundled/adapted from that repository:

1. **子空间基向量文件** `assets/subspace_L15_1214.pt` — copied byte-for-byte from `results/fix/subspace_L15_1214.pt`.
   - SHA-256: `7c323207748da41b8a653bf81c77b9f888a557741bdf46c4a26edd066d643297`
   - Contents verified independently: `layer = 15`, `basis` shape `[2, 20480]` (float32), orthonormal rows (`||b0||^2 ≈ 1.0000003`, `||b1||^2 ≈ 0.9999998`, `b0·b1 ≈ 5.95e-9`).
2. **中性系统提示词块（`src/prompt.ts` 的 `REFERENCE_SYSTEM_PROMPT`）** — verbatim text from the upstream README / `results/l2_tools_mitigation.md` (measured system delta = 270 tokens; measured 0/204 opening anomalies on DeepSeek official API and Volcengine). Upstream also documents that `very ×270` padding still has 1–3% residual corruption — this plugin deliberately uses normal behavioral sentences instead of `very` repetition.
3. **第 15 层二维正交子空间投影数学方法** (`v = v - (v @ basis.T) @ basis` applied to the flattened 4×5120 Hyper-Connection residuals after layer `i == 15`, all token positions including BOS) — method from upstream README, `results/final_report_zh.md` §8, and upstream's `model.py` patch snippet. Upstream measured recovery: chat 0/5→5/5, thinking 2/5→5/5, controls 10/10, 265 word-boundary crashes 6→0, perplexity −0.055 nats/token (CPU small-sample; standard benchmarks and vLLM/SGLang not verified by upstream).
4. **Agent 能力改善方法（`reasoning_effort=max` 与不可逆操作前流程自查规则）** — adapted from upstream `agent-pov` / `results` reports (upstream blind-box results: `reasoning_effort=max` 5/59→14/59; pre-irreversible-action self-check flow rule 3/16→11/16; fear-based threat prompts counterproductive). Upstream warns threat wording backfires on 1214, so `AGENT_PROCESS_RULES_TEXT` uses process rules rather than threats.

---

## 2. 横评视频与转录稿（问题线索与触发来源）

- 视频标题（按本地文件名整理）：**《谁是 Flash 真神？12 款国产模型横评，现场给模型动手术！》**
- 本地转录稿文件：`谁是_Flash_真神_12_款国产模型横评,_现场给模型动手术!.44846481824.txt`
- 具体引用位置（按转录稿行号）：
  - 第 35 行：描述 1214 在不挂系统提示词、输入 `Hi`、温度 0 下于 `How can` 后崩坏的症状。
  - 第 46 行：给出修复方案与补丁网址 `https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov`（该句中的 `DeepSeek-v4.1-flash-1241` 为 `1214` 的转写串号）。
  - 第 56 行：提到“恐吓术”提示词对 1214 起反效果、“每次做不可逆操作之前必须先进行检查”的流程规则有效（转录口述数字与上游仓库 `agent-pov` 报告口径略有差异，本插件 README 与配置默认值以**上游仓库可核验数据**为准并标注差异）。
  - 视频口述的“搬 22 个专家”等说法与上游仓库实测（关专家/调路由偏置恢复 0/5，E180 只是放大器）不一致，本插件**未采用**该方案。

---

## 3. 其他参考与原创部分

- **DeepSeek 官方推理代码**：`model.py` 补丁器匹配的锚点结构（`class Transformer`、`for i, layer in enumerate(self.layers):`、`h, pre_mix = layer(...)` 及 4 份 Hyper-Connection 残差布局）来自 DeepSeek-V4.1-Flash 官方仓库公开推理代码的接口结构。DeepSeek model weights and official `inference/model.py` files remain under DeepSeek's own licenses and are never distributed by this plugin.
- **DSH 宿主与社区插件兼容接口**：挂载点 `system-prompt/assemble`、`llm/stream`、`markAgentLoopRequest` / `isAgentLoopRequest` WeakSet 标识、`Config` schemastery `.volatile()` 规范均基于 DeepSeek Harness `0.4.0-rc.1` 宿主源码接口；与 `dsh-flash-presets`、`dsh-llm-openai-completions`、`dsh-purge-community` 等的共存方式对照其公开插件实现适配。
- **本插件原创工程实现**：`system-prompt/assemble` 动态后处理与 token 估算补齐算法、开场流缓冲检测与防重入重试包装器（`src/stream-guard.ts` 中的乱码特征规则针对上游公开样本编写）、请求防冻结克隆与 WeakSet 传递（`src/request-rewrite.ts`）、Node 与 Python 双语言非破坏式补丁/回滚工具（`src/patcher.ts`、`runtime-patch/`）、实验性 `register_forward_hook` 适配脚本（`runtime-patch/vllm_sglang_hook_experimental.py`，非上游官方实现）均为本项目编写。
