# dsh-flash1214-guard

DeepSeek Harness（DSH）插件：针对 **DeepSeek-V4.1-Flash-1214** 在短/无系统提示词下输出开场乱码（`How can` 后接 `<ds_safety>`、`【can】`、无关新文档等）的**组合修复与防护**，并附带**第 15 层正交子空间投影补丁**的安全安装、校验与回滚工具。

- 本插件仓库：https://github.com/CoolWind-NightRain/dsh-flash1214-guard

## 0. 相关方法与资料来源声明（必读）

本插件是对上游公开修复方法的 **DSH 工程化集成**，核心修复原理和基向量均非本插件首创。完整版权与逐条出处见 [`NOTICE.md`](./NOTICE.md)，上游 MIT 许可证原文见 [`LICENSE.upstream`](./LICENSE.upstream)。

| 来源 | 出处详情 | 本插件使用了什么 |
|---|---|---|
| **核心修复仓库（主要来源，MIT）** | **karminski** 的 [`deepseek-v4.1-flash-1214-issue-pov`](https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov)，核对 commit `6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2`（核对日期 2026-12-30），MIT © 2026 karminski | ① `subspace_L15_1214.pt` 原样字节复制（`results/fix/subspace_L15_1214.pt`，SHA-256 已核验）；② 中性系统提示原块逐字引用（上游 README / `results/l2_tools_mitigation.md`，实测 270 token、0/204 异常）；③ 第 15 层二维正交子空间投影公式 `v - (v @ basis.T) @ basis`（上游 README 与 `results/final_report_zh.md` §8）；④ `reasoning_effort=max` 与“不可逆操作前自查流程”思路（上游 `agent-pov` 盲盒测试数据） |
| **线索视频（横评与推荐入口）** | **《谁是 Flash 真神？12 款国产模型横评，现场给模型动手术！》**（本地转录稿 `谁是_Flash_真神_12_款国产模型横评,_现场给模型动手术!.44846481824.txt`） | 视频第 35 行给出 `Hi` 短提示崩坏症状；第 46 行给出上述 GitHub 补丁网址（该行把 `1214` 串写为 `1241`）；第 56 行给出“恐吓无效、流程规则有效”的实验现象。视频口述的“搬 22 个专家”与上游实测不符，**未采用** |
| **官方代码与宿主生态** | DeepSeek-V4.1-Flash 官方 `inference/model.py`（锚点结构）；DeepSeek Harness `0.4.0-rc.1`（Cordis 4 waterfall、`dsh-llm` 等接口） | `model.py` 补丁锚点匹配、DSH 插件挂载接口与 `dsh-flash-presets` 等插件的共存适配 |
| **本插件原创工程部分** | 本项目（MIT © 2026 CoolWind-NightRain） | token 估算与动态段落后处理、流式开场拦截与有限重试包装器、防冻结请求克隆、Node/Python 双语言安全补丁与回滚器、实验性 vLLM/SGLang forward hook 脚本 |

---

## 1. 先对齐事实（含视频口述与上游报告的出入）

1. **模型编号是 `1214`，不是 `1241`。** 上游仓库、权重文件名（`subspace_L15_1214.pt`）和火山方舟模型 ID（`deepseek-v4-1-flash-1214-261214`）都是 `1214`（12 月 14 日检查点）；字幕第 46 行与提问中的 `1241` 属于口误/转写串号。本插件默认模型正则**同时兼容 `1214` 与 `1241` 写法**以及大小写/分隔符变体，同时**绝不误伤 `1017`、Kimi 等其他模型**。
2. **症状与触发条件（上游实测）：**
   - 无 system prompt 或很短时，用户输入 `Hi`，回复常在 `Hi there! How can` 后崩坏：温度 0 下 DeepSeek 官方 API 与火山方舟均为 **30/30 异常**；12 种提示词混合自然生成约 **23%–25%** 异常。
   - 对字形敏感：`How can`（小写 c）触发，`How Can`、`How could` 正常；**调低温度无效**；长上下文 Agent 盲盒任务 128 局中未出现该乱码。
   - 概率分布异常时接近“一篇新文档的开头”（换行、`#`、`<`、审核日志等）。
3. **根因与“为什么关专家没用”：**
   - 第 **15–17 层**写入“文档开头”特征 → 第 **20 层**专家 **E180** 把它异常放大（激活范数从约 630 涨到约 24,000，与 BOS 位置余弦相似度 0.96）→ 模型“失忆”，以为要另起一篇文章。
   - 上游干预实验：**调路由偏置或屏蔽 E180/E320/E121 恢复 0/5，且破坏正常样本**（E180 只是放大器）。关闭 Engram 虽能让部分测试恢复，但会影响依赖它的能力。
   - 真正有效的是**第 15 层之后的二维子空间投影**（见下文第 4 层），而不是像视频里说的靠搬掉 22 个专家硬堵。
4. **API 规避的数据差异：** 上游报告记录“约 270 token 的正常中性 system prompt”把开场异常压到 **0/204**（DeepSeek 与火山均为 0/204）；而 `You are a very ×270 helpful assistant.` 仍有 **1%–3% 残留**（3/96、1/96）且模型会评论“你发了好多 very”。因此本插件默认只写**正常行为/格式说明**，不用 `very` 灌水。
5. **DSH 里为什么平时不容易看到？** 视频和上游都提到：主流 Harness 的系统提示词本身就远超 270 token（本次在真实 DSH 0.4.0 `headless` 中实测默认系统提示约 2900+ 字符，远超阈值）。但在 `complete` 精简提示词、一次性短 system prompt 调用、自定义 preset 或残余 1% 抖动下，仍值得有防线。

---

## 2. 插件的四层防护与修复

| 层级 | 挂载点 | 作用与机制 |
| --- | --- | --- |
| **第 1 层：中性系统提示补齐（主防线）** | `system-prompt/assemble` waterfall（`prepend + global`） | 仅当 `context.modelSelection`（或回退的 `session.requestContext()`）命中目标模型时，估算当前 system sections 总 token；不足 `minSystemTokens`（默认 **340**，高于上游 270 阈值留出 tokenizer 余量）时，追加**上游原版的正常行为说明段**按自然句补齐到目标。已有长提示词只追加可选的简短流程规则；切到非目标模型自动移除本段。 |
| **第 2 层：请求级兜底** | `llm/stream` waterfall（`prepend + global`） | 处理 `complete` 系统提示（宿主会在 waterfall 后强制恢复唯一 complete 段）或手工一次性调用（`options.system` / 前导 system 消息过短）以及显式 `reasoningEffort` 覆盖。用克隆的新请求经 `ctx.llm.stream(newOptions)` 重发，**绝不改深冻结原请求**，并保留 `markAgentLoopRequest` WeakSet 标识与防重入深度标记。 |
| **第 3 层：开场乱码流拦截（保底）** | `llm/stream` 返回流包装 | 对非思考、非辅助 `purpose` 的目标模型请求，先暂存开场文本（最多 `streamGuardHoldChars` 字符，默认 280；遇到思考增量或工具调用立即原样放行）。若在未吐出任何 chunk 前检测到 `<ds_safety>`、`【can】`、`Rule? Wait`、换行重复 `can`、紧跟中文等上游真实特征，关闭旧流并追加抗崩坏说明重试一次（默认最多 1 次）。超限仍异常则原样输出（fail-open，绝不卡死）；用户取消信号立即生效不重试。 |
| **第 4 层：本地推理第 15 层投影补丁（根因级）** | 打包的 `assets/subspace_L15_1214.pt` + Node/Python 补丁器 + `flash1214_guard` 工具 | 对官方 `inference/model.py` 的 `Transformer.forward` 在第 15 层后插入上游原样数学公式：`v = v - (v @ basis.T) @ basis`（4 份 Hyper-Connection 残差拼成 20480 维一起投影，**所有位置含 BOS 都处理**，KV cache 增量解码兼容）。不改任何权重文件。 |

### 第 4 层的实测数据（上游数据，非本插件编造）

| 指标 | 修复前 | 第 15 层投影修复后 |
|---|---|---|
| chat 出错样本恢复 | 0/5 | **5/5** |
| thinking 出错样本恢复 | 2/5 | **5/5** |
| 正常对照样本保持 | 5/5（chat） | **5/5（chat）** / 10/10 合计 |
| 265 个未参与拟合的词边界崩溃数 | 6 | **0** |
| 语料平均困惑度变化 | — | 每 token −0.055 nats |

> 上游声明：本地补丁只在 CPU 上做了小样本验证，未跑标准基准，也未测工具调用、长上下文、代码和数学能力；thinking 部分样本与拟合样本有重合。**vLLM / SGLang 上游明确说没有测试过**。本插件严格区分“上游已验证”和“实验性辅助”。

---

## 3. 为什么对主流插件友好（兼容性设计）

本机装有 DSH 桌面版 `0.4.0-rc.1` 和一批主流社区插件，插件设计直接对照了宿主源码与以下插件的实际挂载方式，而不是只看 README：

- **不改共享对象与深冻结请求**：Cordis 4 的 waterfall `next()` **不接收新参数**（源码 `cordis/lib/index.js` 中 `const next = () => dispatch()`），Agent 循环请求又是 `deepFreeze` 的。很多插件调 `next(opts)` 其实没生效。本插件在 `system-prompt/assemble` 返回**全新的浅拷贝对象与 sections 数组**（保留其他插件 section 的对象引用不动），在 `llm/stream` 里通过新建请求重发，**从不做原地修改**。
- **不依赖静态 `systemPrompt.section` 常驻**：不把段落塞进全局 `section` 注册表，避免模型切换后旧段落残留、退役通知或污染所有其他模型；完全由每次 `assemble` 动态计算并通过宿主原生 `systemUpdates()` 准入（section 文本不变时 `systemUpdates()` 返回空，不刷会话日志）。
- **前缀缓存友好**：段落默认 `order: 10500`，排在宿主 `DEPLOYMENT_PERSONA_SUFFIX`（10200）之后，现有系统提示前缀逐字节不变，利于 KV cache 命中；`interpolate: false` 避免 `{{...}}` 变量插值干扰。
- **与 `dsh-flash-presets`（prompt-cache / preset 段落管理）共存**：监听器设为 `prepend: true`，使 `await next()` 之后的逻辑**最后执行**，测量的是其他插件处理完的最终 sections；不移动、不删除他人 section。若遇到 `complete: true` 段（宿主会强制恢复唯一段落），主动让位给 `llm/stream` 请求级兜底。
- **与 `dsh-llm-openai-completions`（传输接管）共存**：它用 `prepend: true, global: true` 短路 `llm/stream`。本插件同样 `prepend + global`，放在它前面接管请求修改，但最终仍通过 waterfall 交给它的接管适配器 `stream(options)`，**不接管 provider 路由、不改 baseURL**。已有模拟其“短路不调 `next()`”的专项共存测试通过。
- **与 `dsh-purge-community`（拒绝重试 / 自动继续）共存**：拒绝重试默认关闭；本插件的流重试只在**零 chunk 已交付**时触发且最多一次，不会把半截文本喂给它；重试走一次新 waterfall（遵守 Cordis `next()` 只能调一次的规则）。
- **与 `dsh-context` / `dsh-live-compact` / 会话标题插件共存**：
  - 跳过所有带 `purpose`（如 `compaction`、`session-title`）的流缓冲拦截，不影响压缩和标题生成延迟语义。
  - 重发请求通过宿主 `@deepseek-ai/dsh-llm` 的 `markAgentLoopRequest` 打上同一个 WeakSet 标记（`dsh-session-title` 等用 `isAgentLoopRequest` 判断，`WeakSet` 是模块私有的，所以必须引用宿主包而不是打包副本——本插件用 `tsc` 外置编译，绝不打包宿主模块）。
- **服务依赖解耦**：不声明硬性 `inject: ['llm']` 或 `inject: ['tools']`；读取 `llm` 用非严格 `ctx.reflect.get('llm', false)`，注册工具用 `ctx.inject(['tools'], ...)` 软依赖。最小 profile 没有 `tools` 服务时插件照常防护。
- **可彻底卸载**：所有监听器和工具都注册在 Cordis `effect` / fiber 上，卸载插件自动清理（已在测试中验证 `fiber.dispose()` 后不再拦截）。
- **诚实边界**：无法对“任意未知未来插件”承诺绝对零冲突。若你装了会改写 `llm/stream` 底层 adapter 或强制 hook 排序的插件，可用设置里的 `streamGuard: false` 或 `enabled: false` 二分定位，不需要卸载其他插件。

---

## 4. 安装与使用

> **安全说明**：第三方插件代码会以 DSH 进程的用户权限运行；本插件访问本地文件仅限你显式传给工具的 `model_py_path`（本地 `model.py` 补丁）和插件自带 `assets` 目录，不读取或发送你的密钥、Cookie 或会话内容到任何网络服务（补丁/状态工具零网络请求）。

### 4.1 安装到 profile

前提：Node 22+ 运行环境（DSH 0.4.x 本身要求 Node 22/24）；仓库与安装包均已预编译 `lib/`，**安装时无需执行 TypeScript 编译，也零运行时 npm 依赖下载**（所有 `@deepseek-ai/*` 均声明为 optional peerDependencies，由宿主 Loader 解析）。

方式 A：从 GitHub 仓库安装（仓库已包含预编译 `lib/` 与 `assets`）：
```bash
dsh plugin --profile desktop add "github:CoolWind-NightRain/dsh-flash1214-guard"
# 装到 web profile 则把 --profile desktop 改成 --profile web
```

方式 B：从本地目录或打包好的 `.tgz` 安装：
```bash
dsh plugin --profile desktop add file:C:/path/to/dsh-flash1214-guard
# 或：dsh plugin --profile desktop add file:C:/path/to/dsh-flash1214-guard-1.0.0.tgz
```
如果 `pnpm` 不在系统 PATH（Windows 常见），可在 DSH 桌面端的**插件管理界面**通过 GitHub 地址/本地目录/压缩包安装，或把 DSH 自带的 `pnpm`（`~/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/pnpm/bin`）加入 PATH 后再执行上面命令。安装后**重启 DSH 桌面端（或重载对应 profile）**才会加载。

### 4.2 配置项（设置面板或 profile YAML patch）

全部字段均为 `.volatile()`，支持设置面板热更新。YAML 覆盖示例（写进你的 profile patch 或 `~/.dsh/cordis.patch.yml` 时注意 id 唯一）：

```yaml
- id: dsh-flash1214-guard
  config:
    minSystemTokens: 340
    agentProcessRules: true
    streamGuard: true
    # reasoningEffort: max   # 可选：开启后强制目标模型 max 思考强度（默认 '' 不改）
```

| 字段 | 默认值 | 说明 |
|---|---|---|
| `enabled` | `true` | 总开关（关闭后所有钩子原样放行） |
| `modelPattern` | `deepseek[-_.\s]*(?:v?4[-_.\s]*1[-_.\s]*)?flash[-_.\s]*(1214\|1241)` | 不区分大小写的目标模型正则（匹配 1214 与 1241 及火山带日期后缀的 ID） |
| `extraModelPatterns` | `[]` | 额外模型 ID 正则列表（例如官方滚动别名 `deepseek-flash` 可加 `"^deepseek-flash$"`；注意别名未来可能指向已修复的新权重） |
| `excludeModelPatterns` | `[]` | 排除正则列表（优先级高于一切包含规则） |
| `providerFilter` | `[]` | 限定 provider 路由名（小写精确匹配）；空数组表示所有 provider |
| `minSystemTokens` | `340` | 系统提示估算 token 下限（上游阈值 ≥270，实测含 `Hi` 在 280 左右）；允许 280–2000 |
| `promptSectionOrder` | `10500` | 追加段在系统提示中的排序（默认在 persona suffix 10200 之后，保护前缀缓存） |
| `agentProcessRules` | `true` | 对目标模型追加简短“不可逆操作前自查后果/备份”规则（上游盲盒 3/16→11/16 相关结论，非恐吓措辞） |
| `reasoningEffort` | `''` | 留空不改推理强度；设为 `'max'` 可强制目标模型最大思考（会增加思考 token 成本） |
| `streamGuard` | `true` | 是否启用开场流缓冲与崩坏重试（关闭后仍保留系统提示防护，零流缓冲延迟） |
| `streamGuardMaxRetries` | `1` | 单次请求最多重试次数（0–2） |
| `streamGuardHoldChars` | `280` | 非思考开场最多暂存字符数（80–800），越过往后正常内容越不被拦截 |
| `registerTool` | `true` | 是否注册 `flash1214_guard` 状态/本地补丁管理工具（状态返回里包含 `enabled` 状态） |

### 4.3 模型侧自查工具 `flash1214_guard`

你可以在对话里让模型调用，或自己查看：
- `action: "status"`（可传 `model` 测试某模型 ID 是否会被判定为目标模型）——返回当前配置、命中情况、会话内统计计数（补齐次数、请求兜底重发次数、乱码重试次数）和内置 `.pt` 哈希验证结果，**不含任何对话正文或密钥**。
- `action: "verify_basis"` —— 校验打包的 `subspace_L15_1214.pt` 是否严格等于上游 SHA-256。
- `action: "check_model_py"` / `"patch_model_py"` / `"restore_model_py"`（需显式传 `model_py_path`）—— 管理本地官方 `model.py` 的第 15 层投影 hook。模型不会因为你自己说“修一下”就乱改：工具描述明确要求**只有用户明确授权修改指定本地服务文件时**才调用补丁动作。

---

## 5. 本地部署的根因级投影补丁（离线/命令行同样可用）

`assets/subspace_L15_1214.pt` 已从上游原样打包，SHA-256 为：
`7c323207748da41b8a653bf81c77b9f888a557741bdf46c4a26edd066d643297`
（独立验证过：`layer = 15`、`basis` 为 `[2, 20480]` float32，两行正交归一：`||b0||²≈1.0`、`||b1||²≈1.0`、内积 `≈5.9e-9`）

### 使用 Node CLI（内置在插件里）
```bash
# 1. 校验向量文件
node runtime-patch/patch_cli.mjs verify-basis

# 2. 检查目标 model.py 锚点（只读）
node runtime-patch/patch_cli.mjs check --model-py /path/to/inference/model.py

# 3. 打补丁（自动先写 model.py.l15-1214.bak 备份，把 .pt 复制到 model.py 同目录，并通过 Python ast.parse 校验后才原子替换）
node runtime-patch/patch_cli.mjs apply --model-py /path/to/inference/model.py

# 4. 回滚（精确移除插件标记块；若你之后改过同文件的其他行也会保留，并报告是否逐字节还原）
node runtime-patch/patch_cli.mjs restore --model-py /path/to/inference/model.py
```

### 使用纯 Python CLI（GPU 服务器上没有 Node 时）
`runtime-patch/l15_official_patch.py` 只用 Python 标准库，且与 Node/DSH 工具**共用同一套标记协议**（测试已覆盖“Node 打补丁 → Python 回滚”和“Python 打补丁 → Node 回滚”字节一致）：
```bash
python runtime-patch/l15_official_patch.py apply --model-py /path/to/inference/model.py
python runtime-patch/l15_official_patch.py check --model-py /path/to/inference/model.py
python runtime-patch/l15_official_patch.py restore --model-py /path/to/inference/model.py
```

打补丁或回滚后，**必须重启你的 Python 推理服务进程**才会生效。回滚成功后可以把残留的 `<model.py>.l15-1214.bak` 自行删除（插件不会擅自删你的备份）。

### vLLM / SGLang 实验性支持（未上游验证）
`runtime-patch/vllm_sglang_hook_experimental.py` 提供一个 `register_forward_hook` 包装器 `attach_layer15_subspace(model, basis_path=...)`，可挂到引擎加载后的 `model.layers[15]`（或 `model.model.layers[15]`）模块输出上：
- 仅当输出形状为 `[B, S, hc, dim]` 或最后一维恰为 `20480` 时执行投影；形状不符**只警告并跳过**（或设 `strict=True` 抛错），绝不乱改张量。
- 本插件**不会**自动改写 `site-packages` 里的 vLLM/SGLang 源码；使用前请阅读文件顶部 docstring，在你的推理进程内模型加载完成后手动挂载并自行评测。

---

## 6. 测试与验证记录（2026-12-30）

在 Windows + 本机 DSH `0.4.0-rc.1`（宿主 Cordis、schemastery、`dsh-llm`、`dsh-tools` 真实模块）上验证：

1. **构建**：Node `v22.23.4` + `tsc`（不打包宿主模块）零错误；`Config` 被真实 DSH Loader `--dump-config-schema` 完整提取（13 个 volatile 字段与默认值）；`--dump-config` 正确组合 `cordis.patch.yml` 挂载项。
2. **自动化测试**：`npm test` 共 **17 个测试文件用例全部通过**，覆盖：
   - 1214/1241/火山 ID 匹配与非目标模型零误伤、排除优先级、坏正则容错。
   - token 估算校准、自然句补齐长度边界、上游 5 类乱码样本 100% 命中与正常代码/中文 0 误报。
   - 真实宿主 Cordis waterfall（含拒绝非 global 监听器的 scoped filter）与其他 prompt 插件并存、`complete` 段让位、模型切换清理、插件 dispose 清理。
   - 深冻结 loop 请求不被修改、`markAgentLoopRequest` WeakSet 身份保留、防重入不无限递归。
   - 模拟 `dsh-llm-openai-completions` `prepend+global` 短路接管适配器时仍能正常服务修改后的请求。
   - 流乱码零泄露重试一次、超限 fail-open、取消信号关闭底层迭代器且不重试、思考与辅助 `purpose` 请求直通。
   - 本地 `model.py` LF/CRLF 补丁、`ast.parse` 预检、幂等、备份保留、surgical 回滚、Node/Python 交叉兼容、冲突 `.pt` 拒绝覆盖。
3. **真实 DSH `headless` 端到端（隔离临时 `DSH_HOME`，本机回环 mock 模型，无真实密钥，不碰 `~/.dsh`）**：
   - 对照组（禁用本插件）：`dsh headless "Hi"` 最终标准输出为被污染的 `Hi there! How can<ds_safety>[分类]政治</ds_safety>`。
   - 启用本插件：DSH 会话与最终输出只收到干净的 `Hi there! How can I help you today?`；插件在吐出任何 token 前拦截第一次乱码并自动发起第 2 次对话请求；短系统提示词的会话标题请求被准确注入了中性提示段（对照组未注入）。

复跑方式：
```bash
# 单元 + 集成测试
cd C:/Users/Administrator/WorkBuddy/2026-12-30-04-51-52/dsh-flash1214-guard
npm test

# 真实 headless 端到端（需先在隔离 DSH_HOME 的 headless profile 里 pnpm add 本插件并加入 dsh.profile.bundles）
set DSH_HOME=<隔离的测试 DSH_HOME 路径>
set DSH_BIN=D:\Program Files\DeepSeek Harness\resources\app\dsh\node_modules\@deepseek-ai\dsh\lib\bin.js
node scripts/e2e-headless.mjs
```

---

## 7. 已知限制与风险

- **token 数是估算值，不是精确分词器结果**：上游强调以 `usage.prompt_tokens`（带一句 `Hi` 时建议 ≥280）为准。本插件默认目标 340 估算 token 并用保守中文权重（0.85/字）减少漏补；如果你的环境能在 `usage` 里观察到仍然偏低，把 `minSystemTokens` 调到 `360–380` 即可。
- **流兜底的重试成本**：`streamGuard` 真正触发乱码时会产生一次额外的模型请求（上游服务端已处理首请求 token 可能计费）。默认上限 1 次，对非目标模型、思考流和 `purpose` 辅助调用零额外请求。
- **非思考回复首字延迟**：`streamGuard` 开启时，纯文本非思考回复会等开头最多 `streamGuardHoldChars`（默认 280）字符再开始显示；Flash 模型生成很快，体感影响很小。若在意首字即时显示，设 `streamGuard: false` 即可完全关闭缓冲（仍有系统提示主防线）。
- **本地补丁适用边界**：只自动修改包含 `class Transformer` 和单行 `h, pre_mix = layer(...)` 的官方 `inference/model.py` 结构；遇到多行 `layer(...)`、非 HC 4 拷贝布局或不存在的文件会**拒绝写入并保留原文件**。原权重 safetensors 永远不会被修改。
