# dsh-flash1214-guard (English overview)

A DeepSeek Harness (DSH) plugin for the **DeepSeek-V4.1-Flash-1214** opening-collapse bug documented at
https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov (verified commit `6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2`, checked 2026-12-30).

> Naming note: the checkpoint is **1214** (Dec 14); `1241` in the video transcript/user prompt is a label typo. The default matcher covers both (`1214` and `1241`, case/separator variants and Volcengine's `deepseek-v4-1-flash-1214-261214`) without matching `1017` or other models. Official rolling alias `deepseek-flash` is opt-in via `extraModelPatterns`.

## What it does

1. **Neutral system-prompt padding (`system-prompt/assemble`)**: for matching models only, appends normal behavior/style guidance (upstream verbatim block with a measured 270-token delta, 0/204 anomalies on DeepSeek and Volcengine) until estimated system tokens reach `minSystemTokens` (default 340). Placed at order 10500 (after persona suffix 10200) to preserve prefix cache. Removed cleanly when switching to non-target models. Never touches `complete` sections.
2. **Request-level backstop (`llm/stream`)**: covers `complete` prompt presets and hand-built one-shot requests. Re-issues via `ctx.llm.stream(nextOptions)` — never mutates deep-frozen loop requests, preserves host `markAgentLoopRequest` WeakSet identity and uses symbol-based reentrancy guards.
3. **Pre-yield opening corruption guard**: buffers at most `streamGuardHoldChars` (default 280) opening chars of non-thinking, non-auxiliary responses (thinking deltas and tool calls pass through immediately). On high-confidence upstream corruption signatures (`<ds_safety>`, `【can】`, `Rule? Wait`, newline+repeated `can`, CJK immediately after `How can`), closes the bad stream and retries once with reinforcement **before any chunk reaches the session/UI**. Bounded retries (default max 1), fail-open on budget exhaustion, respects `AbortSignal`.
4. **Local layer-15 projection patcher**: bundles upstream `subspace_L15_1214.pt` (SHA-256 `7c323207...3297`, verified `[2, 20480]` orthonormal basis) and applies the exact layer-15 orthogonal projection (`v = v - (v @ basis.T) @ basis` over concatenated Hyper-Connection residuals, all positions including BOS) to official `inference/model.py` via non-destructive in-place patching with `.bak` backup, Python `ast.parse` preflight, atomic writes and surgical marker rollback. Never edits model weights.

## Compatibility notes (verified against DSH 0.4.0-rc.1 host sources)

- Cordis `waterfall` `next()` takes **no arguments** — this plugin never calls `next(modifiedOptions)` expecting replacement, and never mutates frozen inputs.
- No static `systemPrompt.section` pollution across models; dynamic sections flow through standard `systemUpdates()`.
- Coexists with `dsh-llm-openai-completions` (`prepend+global` short-circuit transport takeover), `dsh-flash-presets` (`system-prompt/assemble` prompt-cache stabilization), `dsh-purge-community` (`complete` prompts and retry wrappers), and compaction/session-title auxiliary calls (`purpose` calls bypass stream buffering).
- Optional peerDependencies on all `@deepseek-ai/*` packages (host-resolved; zero bundled duplicates). Lifecycle-bound cleanup via Cordis effects/fibers. All 13 config fields are `.volatile()` for hot settings edits.

## Install & local patch CLI

## Source & attribution

- **Primary method & basis source (MIT, © 2026 karminski)**: https://github.com/karminski/deepseek-v4.1-flash-1214-issue-pov (commit `6c1ec2b8ad190ef513c34689eb6b303e0fbb71b2`). Bundled `assets/subspace_L15_1214.pt` is copied byte-for-byte from `results/fix/subspace_L15_1214.pt`; the neutral system prompt block is verbatim from upstream README / `results/l2_tools_mitigation.md`; the layer-15 orthogonal projection formula comes from upstream README / `results/final_report_zh.md` §8; Agent flow-rule and `reasoning_effort` ideas come from upstream `agent-pov` reports. Full MIT text in `LICENSE.upstream`.
- **Video lead**: 《谁是 Flash 真神？12 款国产模型横评，现场给模型动手术！》 (transcript lines 35, 46, 56; line 46 links to karminski's repo above and mis-transcribes `1214` as `1241`). The video's "move 22 experts" remark is NOT used (upstream measured 0/5 recovery from disabling experts).
- **Original to this plugin**: DSH waterfall integration, token estimation/padding, pre-yield stream corruption detector & bounded retry, freeze-safe request cloning, Node/Python non-destructive patch/restore tools. See `NOTICE.md`.

```bash
dsh plugin --profile desktop add "github:CoolWind-NightRain/dsh-flash1214-guard"
# or install from a local folder / .tgz:
dsh plugin --profile web add file:<absolute path to this directory>
# or via DSH desktop Plugin Manager; restart profile after install.
```

Local `model.py` layer-15 projection patch (independent of DSH process; restart your Python server after applying/restoring):
```bash
node runtime-patch/patch_cli.mjs verify-basis
node runtime-patch/patch_cli.mjs check   --model-py /path/to/inference/model.py
node runtime-patch/patch_cli.mjs apply   --model-py /path/to/inference/model.py
node runtime-patch/patch_cli.mjs restore --model-py /path/to/inference/model.py

# Pure-Python equivalent (stdlib only, cross-compatible marker protocol):
python runtime-patch/l15_official_patch.py apply --model-py /path/to/inference/model.py
```

Experimental, never auto-installed vLLM/SGLang forward-hook helper: `runtime-patch/vllm_sglang_hook_experimental.py` (explicitly **untested upstream**).

See `README.md` for full configuration reference, evidence tables, compatibility rationale, and test records. License: MIT (`LICENSE`); upstream third-party notices and MIT license in `NOTICE.md` / `LICENSE.upstream`.
