import { defineTool } from '@deepseek-ai/dsh-tools';
import { BASIS_FILENAME, BASIS_SHA256, bundledBasisPath, checkModelPyFile, patchModelPyFile, restoreModelPyFile, verifyBasisFile, } from './patcher.js';
import { estimateTokens, REFERENCE_SYSTEM_PROMPT } from './prompt.js';
import { isTargetModel, resolveConfig } from './config.js';
export function createGuardTool(getRawConfig, stats) {
    return defineTool({
        name: 'flash1214_guard',
        description: 'Inspect or manage the DeepSeek-V4.1-Flash-1214/1241 opening-collapse fix. Use action="status" to check plugin protection status and test a model id, ' +
            'action="verify_basis" to verify the bundled subspace_L15_1214.pt SHA-256, action="check_model_py" to inspect a local official inference/model.py, ' +
            'and ONLY when the user explicitly asks to modify local serving code, action="patch_model_py" or "restore_model_py" with an explicit model_py_path. ' +
            'patch_model_py writes an in-place hook with automatic .bak backup and ast.parse validation (restart of the Python serving process is required). ' +
            'Never pass a model.py path the user did not authorize.',
        parameters: {
            action: {
                type: 'string',
                required: true,
                enum: ['status', 'verify_basis', 'check_model_py', 'patch_model_py', 'restore_model_py'],
                description: 'Operation to perform.',
            },
            model_py_path: {
                type: 'string',
                description: 'Absolute path to local official DeepSeek inference/model.py (required for check_model_py, patch_model_py, restore_model_py).',
            },
            basis_path: {
                type: 'string',
                description: 'Optional custom path to subspace_L15_1214.pt; defaults to the bundled upstream-verified asset.',
            },
            model: {
                type: 'string',
                description: 'Optional model id to test against the target model matcher (e.g. deepseek-v4.1-flash-1214).',
            },
            force: {
                type: 'boolean',
                description: 'For restore_model_py only: restore from .bak backup even when hook markers were already removed manually.',
            },
        },
        output: {
            schema: {
                type: 'object',
                additionalProperties: false,
                properties: {
                    text: { type: 'string', required: true },
                    ok: { type: 'boolean', required: true },
                    report: { type: 'object', additionalProperties: true, required: true },
                },
            },
            render: (_args, value) => [{ type: 'text', text: value.text }],
        },
        isConcurrencySafe: (args) => args.action === 'status' || args.action === 'verify_basis' || args.action === 'check_model_py',
        async execute(args) {
            const cfg = resolveConfig(getRawConfig());
            const runAction = args.action;
            let report = {};
            let ok = true;
            let text = '';
            if (runAction === 'status') {
                const basis = verifyBasisFile(args.basis_path);
                const modelMatch = args.model !== undefined ? isTargetModel(cfg, args.model, undefined) : undefined;
                report = {
                    enabled: cfg.enabled,
                    modelPattern: cfg.modelPattern,
                    extraModelPatterns: cfg.extraModelPatterns,
                    providerFilter: cfg.providerFilter,
                    minSystemTokens: cfg.minSystemTokens,
                    agentProcessRules: cfg.agentProcessRules,
                    streamGuard: cfg.streamGuard,
                    streamGuardMaxRetries: cfg.streamGuardMaxRetries,
                    streamGuardHoldChars: cfg.streamGuardHoldChars,
                    referencePromptEstimatedTokens: Math.round(estimateTokens(REFERENCE_SYSTEM_PROMPT)),
                    ...(modelMatch !== undefined ? { queryModel: args.model, matchesTarget: modelMatch } : {}),
                    basisAsset: basis,
                    sessionStats: { ...stats },
                    layersFixBundledFile: bundledBasisPath(),
                };
                ok = basis.ok || cfg.enabled; // Prompt guard still works even if basis asset missing.
                text =
                    `flash1214-guard: enabled=${cfg.enabled}, minSystemTokens=${cfg.minSystemTokens}, streamGuard=${cfg.streamGuard} (maxRetries=${cfg.streamGuardMaxRetries}). ` +
                        (modelMatch !== undefined ? `Model "${args.model}" matchesTarget=${modelMatch}. ` : '') +
                        `Bundled basis asset verified=${basis.matchesUpstream}. Session stats: sectionsPadded=${stats.promptSectionsPadded}, backstopReissues=${stats.streamBackstopReissues}, corruptionRetries=${stats.corruptionRetries}.`;
            }
            else if (runAction === 'verify_basis') {
                report = verifyBasisFile(args.basis_path);
                ok = report.ok === true;
                text = ok
                    ? `Basis verified: sha256=${report.sha256} matches upstream (${BASIS_FILENAME}).`
                    : `Basis verification failed: ${String(report.error ?? 'unknown error')}`;
            }
            else if (runAction === 'check_model_py' || runAction === 'patch_model_py' || runAction === 'restore_model_py') {
                const p = typeof args.model_py_path === 'string' ? args.model_py_path.trim() : '';
                if (!p)
                    throw new Error(`${runAction}: model_py_path is required`);
                const outcome = runAction === 'check_model_py'
                    ? checkModelPyFile(p)
                    : runAction === 'patch_model_py'
                        ? patchModelPyFile(p, args.basis_path)
                        : restoreModelPyFile(p, args.force === true);
                ok = outcome.ok;
                text = outcome.message;
                report = { ...outcome };
            }
            else {
                throw new Error(`unknown action: ${String(runAction)}`);
            }
            return { text, ok, report };
        },
    });
}
export const TOOL_BASIS_META = { filename: BASIS_FILENAME, sha256: BASIS_SHA256 };
