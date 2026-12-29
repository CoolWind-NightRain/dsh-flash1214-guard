import { Config as ConfigSchema, isTargetModel, resolveConfig } from './config.js';
import { buildGuardText, estimateTokens, GUARD_SECTION_NAME, RETRY_REINFORCEMENT_TEXT, systemTextFromRequest, systemTextFromSections, } from './prompt.js';
import { buildPaddedOptions, CORRUPT_RETRY_DEPTH, readSymbolDepth, REWRITE_DEPTH, } from './request-rewrite.js';
import { guardOpeningStream } from './stream-guard.js';
import { createGuardTool } from './tool.js';
export const name = 'dsh-flash1214-guard';
export const Config = ConfigSchema;
/** Resolve target model for a system-prompt assembly without depending on private agent fields. */
export function resolveAssembleModel(context) {
    const sel = context?.modelSelection;
    if (sel && typeof sel.model === 'string' && sel.model) {
        return { model: sel.model, ...(typeof sel.provider === 'string' ? { provider: sel.provider } : {}) };
    }
    for (const session of [context?.session, context?.agent?.session]) {
        try {
            const rc = session?.requestContext?.();
            if (rc && typeof rc.model === 'string' && rc.model) {
                return { model: rc.model, ...(typeof rc.provider === 'string' ? { provider: rc.provider } : {}) };
            }
        }
        catch {
            // ignore unavailable session context
        }
    }
    try {
        const events = context?.session?.events;
        if (Array.isArray(events)) {
            for (let i = events.length - 1; i >= 0; i--) {
                const e = events[i];
                const d = e?.data ?? e?.payload ?? e;
                if ((e?.type === 'request/context' || e?.type === 'model/selection') && d && typeof d.model === 'string') {
                    return { model: d.model, ...(typeof d.provider === 'string' ? { provider: d.provider } : {}) };
                }
            }
        }
    }
    catch {
        // ignore
    }
    return undefined;
}
function getLlmService(ctx) {
    try {
        // Non-strict reflect lookup: works even though we intentionally do not hard-require `inject: ['llm']`.
        return ctx.reflect?.get?.('llm', false) ?? ctx.get?.('llm', false) ?? null;
    }
    catch {
        return null;
    }
}
export function apply(ctx, rawConfig = {}) {
    const currentConfig = () => resolveConfig(rawConfig);
    const stats = {
        promptSectionsPadded: 0,
        streamBackstopReissues: 0,
        corruptionRetries: 0,
    };
    ctx.logger?.info?.('[dsh-flash1214-guard] mounted: neutral system-prompt guard + pre-yield opening corruption retry for DeepSeek-V4.1-Flash-1214/1241');
    // 1. Primary seam: official system-prompt presentation waterfall.
    // prepend: true -> our post-`next()` work runs LAST on the fully transformed section list from all other plugins.
    // global: true  -> crosses fiber/scope boundaries (agent loop assembles from scoped contexts).
    // Never mutates frozen arrays, never touches other plugins' sections, and filters our own section out for
    // non-target models (clean model switching without leftover padding or session-log churn).
    ctx.on('system-prompt/assemble', async (transformedIn, context, next) => {
        const transformed = await next();
        try {
            const cfg = currentConfig();
            if (!transformed || !Array.isArray(transformed.sections))
                return transformed;
            const hadOurSection = transformed.sections.some((s) => s?.name === GUARD_SECTION_NAME);
            const cleanSections = hadOurSection
                ? transformed.sections.filter((s) => s?.name !== GUARD_SECTION_NAME)
                : transformed.sections;
            if (!cfg.enabled) {
                return hadOurSection ? { ...transformed, sections: cleanSections } : transformed;
            }
            const targetRef = resolveAssembleModel(context);
            const hasCompleteSection = cleanSections.some((s) => s?.complete === true);
            if (process.env.DSH_FLASH1214_DEBUG === '1') {
                ctx.logger?.info?.('[dsh-flash1214-guard:debug] assemble model=%s provider=%s target=%s complete=%s ctxKeys=%j modelSel=%j', targetRef?.model, targetRef?.provider, isTargetModel(cfg, targetRef?.model, targetRef?.provider), hasCompleteSection, Object.keys(context ?? {}), JSON.stringify(context?.modelSelection ?? null));
            }
            if (hasCompleteSection || !isTargetModel(cfg, targetRef?.model, targetRef?.provider)) {
                return hadOurSection ? { ...transformed, sections: cleanSections } : transformed;
            }
            const existingText = systemTextFromSections(cleanSections, transformed.variables);
            const estimated = estimateTokens(existingText);
            const guardText = buildGuardText(estimated, cfg.minSystemTokens, cfg.agentProcessRules);
            if (!guardText.trim()) {
                return hadOurSection ? { ...transformed, sections: cleanSections } : transformed;
            }
            stats.promptSectionsPadded += 1;
            ctx.logger?.debug?.('[dsh-flash1214-guard] section guard applied: model=%s estBefore=%d target=%d', targetRef?.model, Math.round(estimated), cfg.minSystemTokens);
            return {
                ...transformed,
                sections: [
                    ...cleanSections,
                    {
                        name: GUARD_SECTION_NAME,
                        order: cfg.promptSectionOrder,
                        text: guardText,
                        interpolate: false,
                    },
                ],
            };
        }
        catch (err) {
            ctx.logger?.warn?.('[dsh-flash1214-guard] system-prompt hook failed open: %s', err?.message ?? String(err));
            return transformed;
        }
    }, { prepend: true, global: true });
    // 2. Backstop + stream guard on official `llm/stream` waterfall.
    // Handles: hand-built one-shot calls, `complete` system-prompt sections that override section contributions,
    // optional `reasoningEffort` override, and high-confidence opening corruption before any chunk is emitted.
    ctx.on('llm/stream', async function* (options, next) {
        const cfg = currentConfig();
        if (!options || typeof options.model !== 'string' || !cfg.enabled || !isTargetModel(cfg, options.model, options.provider)) {
            yield* next();
            return;
        }
        const rewriteDepth = readSymbolDepth(options, REWRITE_DEPTH);
        const retryDepth = readSymbolDepth(options, CORRUPT_RETRY_DEPTH);
        const llm = getLlmService(ctx);
        const canReissue = !!llm && typeof llm.stream === 'function';
        // Backstop request-level system prompt padding / optional reasoning effort override.
        // Loop-built requests whose assemble already carried our section pass this check without reissue.
        if (rewriteDepth === 0 && canReissue) {
            let shouldReissue = false;
            let candidate = null;
            try {
                const sysText = systemTextFromRequest(options);
                const est = estimateTokens(sysText);
                const needPad = est < cfg.minSystemTokens;
                const wantEffort = cfg.reasoningEffort !== '' && options.reasoningEffort !== cfg.reasoningEffort;
                if (needPad || wantEffort) {
                    const guardText = needPad ? buildGuardText(est, cfg.minSystemTokens, cfg.agentProcessRules) : '';
                    const extra = wantEffort ? { reasoningEffort: cfg.reasoningEffort } : {};
                    candidate = buildPaddedOptions(options, guardText, extra, {
                        rewriteDepth: rewriteDepth + 1,
                        ...(retryDepth > 0 ? { corruptRetryDepth: retryDepth } : {}),
                    });
                    shouldReissue = true;
                }
            }
            catch (err) {
                ctx.logger?.warn?.('[dsh-flash1214-guard] llm/stream backstop planning failed open: %s', err?.message ?? String(err));
            }
            if (shouldReissue && candidate) {
                stats.streamBackstopReissues += 1;
                ctx.logger?.debug?.('[dsh-flash1214-guard] request backstop reissued for model=%s (reasoningEffortOverride=%s)', options.model, String(cfg.reasoningEffort !== '' && options.reasoningEffort !== cfg.reasoningEffort));
                yield* llm.stream(candidate);
                return;
            }
        }
        // Opening corruption guard: only chat-like requests (skip thinking effort streams and auxiliary calls
        // like session titles / compaction so their latency and semantics stay untouched).
        const effort = typeof options.reasoningEffort === 'string' ? options.reasoningEffort : '';
        const isThinking = effort !== '' && effort !== 'off';
        const maxRetries = cfg.streamGuardMaxRetries;
        const guardEnabled = cfg.streamGuard &&
            maxRetries > 0 &&
            canReissue &&
            retryDepth < maxRetries &&
            !options.purpose &&
            !isThinking;
        if (!guardEnabled) {
            yield* next();
            return;
        }
        // Call `next()` exactly once for the outer attempt (Cordis throws on a second `next()` call).
        // Only if corruption is caught BEFORE any chunk was yielded do we switch to a fresh `llm.stream()` attempt.
        const firstStream = next();
        yield* guardOpeningStream(firstStream, {
            maxRetries,
            holdChars: cfg.streamGuardHoldChars,
            signal: options.signal,
            onRetry: (n, reason) => {
                stats.corruptionRetries += 1;
                ctx.logger?.warn?.('[dsh-flash1214-guard] opening corruption signature "%s" on model=%s; retrying (%d/%d) with zero chunks emitted to caller', reason, options.model, n, maxRetries);
            },
            retryStream: (n) => {
                const retryOpts = buildPaddedOptions(options, RETRY_REINFORCEMENT_TEXT, {}, {
                    rewriteDepth: Math.max(1, rewriteDepth),
                    corruptRetryDepth: n,
                });
                return llm.stream(retryOpts);
            },
        });
    }, { prepend: true, global: true });
    // 3. Optional diagnostic / local-patch tool (soft dependency on `tools` service via ctx.inject).
    try {
        ctx.inject(['tools'], (tctx) => {
            try {
                const toolsService = tctx.tools ?? tctx.reflect?.get?.('tools', false);
                if (toolsService && typeof toolsService.register === 'function') {
                    tctx.effect(() => toolsService.register(createGuardTool(() => rawConfig, stats)), 'dsh-flash1214-guard.tool');
                }
            }
            catch (err) {
                ctx.logger?.warn?.('[dsh-flash1214-guard] tool registration skipped: %s', err?.message ?? String(err));
            }
        });
    }
    catch {
        // Minimal profile without tools service: guards above still work.
    }
}
