import { isAgentLoopRequest, markAgentLoopRequest } from '@deepseek-ai/dsh-llm';
/** Non-enumerable so `{ ...options }` never copies them accidentally; set explicitly on each reissued request. */
export const REWRITE_DEPTH = Symbol('dsh-flash1214-guard.rewriteDepth');
export const CORRUPT_RETRY_DEPTH = Symbol('dsh-flash1214-guard.corruptRetryDepth');
export function readSymbolDepth(options, key) {
    if (!options || typeof options !== 'object')
        return 0;
    const v = options[key];
    return typeof v === 'number' && Number.isFinite(v) ? v : 0;
}
export function defineDepth(target, key, value) {
    Object.defineProperty(target, key, {
        value,
        enumerable: false,
        configurable: false,
        writable: false,
    });
    return target;
}
export function copyLoopIdentity(original, next) {
    try {
        if (original && typeof original === 'object' && isAgentLoopRequest(original)) {
            markAgentLoopRequest(next);
        }
    }
    catch {
        // Host marker helpers unavailable in an isolated harness mock; non-fatal.
    }
}
/**
 * Build an immutable padded request WITHOUT mutating the (possibly deep-frozen) loop request.
 * Cordis waterfall `next()` ignores arguments, so re-issuing via `ctx.llm.stream(nextOptions)` is the
 * supported way to feed modified options downstream (same pattern as retry plugins).
 */
export function buildPaddedOptions(options, guardText, extraFields = {}, depths = {}) {
    const next = { ...options, ...extraFields };
    if (guardText.trim().length > 0) {
        if (typeof options.system === 'string') {
            next.system = (options.system.trim() ? options.system.trimEnd() + '\n\n' : '') + guardText.trim();
        }
        else if (Array.isArray(options.messages)) {
            const messages = [...options.messages];
            let lastSystemIdx = -1;
            for (let i = 0; i < messages.length; i++) {
                if (messages[i]?.role !== 'system')
                    break;
                lastSystemIdx = i;
            }
            if (lastSystemIdx >= 0) {
                const original = messages[lastSystemIdx];
                let content;
                if (Array.isArray(original.content)) {
                    content = Object.freeze([...original.content, Object.freeze({ type: 'text', text: guardText.trim() })]);
                }
                else if (typeof original.content === 'string') {
                    content = original.content.trim() ? original.content.trimEnd() + '\n\n' + guardText.trim() : guardText.trim();
                }
                else {
                    content = Object.freeze([Object.freeze({ type: 'text', text: guardText.trim() })]);
                }
                messages[lastSystemIdx] = Object.freeze({ ...original, content });
                next.messages = Object.freeze(messages);
            }
            else {
                const sys = Object.freeze({
                    role: 'system',
                    content: Object.freeze([Object.freeze({ type: 'text', text: guardText.trim() })]),
                });
                next.messages = Object.freeze([sys, ...messages]);
            }
        }
        else {
            next.system = guardText.trim();
        }
    }
    if (depths.rewriteDepth !== undefined)
        defineDepth(next, REWRITE_DEPTH, depths.rewriteDepth);
    if (depths.corruptRetryDepth !== undefined)
        defineDepth(next, CORRUPT_RETRY_DEPTH, depths.corruptRetryDepth);
    copyLoopIdentity(options, next);
    return Object.freeze(next);
}
