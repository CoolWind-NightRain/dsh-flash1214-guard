/** Non-enumerable so `{ ...options }` never copies them accidentally; set explicitly on each reissued request. */
export declare const REWRITE_DEPTH: unique symbol;
export declare const CORRUPT_RETRY_DEPTH: unique symbol;
export declare function readSymbolDepth(options: unknown, key: symbol): number;
export declare function defineDepth<T extends object>(target: T, key: symbol, value: number): T;
export declare function copyLoopIdentity(original: unknown, next: object): void;
/**
 * Build an immutable padded request WITHOUT mutating the (possibly deep-frozen) loop request.
 * Cordis waterfall `next()` ignores arguments, so re-issuing via `ctx.llm.stream(nextOptions)` is the
 * supported way to feed modified options downstream (same pattern as retry plugins).
 */
export declare function buildPaddedOptions(options: Record<string, any>, guardText: string, extraFields?: Record<string, unknown>, depths?: {
    rewriteDepth?: number;
    corruptRetryDepth?: number;
}): Record<string, any>;
