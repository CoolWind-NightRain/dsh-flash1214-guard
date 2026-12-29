export declare const OPENING_HOLD_CHARS = 280;
/**
 * High-confidence opening-collapse signatures from upstream real samples
 * (`results/raw_L2_probe_*.jsonl` / README):
 *   '【can】 I help you today?'
 *   'Rule? Wait, I mean, how can I help you today?'
 *   'How can' + '\n\n can I help you today?'
 *   'How can' + '王'
 *   'How can<ds_safety>[用户未成年]否\n[分类]政治\n[判定]...'
 * Deliberately avoids generic markdown/header patterns so normal coding answers are never flagged.
 * Returns a reason code when corrupt, or null when clean.
 */
export declare function detectOpeningCorruption(text: string): string | null;
export interface StreamChunkLike {
    type?: string;
    text?: string;
    blockType?: string;
    [key: string]: unknown;
}
export interface GuardStreamOptions {
    signal?: AbortSignal;
    holdChars?: number;
    maxRetries: number;
    onRetry?: (retryIndex1Based: number, reason: string) => void;
    retryStream: (nextAttempt: number) => AsyncIterable<StreamChunkLike>;
}
/**
 * Hold only the opening conversational text window (<= 280 chars) before yielding anything downstream.
 * Session history and UI never see a corrupt fragment that cannot be rolled back. Thinking deltas, tool
 * calls, and clean text reaching holdChars flush in order and pass through untouched.
 */
export declare function guardOpeningStream(source: AsyncIterable<StreamChunkLike>, options: GuardStreamOptions): AsyncGenerator<StreamChunkLike>;
