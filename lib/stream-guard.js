export const OPENING_HOLD_CHARS = 280;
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
export function detectOpeningCorruption(text) {
    if (!text)
        return null;
    if (/<\/?ds_[a-z0-9_]+/i.test(text))
        return 'ds-tag-leak';
    if (/<｜[^｜\n]{1,40}｜>/.test(text))
        return 'special-token-leak';
    if (/【\s*can\s*】/i.test(text))
        return 'bracket-can';
    if (/(?:^|How can[\s\S]{0,12})Rule\? Wait, I mean\b/i.test(text.trimStart()))
        return 'rule-wait-prefix';
    if (/\[分类\][\s\S]{0,80}\[判定\]/.test(text))
        return 'safety-log-block';
    if (/How can[ \t]*\r?\n\s*(?:\r?\n\s*)?can\b/.test(text))
        return 'can-repeat-newline';
    if (/How can\s+can\b/.test(text))
        return 'double-can';
    if (/How can[ \t]*[\u3400-\u9fff]/.test(text))
        return 'cjk-after-how-can';
    return null;
}
/**
 * Hold only the opening conversational text window (<= 280 chars) before yielding anything downstream.
 * Session history and UI never see a corrupt fragment that cannot be rolled back. Thinking deltas, tool
 * calls, and clean text reaching holdChars flush in order and pass through untouched.
 */
export async function* guardOpeningStream(source, options) {
    const holdChars = options.holdChars ?? OPENING_HOLD_CHARS;
    const signal = options.signal;
    let openIterator = null;
    try {
        let currentSource = source;
        let attempt = 0;
        while (currentSource) {
            const iterator = currentSource[Symbol.asyncIterator]();
            openIterator = iterator;
            const held = [];
            let textBuf = '';
            let released = false;
            let restartNextAttempt = null;
            let restartReason = '';
            try {
                while (true) {
                    if (signal?.aborted)
                        return;
                    const step = await iterator.next();
                    if (step.done) {
                        const reason = textBuf.length > 0 ? detectOpeningCorruption(textBuf) : null;
                        if (!released && reason !== null && attempt < options.maxRetries) {
                            restartNextAttempt = attempt + 1;
                            restartReason = reason;
                            break;
                        }
                        for (const chunk of held)
                            yield chunk;
                        held.length = 0;
                        released = true;
                        return;
                    }
                    const chunk = step.value;
                    if (released) {
                        yield chunk;
                        continue;
                    }
                    const type = chunk?.type;
                    if (type === 'reasoning-delta' || type === 'tool-call-delta' || type === 'tool-call') {
                        released = true;
                        for (const c of held)
                            yield c;
                        held.length = 0;
                        yield chunk;
                        continue;
                    }
                    held.push(chunk);
                    if (type === 'text-delta' && typeof chunk.text === 'string') {
                        textBuf += chunk.text;
                    }
                    const reason = textBuf.length >= 12 ? detectOpeningCorruption(textBuf) : null;
                    if (reason !== null) {
                        if (attempt < options.maxRetries) {
                            restartNextAttempt = attempt + 1;
                            restartReason = reason;
                            break;
                        }
                        // Retry budget exhausted: fail open and deliver rather than hanging the user.
                        released = true;
                        for (const c of held)
                            yield c;
                        held.length = 0;
                        continue;
                    }
                    if (textBuf.length >= holdChars || type === 'finish') {
                        const endReason = type === 'finish' ? detectOpeningCorruption(textBuf) : null;
                        if (endReason !== null && attempt < options.maxRetries) {
                            restartNextAttempt = attempt + 1;
                            restartReason = endReason;
                            break;
                        }
                        released = true;
                        for (const c of held)
                            yield c;
                        held.length = 0;
                    }
                }
            }
            finally {
                // Calling return() on an already-finished iterator is a no-op per spec; calling it on a live
                // stream closes the HTTP response body on retry switch, consumer abort, or thrown error.
                try {
                    await iterator.return?.();
                }
                catch {
                    // ignore cleanup errors from aborted upstream streams
                }
                openIterator = null;
            }
            if (restartNextAttempt !== null && !signal?.aborted) {
                attempt = restartNextAttempt;
                options.onRetry?.(attempt, restartReason);
                currentSource = options.retryStream(attempt);
            }
            else {
                currentSource = null;
            }
        }
    }
    finally {
        if (openIterator) {
            try {
                await openIterator.return?.();
            }
            catch {
                // best-effort cleanup
            }
            openIterator = null;
        }
    }
}
