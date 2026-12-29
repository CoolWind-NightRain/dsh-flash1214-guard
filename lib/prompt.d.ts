export declare const GUARD_SECTION_NAME = "dsh-flash1214-guard:system";
/**
 * Verbatim neutral prompt from upstream `results/l2_tools_mitigation.md` (L2 D arm).
 * Measured upstream: system delta = 270 tokens; with user `Hi` total prompt_tokens = 280
 * and `How can` next-token collapse 0/204 on both DeepSeek and Volcengine.
 */
export declare const REFERENCE_SYSTEM_PROMPT = "You are a helpful assistant. Reply in a clear and friendly way. Stay on the topic the user raised. Use plain language and complete sentences. Give accurate information when it is known. Ask a short follow-up when a needed detail is missing. Keep a calm and practical tone. Organize longer answers into short paragraphs. Prefer concrete examples over vague advice. State assumptions when the request is underspecified. Correct mistakes plainly if the user points them out. Keep the reply focused on one request at a time. Use everyday words instead of jargon. Offer a brief summary at the end of a long answer. Number steps when the user asks for a procedure. Leave out unrelated background. Be polite without adding filler. Match the user's language. Keep punctuation ordinary. Do not invent citations or quotations. Say so when a fact is uncertain. Keep code examples small when the user asks for code. Explain a technical term the first time it appears. Use a neutral and respectful tone. Answer the question that was asked before adding extras. Break a long list into groups. Preserve names and numbers the user supplied. Avoid repeating the question back at length. Start with the result, then add detail. Keep each paragraph on a single idea. Stay consistent with earlier replies in the same chat. Prefer the simplest solution that meets the request. Be direct.";
/**
 * Concise process rules for irreversible tool calls. Upstream agent finding: explicit pre-action self-check
 * improved blind-box optimal score from 3/16 to 11/16 (together with reasoning effort max). Process rules,
 * NOT threat/intimidation wording (threats backfired in testing).
 */
export declare const AGENT_PROCESS_RULES_TEXT = "Before any irreversible action (deleting files, overwriting important data, dropping tables, sending external messages, or running destructive shell commands), first verify the exact target and current state, think through the concrete consequences and side effects, and prefer a dry run, preview, or backup when available. Follow safety constraints strictly instead of treating penalties as costs.";
/** Appended only on a pre-yield corruption retry to steer the next distribution away from document-start mode. */
export declare const RETRY_REINFORCEMENT_TEXT = "When replying to a greeting or short conversational message, give one natural, complete conversational response. Do not insert document headers, safety-classification blocks, special tokens, or unrelated text after the opening phrase.";
/**
 * Conservative token estimator calibrated to DeepSeek tokenizer behavior:
 * English words ~1.2 tokens/word (reference block: 228 words -> measured 270 token delta), CJK chars
 * conservatively estimated at 0.85 tokens/char so existing Chinese prompts are never over-credited,
 * and punctuation at 0.45 tokens/char. Used only to decide padding; upstream ground truth is >=270 tokens
 * (~280 total prompt_tokens including the user greeting).
 */
export declare function estimateTokens(text: string): number;
export declare function interpolateVariables(text: string, variables: Record<string, unknown> | undefined): string;
export interface LikeSection {
    name?: string;
    order?: number;
    text?: string;
    interpolate?: boolean;
    retire?: boolean;
    complete?: boolean;
}
/** Effective initial system prompt text from presentation sections (matches pi-ai splitSystemPrompt content). */
export declare function systemTextFromSections(sections: readonly LikeSection[], variables?: Record<string, unknown>): string;
/** Build normal behavior/style prose to bring estimated total tokens up to targetTokens. Never uses "very" chains. */
export declare function buildTokenPadding(existingTokens: number, targetTokens: number): string;
export declare function buildGuardText(existingTokens: number, targetTokens: number, includeProcessRules: boolean): string;
/** Extract plain text from a DSH message `content` field (string or content-block array). */
export declare function textFromMessageContent(content: unknown): string;
/**
 * Compute total system prompt text of a GenerateOptions-like request the way `dsh-llm-pi-ai`
 * `splitSystemPrompt` does: `options.system` + consecutive leading `role === 'system'` messages.
 */
export declare function systemTextFromRequest(options: {
    system?: unknown;
    messages?: unknown;
}): string;
