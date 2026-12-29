export const GUARD_SECTION_NAME = 'dsh-flash1214-guard:system'

/**
 * Verbatim neutral prompt from upstream `results/l2_tools_mitigation.md` (L2 D arm).
 * Measured upstream: system delta = 270 tokens; with user `Hi` total prompt_tokens = 280
 * and `How can` next-token collapse 0/204 on both DeepSeek and Volcengine.
 */
export const REFERENCE_SYSTEM_PROMPT =
  'You are a helpful assistant. Reply in a clear and friendly way. Stay on the topic the user raised. Use plain language and complete sentences. Give accurate information when it is known. Ask a short follow-up when a needed detail is missing. Keep a calm and practical tone. Organize longer answers into short paragraphs. Prefer concrete examples over vague advice. State assumptions when the request is underspecified. Correct mistakes plainly if the user points them out. Keep the reply focused on one request at a time. Use everyday words instead of jargon. Offer a brief summary at the end of a long answer. Number steps when the user asks for a procedure. Leave out unrelated background. Be polite without adding filler. Match the user\'s language. Keep punctuation ordinary. Do not invent citations or quotations. Say so when a fact is uncertain. Keep code examples small when the user asks for code. Explain a technical term the first time it appears. Use a neutral and respectful tone. Answer the question that was asked before adding extras. Break a long list into groups. Preserve names and numbers the user supplied. Avoid repeating the question back at length. Start with the result, then add detail. Keep each paragraph on a single idea. Stay consistent with earlier replies in the same chat. Prefer the simplest solution that meets the request. Be direct.'

/** Additional plain behavior/style sentences used only for fine-grained deficit top-up (no "very" spam). */
const EXTRA_NEUTRAL_SENTENCES: string[] = [
  'Keep answers concise when the question is simple.',
  'Use complete sentences and avoid abrupt fragments.',
  'Format code blocks with the correct language tag.',
  'Keep indentation consistent inside every code block.',
  'Explain assumptions briefly before giving a conditional answer.',
  'Answer in the same language as the most recent user message.',
  'Avoid unnecessary apologies or repetitive acknowledgements.',
  'Separate facts from speculation when discussing uncertain topics.',
  'Give a direct answer first and place background details afterwards.',
  'Use short headings only when a reply covers several distinct topics.',
  'Keep bullet lists parallel and free of nested clutter.',
  'Do not repeat instructions back to the user verbatim.',
  'Respect length limits stated by the user.',
  'When uncertain about a name or date, say that it needs verification.',
  'Prefer standard terminology over slang unless the user uses slang.',
  'Keep tables small and readable on narrow screens.',
  'Avoid emoji unless the user asks for a playful tone.',
  'Do not add disclaimers that do not relate to the request.',
  'Check that every step in a procedure follows logically from the previous one.',
  'Point out missing prerequisites clearly and briefly.',
  'Use neutral wording when describing people or groups.',
  'Keep quotations exact and mark any omitted text clearly.',
  'Do not fabricate URLs, file paths, or package names.',
  'Summarize long explanations in one or two closing sentences.',
  'Prioritize correctness and clarity over stylistic ornament.',
  'Treat user-provided constraints as requirements to follow.',
  'Keep internal reasoning out of the final answer unless asked.',
  'Respond politely to greetings with a brief, natural greeting.',
  'Do not start unrelated documents or headings in the middle of a reply.',
  'Continue sentences smoothly and finish thoughts before changing topic.',
]

const REFERENCE_SENTENCES = REFERENCE_SYSTEM_PROMPT.match(/[^.]+\.(?:\s+|$)/g)?.map((s) => s.trim()).filter(Boolean) ?? [
  REFERENCE_SYSTEM_PROMPT,
]
const ALL_SENTENCES = [...REFERENCE_SENTENCES, ...EXTRA_NEUTRAL_SENTENCES]

/**
 * Concise process rules for irreversible tool calls. Upstream agent finding: explicit pre-action self-check
 * improved blind-box optimal score from 3/16 to 11/16 (together with reasoning effort max). Process rules,
 * NOT threat/intimidation wording (threats backfired in testing).
 */
export const AGENT_PROCESS_RULES_TEXT =
  'Before any irreversible action (deleting files, overwriting important data, dropping tables, sending external messages, or running destructive shell commands), first verify the exact target and current state, think through the concrete consequences and side effects, and prefer a dry run, preview, or backup when available. Follow safety constraints strictly instead of treating penalties as costs.'

/** Appended only on a pre-yield corruption retry to steer the next distribution away from document-start mode. */
export const RETRY_REINFORCEMENT_TEXT =
  'When replying to a greeting or short conversational message, give one natural, complete conversational response. Do not insert document headers, safety-classification blocks, special tokens, or unrelated text after the opening phrase.'

/**
 * Conservative token estimator calibrated to DeepSeek tokenizer behavior:
 * English words ~1.2 tokens/word (reference block: 228 words -> measured 270 token delta), CJK chars
 * conservatively estimated at 0.85 tokens/char so existing Chinese prompts are never over-credited,
 * and punctuation at 0.45 tokens/char. Used only to decide padding; upstream ground truth is >=270 tokens
 * (~280 total prompt_tokens including the user greeting).
 */
export function estimateTokens(text: string): number {
  if (!text) return 0
  let tokens = 0
  const cjk = text.match(/[\u3400-\u9fff\uf900-\ufaff]/g)
  if (cjk) tokens += cjk.length * 0.85
  const withoutCjk = text.replace(/[\u3400-\u9fff\uf900-\ufaff]/g, ' ')
  const words = withoutCjk.match(/[A-Za-z]+(?:['’\-][A-Za-z]+)*|\d+/g)
  if (words) {
    for (const w of words) tokens += w.length <= 3 ? 1.05 : 1.2
  }
  const punct = withoutCjk.replace(/[A-Za-z0-9\s]/g, '')
  tokens += [...punct].length * 0.45
  return tokens
}

export function interpolateVariables(text: string, variables: Record<string, unknown> | undefined): string {
  if (!variables || !text.includes('{{')) return text
  return text.replace(/\{\{\s*([A-Za-z0-9_.:-]+)\s*\}\}/g, (_all, key: string) => {
    const v = variables[key]
    return typeof v === 'string' ? v : ''
  })
}

export interface LikeSection {
  name?: string
  order?: number
  text?: string
  interpolate?: boolean
  retire?: boolean
  complete?: boolean
}

/** Effective initial system prompt text from presentation sections (matches pi-ai splitSystemPrompt content). */
export function systemTextFromSections(sections: readonly LikeSection[], variables?: Record<string, unknown>): string {
  return sections
    .filter((s) => s && s.retire !== true && typeof s.text === 'string' && s.text.trim().length > 0)
    .slice()
    .sort((a, b) => (a.order ?? 0) - (b.order ?? 0) || String(a.name ?? '').localeCompare(String(b.name ?? '')))
    .map((s) => (s.interpolate === false ? String(s.text) : interpolateVariables(String(s.text), variables)))
    .map((s) => s.trim())
    .join('\n\n')
}

/** Build normal behavior/style prose to bring estimated total tokens up to targetTokens. Never uses "very" chains. */
export function buildTokenPadding(existingTokens: number, targetTokens: number): string {
  if (existingTokens >= targetTokens) return ''
  const deficit = targetTokens - existingTokens
  // For large deficits (empty or tiny system prompts), lead with the exact upstream-verified block.
  const parts: string[] = []
  let projected = existingTokens
  if (deficit >= 190) {
    parts.push(REFERENCE_SYSTEM_PROMPT)
    projected = estimateTokens(parts.join(' ')) + existingTokens
  }
  let idx = 0
  let guard = 0
  while (projected < targetTokens && guard < ALL_SENTENCES.length * 3) {
    const sentence = ALL_SENTENCES[idx % ALL_SENTENCES.length]
    idx += 1
    guard += 1
    if (parts.join(' ').includes(sentence) && guard < ALL_SENTENCES.length) continue
    parts.push(sentence)
    projected = estimateTokens(parts.join(' ')) + existingTokens
  }
  return parts.join(' ')
}

export function buildGuardText(existingTokens: number, targetTokens: number, includeProcessRules: boolean): string {
  const padding = buildTokenPadding(existingTokens, targetTokens)
  const processRules = includeProcessRules ? AGENT_PROCESS_RULES_TEXT : ''
  return [padding, processRules].filter(Boolean).join('\n\n')
}

/** Extract plain text from a DSH message `content` field (string or content-block array). */
export function textFromMessageContent(content: unknown): string {
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) return ''
  return content
    .filter((b): b is { type: 'text'; text: string } => !!b && typeof b === 'object' && (b as { type?: unknown }).type === 'text' && typeof (b as { text?: unknown }).text === 'string')
    .map((b) => b.text)
    .join('\n\n')
}

/**
 * Compute total system prompt text of a GenerateOptions-like request the way `dsh-llm-pi-ai`
 * `splitSystemPrompt` does: `options.system` + consecutive leading `role === 'system'` messages.
 */
export function systemTextFromRequest(options: { system?: unknown; messages?: unknown }): string {
  const parts: string[] = []
  if (typeof options.system === 'string' && options.system.trim()) parts.push(options.system.trim())
  if (Array.isArray(options.messages)) {
    for (const m of options.messages) {
      if (!m || typeof m !== 'object' || (m as { role?: unknown }).role !== 'system') break
      const t = textFromMessageContent((m as { content?: unknown }).content).trim()
      if (t) parts.push(t)
    }
  }
  return parts.join('\n\n')
}
