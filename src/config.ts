import z from '@deepseek-ai/schemastery'

export const DEFAULT_MODEL_PATTERN =
  'deepseek[-_.\\s]*(?:v?4[-_.\\s]*1[-_.\\s]*)?flash[-_.\\s]*(1214|1241)'

export interface GuardConfig {
  enabled: boolean
  modelPattern: string
  extraModelPatterns: string[]
  excludeModelPatterns: string[]
  providerFilter: string[]
  minSystemTokens: number
  promptSectionOrder: number
  agentProcessRules: boolean
  reasoningEffort: string
  streamGuard: boolean
  streamGuardMaxRetries: number
  streamGuardHoldChars: number
  registerTool: boolean
}

export const Config = z.object({
  enabled: z.boolean().default(true).volatile(),
  modelPattern: z.string().default(DEFAULT_MODEL_PATTERN).volatile(),
  extraModelPatterns: z.array(z.string()).default([]).volatile(),
  excludeModelPatterns: z.array(z.string()).default([]).volatile(),
  providerFilter: z.array(z.string()).default([]).volatile(),
  minSystemTokens: z.number().min(280).max(2000).default(340).volatile(),
  promptSectionOrder: z.number().min(-10000).max(50000).default(10500).volatile(),
  agentProcessRules: z.boolean().default(true).volatile(),
  reasoningEffort: z.string().default('').volatile(),
  streamGuard: z.boolean().default(true).volatile(),
  streamGuardMaxRetries: z.number().min(0).max(2).default(1).volatile(),
  streamGuardHoldChars: z.number().min(80).max(800).default(280).volatile(),
  registerTool: z.boolean().default(true).volatile(),
})

const DEFAULTS: GuardConfig = {
  enabled: true,
  modelPattern: DEFAULT_MODEL_PATTERN,
  extraModelPatterns: [],
  excludeModelPatterns: [],
  providerFilter: [],
  minSystemTokens: 340,
  promptSectionOrder: 10500,
  agentProcessRules: true,
  reasoningEffort: '',
  streamGuard: true,
  streamGuardMaxRetries: 1,
  streamGuardHoldChars: 280,
  registerTool: true,
}

/** Unwrap schemastery `.volatile()` references as well as plain YAML/test values. */
export function readValue<T>(value: unknown, fallback: T): T {
  let v: unknown = value
  if (v !== null && typeof v === 'object' && typeof (v as { get?: unknown }).get === 'function') {
    try {
      v = (v as { get(): unknown }).get()
    } catch {
      return fallback
    }
  }
  return v === undefined || v === null ? fallback : (v as T)
}

function asStringArray(value: unknown, fallback: string[]): string[] {
  if (!Array.isArray(value)) return [...fallback]
  return value.filter((item): item is string => typeof item === 'string').map((s) => s.trim()).filter(Boolean)
}

export function resolveConfig(raw: unknown): GuardConfig {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>
  const str = (key: keyof GuardConfig, def: string) => {
    const v = readValue(r[key], def)
    return typeof v === 'string' ? v : def
  }
  const bool = (key: keyof GuardConfig, def: boolean) => {
    const v = readValue(r[key], def)
    return typeof v === 'boolean' ? v : def
  }
  const num = (key: keyof GuardConfig, def: number, min: number, max: number) => {
    const v = Number(readValue(r[key], def))
    return Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : def
  }
  return {
    enabled: bool('enabled', DEFAULTS.enabled),
    modelPattern: str('modelPattern', DEFAULTS.modelPattern),
    extraModelPatterns: asStringArray(readValue(r.extraModelPatterns, DEFAULTS.extraModelPatterns), DEFAULTS.extraModelPatterns),
    excludeModelPatterns: asStringArray(readValue(r.excludeModelPatterns, DEFAULTS.excludeModelPatterns), DEFAULTS.excludeModelPatterns),
    providerFilter: asStringArray(readValue(r.providerFilter, DEFAULTS.providerFilter), DEFAULTS.providerFilter).map((s) => s.toLowerCase()),
    minSystemTokens: num('minSystemTokens', DEFAULTS.minSystemTokens, 280, 2000),
    promptSectionOrder: num('promptSectionOrder', DEFAULTS.promptSectionOrder, -10000, 50000),
    agentProcessRules: bool('agentProcessRules', DEFAULTS.agentProcessRules),
    reasoningEffort: str('reasoningEffort', DEFAULTS.reasoningEffort).trim(),
    streamGuard: bool('streamGuard', DEFAULTS.streamGuard),
    streamGuardMaxRetries: num('streamGuardMaxRetries', DEFAULTS.streamGuardMaxRetries, 0, 2),
    streamGuardHoldChars: num('streamGuardHoldChars', DEFAULTS.streamGuardHoldChars, 80, 800),
    registerTool: bool('registerTool', DEFAULTS.registerTool),
  }
}

const regexCache = new Map<string, RegExp | null>()

export function safeRegex(pattern: string): RegExp | null {
  if (regexCache.has(pattern)) return regexCache.get(pattern) ?? null
  let re: RegExp | null = null
  try {
    re = new RegExp(pattern, 'i')
  } catch {
    re = null
  }
  if (regexCache.size > 128) regexCache.clear()
  regexCache.set(pattern, re)
  return re
}

/** Match only affected checkpoint ids (1214 / 1241 label) or explicit user patterns; never blanket-match all models. */
export function isTargetModel(
  cfg: Pick<GuardConfig, 'modelPattern' | 'extraModelPatterns' | 'excludeModelPatterns' | 'providerFilter'>,
  model: unknown,
  provider?: unknown,
): boolean {
  if (typeof model !== 'string' || model.trim() === '') return false
  const m = model.trim()
  const p = typeof provider === 'string' ? provider.trim().toLowerCase() : ''
  if (cfg.providerFilter.length > 0) {
    if (!p || !cfg.providerFilter.includes(p)) return false
  }
  for (const pattern of cfg.excludeModelPatterns) {
    const re = safeRegex(pattern)
    if (re?.test(m)) return false
  }
  for (const pattern of cfg.extraModelPatterns) {
    const re = safeRegex(pattern)
    if (re?.test(m)) return true
  }
  const primary = safeRegex(cfg.modelPattern || DEFAULT_MODEL_PATTERN) ?? safeRegex(DEFAULT_MODEL_PATTERN)
  return primary ? primary.test(m) : false
}
