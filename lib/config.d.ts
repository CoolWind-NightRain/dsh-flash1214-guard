export declare const DEFAULT_MODEL_PATTERN = "deepseek[-_.\\s]*(?:v?4[-_.\\s]*1[-_.\\s]*)?flash[-_.\\s]*(1214|1241)";
export interface GuardConfig {
    enabled: boolean;
    modelPattern: string;
    extraModelPatterns: string[];
    excludeModelPatterns: string[];
    providerFilter: string[];
    minSystemTokens: number;
    promptSectionOrder: number;
    agentProcessRules: boolean;
    reasoningEffort: string;
    streamGuard: boolean;
    streamGuardMaxRetries: number;
    streamGuardHoldChars: number;
    registerTool: boolean;
}
export declare const Config: any;
/** Unwrap schemastery `.volatile()` references as well as plain YAML/test values. */
export declare function readValue<T>(value: unknown, fallback: T): T;
export declare function resolveConfig(raw: unknown): GuardConfig;
export declare function safeRegex(pattern: string): RegExp | null;
/** Match only affected checkpoint ids (1214 / 1241 label) or explicit user patterns; never blanket-match all models. */
export declare function isTargetModel(cfg: Pick<GuardConfig, 'modelPattern' | 'extraModelPatterns' | 'excludeModelPatterns' | 'providerFilter'>, model: unknown, provider?: unknown): boolean;
