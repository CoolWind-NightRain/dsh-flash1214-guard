import type { Context } from '@deepseek-ai/cordis';
export declare const name = "dsh-flash1214-guard";
export declare const Config: any;
interface ModelRef {
    provider?: string;
    model?: string;
}
/** Resolve target model for a system-prompt assembly without depending on private agent fields. */
export declare function resolveAssembleModel(context: any): ModelRef | undefined;
export declare function apply(ctx: Context, rawConfig?: unknown): void;
export {};
