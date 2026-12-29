export interface GuardRuntimeStats {
    promptSectionsPadded: number;
    streamBackstopReissues: number;
    corruptionRetries: number;
}
export declare function createGuardTool(getRawConfig: () => unknown, stats: GuardRuntimeStats): any;
export declare const TOOL_BASIS_META: {
    readonly filename: "subspace_L15_1214.pt";
    readonly sha256: "7c323207748da41b8a653bf81c77b9f888a557741bdf46c4a26edd066d643297";
};
