export declare const BASIS_FILENAME = "subspace_L15_1214.pt";
export declare const BASIS_SHA256 = "7c323207748da41b8a653bf81c77b9f888a557741bdf46c4a26edd066d643297";
export declare const BASIS_BYTES = 329915;
export declare function sha256Buffer(buf: Buffer): string;
export declare function sha256File(filePath: string): string;
export declare function bundledBasisPath(): string;
export declare function verifyBasisFile(filePath?: string): {
    ok: boolean;
    exists: boolean;
    path: string;
    sha256?: string;
    bytes?: number;
    matchesUpstream: boolean;
    error?: string;
};
export interface ModelPyInspection {
    ok: boolean;
    alreadyPatched: boolean;
    loopLineIndex?: number;
    callLineIndex?: number;
    reason?: string;
}
export declare function inspectModelPySource(source: string): ModelPyInspection;
export interface PatchOutcome {
    ok: boolean;
    action: string;
    modelPy: string;
    changed: boolean;
    message: string;
    details?: Record<string, unknown>;
}
export declare function patchModelPyFile(modelPyInput: string, basisInput?: string): PatchOutcome;
export declare function checkModelPyFile(modelPyInput: string): PatchOutcome;
export declare function restoreModelPyFile(modelPyInput: string, force?: boolean): PatchOutcome;
export declare const L15_PATCH_CONSTANTS: {
    readonly LOAD_BEGIN: "# >>> dsh-flash1214-l15-projection:load >>>";
    readonly LOAD_END: "# <<< dsh-flash1214-l15-projection:load <<<";
    readonly BODY_BEGIN: "# >>> dsh-flash1214-l15-projection:body >>>";
    readonly BODY_END: "# <<< dsh-flash1214-l15-projection:body <<<";
    readonly BASIS_FILENAME: "subspace_L15_1214.pt";
};
