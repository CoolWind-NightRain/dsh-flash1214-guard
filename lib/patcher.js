import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
export const BASIS_FILENAME = 'subspace_L15_1214.pt';
export const BASIS_SHA256 = '7c323207748da41b8a653bf81c77b9f888a557741bdf46c4a26edd066d643297';
export const BASIS_BYTES = 329915;
const LOAD_BEGIN = '# >>> dsh-flash1214-l15-projection:load >>>';
const LOAD_END = '# <<< dsh-flash1214-l15-projection:load <<<';
const BODY_BEGIN = '# >>> dsh-flash1214-l15-projection:body >>>';
const BODY_END = '# <<< dsh-flash1214-l15-projection:body <<<';
export function sha256Buffer(buf) {
    return crypto.createHash('sha256').update(buf).digest('hex');
}
export function sha256File(filePath) {
    return sha256Buffer(fs.readFileSync(filePath));
}
export function bundledBasisPath() {
    return path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'assets', BASIS_FILENAME);
}
export function verifyBasisFile(filePath) {
    const target = path.resolve(filePath || bundledBasisPath());
    if (!fs.existsSync(target)) {
        return { ok: false, exists: false, path: target, matchesUpstream: false, error: `basis file not found: ${target}` };
    }
    const stat = fs.statSync(target);
    if (!stat.isFile()) {
        return { ok: false, exists: false, path: target, matchesUpstream: false, error: `not a regular file: ${target}` };
    }
    const sha = sha256File(target);
    const matchesUpstream = sha === BASIS_SHA256;
    return {
        ok: matchesUpstream || (filePath !== undefined && stat.size > 0),
        exists: true,
        path: target,
        sha256: sha,
        bytes: stat.size,
        matchesUpstream,
        ...(matchesUpstream ? {} : { error: 'basis sha256 differs from upstream subspace_L15_1214.pt (custom basis allowed only when explicitly specified)' }),
    };
}
function splitKeepingEol(text) {
    const out = text.match(/[^\r\n]*(?:\r\n|\n|\r|$)/g) ?? [];
    if (out.length > 0 && out[out.length - 1] === '')
        out.pop();
    return out;
}
function stripEol(line) {
    const m = line.match(/(\r\n|\n|\r)$/);
    return m ? { body: line.slice(0, -m[0].length), eol: m[0] } : { body: line, eol: '' };
}
function indentOf(lineBody) {
    return lineBody.match(/^[ \t]*/)?.[0] ?? '';
}
export function inspectModelPySource(source) {
    if (source.includes(LOAD_BEGIN) || source.includes(BODY_BEGIN)) {
        return { ok: true, alreadyPatched: true };
    }
    if (!/^[ \t]*class\s+Transformer\b/m.test(source)) {
        return { ok: false, alreadyPatched: false, reason: 'target file does not contain `class Transformer` (expected official DeepSeek inference/model.py)' };
    }
    const lines = splitKeepingEol(source);
    let loopLineIndex = -1;
    let loopIndent = '';
    for (let i = 0; i < lines.length; i++) {
        const body = stripEol(lines[i]).body;
        if (/^[ \t]*for\s+i\s*,\s*layer\s+in\s+enumerate\(\s*self\.layers\s*\)\s*:/.test(body)) {
            loopLineIndex = i;
            loopIndent = indentOf(body);
            break;
        }
    }
    if (loopLineIndex < 0) {
        return { ok: false, alreadyPatched: false, reason: 'could not find `for i, layer in enumerate(self.layers):` loop anchor' };
    }
    for (let i = loopLineIndex + 1; i < lines.length; i++) {
        const { body, eol } = stripEol(lines[i]);
        const ind = indentOf(body);
        if (ind.length <= loopIndent.length) {
            return { ok: false, alreadyPatched: false, reason: 'left the layer loop before finding `h, pre_mix = layer(...)` anchor' };
        }
        if (/^[ \t]*h\s*,\s*pre_mix\s*=\s*layer\(/.test(body)) {
            // Only single-line layer calls (official form); refuse multi-line ambiguity rather than misplacing hook.
            if (!body.trimEnd().endsWith(')')) {
                return { ok: false, alreadyPatched: false, reason: 'multi-line `h, pre_mix = layer(...)` call is not auto-patched; apply the upstream snippet manually' };
            }
            if (eol === '' && i !== lines.length - 1) {
                return { ok: false, alreadyPatched: false, reason: 'unexpected line ending parse state' };
            }
            return { ok: true, alreadyPatched: false, loopLineIndex, callLineIndex: i };
        }
    }
    return { ok: false, alreadyPatched: false, reason: 'could not find `h, pre_mix = layer(...)` line inside Transformer.forward layer loop' };
}
function buildLoadBlock(indent, eol, basisAbsPath) {
    const pyPath = JSON.stringify(basisAbsPath.replace(/\\/g, '/'));
    return [
        indent + LOAD_BEGIN,
        `${indent}_l15_fix = torch.load(${pyPath}, map_location="cpu")`,
        `${indent}_l15_basis_cache = {}`,
        indent + LOAD_END,
        '',
    ].join(eol);
}
function buildBodyBlock(indent, eol) {
    const bodyIndent = indent + '    ';
    return [
        indent + BODY_BEGIN,
        `${indent}if i == _l15_fix["layer"]:`,
        `${bodyIndent}# Project concatenated Hyper-Connection residuals over all positions (incl. BOS).`,
        `${bodyIndent}_l15_b = _l15_basis_cache.get("basis")`,
        `${bodyIndent}if _l15_b is None or _l15_b.device != h.device:`,
        `${bodyIndent}    _l15_b = _l15_fix["basis"].to(device=h.device, dtype=torch.float32)`,
        `${bodyIndent}    _l15_basis_cache["basis"] = _l15_b`,
        `${bodyIndent}_l15_v = h.reshape(*h.shape[:2], -1).float()`,
        `${bodyIndent}_l15_v = _l15_v - (_l15_v @ _l15_b.T) @ _l15_b`,
        `${bodyIndent}h = _l15_v.reshape(h.shape).to(h.dtype)`,
        indent + BODY_END,
        '',
    ].join(eol);
}
function pythonAstCheck(filePath) {
    const code = 'import ast,sys; ast.parse(open(sys.argv[1], encoding="utf-8").read(), sys.argv[1])';
    for (const cmd of ['python', 'python3', 'py']) {
        const args = cmd === 'py' ? ['-3', '-c', code, filePath] : ['-c', code, filePath];
        const r = spawnSync(cmd, args, { encoding: 'utf-8', timeout: 30000, windowsHide: true });
        if (r.error && r.error.code === 'ENOENT')
            continue;
        if (r.status === 0)
            return { checked: true, ok: true };
        return { checked: true, ok: false, error: (r.stderr || r.stdout || r.error?.message || 'python ast.parse failed').trim() };
    }
    return { checked: false, ok: true };
}
function atomicWriteFile(target, content, mode) {
    const tmp = path.join(path.dirname(target), `.l15-patch-${process.pid}-${Date.now()}.tmp`);
    fs.writeFileSync(tmp, content, { encoding: 'utf-8' });
    if (typeof mode === 'number') {
        try {
            fs.chmodSync(tmp, mode);
        }
        catch { /* Windows ACL no-op */ }
    }
    fs.renameSync(tmp, target);
}
function metaPathFor(modelPy) {
    return `${modelPy}.l15-1214.json`;
}
function backupPathFor(modelPy) {
    return `${modelPy}.l15-1214.bak`;
}
export function patchModelPyFile(modelPyInput, basisInput) {
    const modelPy = path.resolve(modelPyInput);
    if (!fs.existsSync(modelPy) || !fs.statSync(modelPy).isFile()) {
        return { ok: false, action: 'patch_model_py', modelPy, changed: false, message: `model.py not found: ${modelPy}` };
    }
    const sourceBuf = fs.readFileSync(modelPy);
    const source = sourceBuf.toString('utf-8');
    const info = inspectModelPySource(source);
    if (!info.ok) {
        return { ok: false, action: 'patch_model_py', modelPy, changed: false, message: info.reason ?? 'unrecognized model.py layout' };
    }
    if (info.alreadyPatched) {
        return { ok: true, action: 'patch_model_py', modelPy, changed: false, message: 'model.py already contains dsh-flash1214 layer-15 projection hook (no changes made).' };
    }
    // Basis is copied next to model.py so it survives plugin upgrades/removal, and referenced by absolute path.
    const requestedBasis = verifyBasisFile(basisInput);
    if (!requestedBasis.ok || !requestedBasis.path) {
        return { ok: false, action: 'patch_model_py', modelPy, changed: false, message: requestedBasis.error ?? 'invalid basis file' };
    }
    if (!requestedBasis.matchesUpstream && basisInput === undefined) {
        return { ok: false, action: 'patch_model_py', modelPy, changed: false, message: requestedBasis.error ?? 'bundled basis sha256 mismatch' };
    }
    const targetBasisPath = path.join(path.dirname(modelPy), BASIS_FILENAME);
    let basisCopiedByUs = false;
    const basisSourcePath = requestedBasis.path;
    if (path.resolve(basisSourcePath) !== path.resolve(targetBasisPath)) {
        if (fs.existsSync(targetBasisPath)) {
            if (sha256File(targetBasisPath) !== requestedBasis.sha256) {
                return {
                    ok: false,
                    action: 'patch_model_py',
                    modelPy,
                    changed: false,
                    message: `${targetBasisPath} already exists with a different sha256; refusing to overwrite. Move it aside or pass basis_path explicitly.`,
                };
            }
        }
        else {
            fs.copyFileSync(basisSourcePath, targetBasisPath);
            basisCopiedByUs = true;
        }
    }
    const eol = source.includes('\r\n') ? '\r\n' : '\n';
    const lines = splitKeepingEol(source);
    const loopLine = lines[info.loopLineIndex];
    const callLine = lines[info.callLineIndex];
    const loopIndent = indentOf(stripEol(loopLine).body);
    const callIndent = indentOf(stripEol(callLine).body);
    const beforeLoop = lines.slice(0, info.loopLineIndex).join('');
    const loopToCallEnd = lines.slice(info.loopLineIndex, info.callLineIndex + 1).join('');
    const afterCall = lines.slice(info.callLineIndex + 1).join('');
    const patched = beforeLoop +
        buildLoadBlock(loopIndent, eol, targetBasisPath) +
        loopToCallEnd +
        buildBodyBlock(callIndent, eol) +
        afterCall;
    // Dry-run AST validation before touching model.py.
    const tmpCheck = path.join(path.dirname(modelPy), `.l15-check-${process.pid}-${Date.now()}.py`);
    let astResult;
    try {
        fs.writeFileSync(tmpCheck, patched, 'utf-8');
        astResult = pythonAstCheck(tmpCheck);
    }
    finally {
        try {
            fs.rmSync(tmpCheck, { force: true });
        }
        catch { /* ignore */ }
    }
    if (!astResult.ok) {
        if (basisCopiedByUs) {
            try {
                fs.rmSync(targetBasisPath, { force: true });
            }
            catch { /* ignore */ }
        }
        return { ok: false, action: 'patch_model_py', modelPy, changed: false, message: `patched Python failed ast.parse; original untouched: ${astResult.error}` };
    }
    const originalSha = sha256Buffer(sourceBuf);
    const backupPath = backupPathFor(modelPy);
    if (!fs.existsSync(backupPath))
        fs.writeFileSync(backupPath, sourceBuf);
    const mode = fs.statSync(modelPy).mode;
    atomicWriteFile(modelPy, patched, mode);
    const patchedSha = sha256File(modelPy);
    const meta = {
        schema: 1,
        patcher: 'dsh-flash1214-guard@1.0.0',
        modelPy,
        originalSha256: originalSha,
        patchedSha256: patchedSha,
        basisPath: targetBasisPath,
        basisSha256: sha256File(targetBasisPath),
        basisCopiedByUs: basisCopiedByUs || path.resolve(basisSourcePath) === path.resolve(targetBasisPath),
        pythonAstChecked: astResult.checked,
        appliedAt: new Date().toISOString(),
    };
    fs.writeFileSync(metaPathFor(modelPy), JSON.stringify(meta, null, 2), 'utf-8');
    return {
        ok: true,
        action: 'patch_model_py',
        modelPy,
        changed: true,
        message: `Applied layer-15 subspace projection hook to ${modelPy}. Restart the Python inference server to load it.`,
        details: meta,
    };
}
export function checkModelPyFile(modelPyInput) {
    const modelPy = path.resolve(modelPyInput);
    if (!fs.existsSync(modelPy)) {
        return { ok: false, action: 'check_model_py', modelPy, changed: false, message: `model.py not found: ${modelPy}` };
    }
    const source = fs.readFileSync(modelPy, 'utf-8');
    const info = inspectModelPySource(source);
    const metaExists = fs.existsSync(metaPathFor(modelPy));
    return {
        ok: true,
        action: 'check_model_py',
        modelPy,
        changed: false,
        message: info.alreadyPatched
            ? `Layer-15 projection hook IS present in ${modelPy}${metaExists ? ' (plugin metadata found)' : ''}. Restart serving process after changes.`
            : `Layer-15 projection hook is NOT present in ${modelPy}.`,
        details: {
            alreadyPatched: info.alreadyPatched === true,
            anchorRecognized: info.ok,
            metadataExists: metaExists,
            backupExists: fs.existsSync(backupPathFor(modelPy)),
        },
    };
}
function stripMarkedBlock(lines, beginMarker, endMarker) {
    const out = [];
    let inside = false;
    let removed = 0;
    for (const line of lines) {
        const body = stripEol(line).body;
        if (!inside && body.includes(beginMarker)) {
            inside = true;
            removed += 1;
            continue;
        }
        if (inside) {
            removed += 1;
            if (body.includes(endMarker))
                inside = false;
            continue;
        }
        out.push(line);
    }
    return { lines: inside ? lines : out, removed: inside ? 0 : removed };
}
export function restoreModelPyFile(modelPyInput, force = false) {
    const modelPy = path.resolve(modelPyInput);
    if (!fs.existsSync(modelPy)) {
        return { ok: false, action: 'restore_model_py', modelPy, changed: false, message: `model.py not found: ${modelPy}` };
    }
    const source = fs.readFileSync(modelPy, 'utf-8');
    if (!source.includes(LOAD_BEGIN) && !source.includes(BODY_BEGIN)) {
        if (force && fs.existsSync(backupPathFor(modelPy))) {
            const backup = fs.readFileSync(backupPathFor(modelPy));
            atomicWriteFile(modelPy, backup.toString('utf-8'), fs.statSync(modelPy).mode);
            try {
                fs.rmSync(metaPathFor(modelPy), { force: true });
            }
            catch { /* ignore */ }
            return { ok: true, action: 'restore_model_py', modelPy, changed: true, message: `Restored model.py from backup ${backupPathFor(modelPy)} (force).` };
        }
        return { ok: true, action: 'restore_model_py', modelPy, changed: false, message: 'No dsh-flash1214 hook markers found; nothing to remove.' };
    }
    // Surgical removal of our marked blocks preserves any unrelated edits made to model.py after patching.
    let lines = splitKeepingEol(source);
    const a = stripMarkedBlock(lines, LOAD_BEGIN, LOAD_END);
    const b = stripMarkedBlock(a.lines, BODY_BEGIN, BODY_END);
    if (a.removed === 0 || b.removed === 0) {
        return {
            ok: false,
            action: 'restore_model_py',
            modelPy,
            changed: false,
            message: 'Found partial marker blocks; refusing blind edit. Restore manually from ' + backupPathFor(modelPy),
        };
    }
    const stripped = b.lines.join('');
    const mode = fs.statSync(modelPy).mode;
    atomicWriteFile(modelPy, stripped, mode);
    const metaPath = metaPathFor(modelPy);
    let originalSha;
    try {
        originalSha = JSON.parse(fs.readFileSync(metaPath, 'utf-8')).originalSha256;
    }
    catch { /* metadata optional */ }
    const newSha = sha256File(modelPy);
    const byteIdentical = originalSha ? newSha === originalSha : undefined;
    try {
        fs.rmSync(metaPath, { force: true });
    }
    catch { /* ignore */ }
    return {
        ok: true,
        action: 'restore_model_py',
        modelPy,
        changed: true,
        message: byteIdentical === false
            ? `Removed hook blocks from ${modelPy} (file also had unrelated edits, which were preserved). Restart the inference server.`
            : `Removed layer-15 projection hook from ${modelPy}; file matches pre-patch bytes. Restart the inference server.`,
        details: { byteIdenticalToOriginal: byteIdentical, sha256: newSha, originalSha256: originalSha },
    };
}
export const L15_PATCH_CONSTANTS = { LOAD_BEGIN, LOAD_END, BODY_BEGIN, BODY_END, BASIS_FILENAME };
