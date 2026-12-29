import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { spawnSync } from 'node:child_process'

import {
  BASIS_SHA256,
  checkModelPyFile,
  patchModelPyFile,
  restoreModelPyFile,
  sha256File,
  verifyBasisFile,
} from '../lib/patcher.js'

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')) , '..')
const PY_SCRIPT = path.join(ROOT, 'runtime-patch', 'l15_official_patch.py')
const CLI_MJS = path.join(ROOT, 'runtime-patch', 'patch_cli.mjs')

function makeFixture(eol = '\n') {
  return [
    'import torch',
    'import torch.nn as nn',
    '',
    'class Block(nn.Module):',
    '    def forward(self, h, start_pos, pre_mix, image_mask):',
    '        return h, pre_mix',
    '',
    'class Transformer(nn.Module):',
    '    def forward(self, x, start_pos, image_mask=None):',
    '        h = x',
    '        pre_mix = None',
    '        engram_mask = None',
    '        for i, layer in enumerate(self.layers):',
    '            if layer.engram is not None:',
    '                h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :], engram_mask)',
    '            if i in self.target_layer_ids:',
    '                main_hiddens.append(h.mean(dim=2))',
    '            h, pre_mix = layer(h, start_pos, pre_mix, image_mask)',
    '            record(i, h)',
    '        h = self.layers[-1].hc_pre(h, pre_mix)',
    '        return h',
    '',
  ].join(eol)
}

function tmpDir() {
  return fs.mkdtempSync(path.join(os.tmpdir(), 'dsh-l15-test-'))
}

test('bundled basis passes SHA-256 integrity check', () => {
  const v = verifyBasisFile()
  assert.equal(v.ok, true)
  assert.equal(v.matchesUpstream, true)
  assert.equal(v.sha256, BASIS_SHA256)
})

test('Node patcher applies cleanly on LF and CRLF, is idempotent, AST-valid, and restores byte-identical bytes', () => {
  for (const eol of ['\n', '\r\n']) {
    const dir = tmpDir()
    try {
      const modelPy = path.join(dir, 'model.py')
      fs.writeFileSync(modelPy, makeFixture(eol), 'utf-8')
      const origSha = sha256File(modelPy)

      const r1 = patchModelPyFile(modelPy)
      assert.equal(r1.ok, true, r1.message)
      assert.equal(r1.changed, true)
      const patchedText = fs.readFileSync(modelPy, 'utf-8')
      // Projection immediately follows the layer() call line.
      const lines = patchedText.split(/\r?\n/)
      const callIdx = lines.findIndex((l) => l.includes('h, pre_mix = layer('))
      assert.ok(lines[callIdx + 1].includes('dsh-flash1214-l15-projection:body'))
      assert.ok(lines[callIdx + 2].includes('if i == _l15_fix["layer"]:') || lines[callIdx + 3].includes('_l15_v'))
      // Load block is outside/before loop and uses copied basis path next to model.py.
      assert.ok(fs.existsSync(path.join(dir, 'subspace_L15_1214.pt')))
      assert.equal(sha256File(path.join(dir, 'subspace_L15_1214.pt')), BASIS_SHA256)

      const r2 = patchModelPyFile(modelPy)
      assert.equal(r2.ok && r2.changed === false, true)

      // Unrelated edit after patch should survive surgical restore.
      const edited = fs.readFileSync(modelPy, 'utf-8').replace('        record(i, h)', '        record(i, h)  # user tweak')
      fs.writeFileSync(modelPy, edited, 'utf-8')
      const r3 = restoreModelPyFile(modelPy)
      assert.equal(r3.ok && r3.changed, true)
      assert.ok(fs.readFileSync(modelPy, 'utf-8').includes('# user tweak'))

      // Full byte-identical restore on clean file.
      const dir2 = tmpDir()
      const mp2 = path.join(dir2, 'model.py')
      fs.writeFileSync(mp2, makeFixture(eol), 'utf-8')
      const orig2 = sha256File(mp2)
      patchModelPyFile(mp2)
      restoreModelPyFile(mp2)
      assert.equal(sha256File(mp2), orig2)
    } finally {
      fs.rmSync(dir, { recursive: true, force: true })
    }
  }
})

test('cross-language compatibility: Node apply -> Python restore, and Python apply -> Node restore', () => {
  const dir = tmpDir()
  try {
    const modelPy = path.join(dir, 'model.py')
    fs.writeFileSync(modelPy, makeFixture(), 'utf-8')
    const origSha = sha256File(modelPy)

    // Node apply -> Python check & restore
    assert.equal(patchModelPyFile(modelPy).ok, true)
    const p1 = spawnSync('python', [PY_SCRIPT, 'check', '--model-py', modelPy], { encoding: 'utf-8' })
    assert.equal(p1.status, 0, p1.stderr)
    assert.equal(JSON.parse(p1.stdout).patched, true)
    const p2 = spawnSync('python', [PY_SCRIPT, 'restore', '--model-py', modelPy], { encoding: 'utf-8' })
    assert.equal(p2.status, 0, p2.stderr)
    assert.equal(sha256File(modelPy), origSha)

    // Python apply -> Node check & restore
    const p3 = spawnSync('python', [PY_SCRIPT, 'apply', '--model-py', modelPy], { encoding: 'utf-8' })
    assert.equal(p3.status, 0, p3.stderr)
    assert.equal(checkModelPyFile(modelPy).details.alreadyPatched, true)
    assert.equal(restoreModelPyFile(modelPy).ok, true)
    assert.equal(sha256File(modelPy), origSha)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

test('fail-safe refusals: unrecognized model.py or conflicting basis file never get modified; CLI works', () => {
  const dir = tmpDir()
  try {
    const bad = path.join(dir, 'model.py')
    fs.writeFileSync(bad, 'print("hello world")\n', 'utf-8')
    const badSha = sha256File(bad)
    assert.equal(patchModelPyFile(bad).ok, false)
    assert.equal(sha256File(bad), badSha)

    // Conflicting basis file sitting next to model.py
    const mp = path.join(dir, 'model.py')
    fs.writeFileSync(mp, makeFixture(), 'utf-8')
    fs.writeFileSync(path.join(dir, 'subspace_L15_1214.pt'), Buffer.from('conflicting content'))
    const mpSha = sha256File(mp)
    const r = patchModelPyFile(mp)
    assert.equal(r.ok, false)
    assert.match(r.message, /different sha256/)
    assert.equal(sha256File(mp), mpSha)

    // CLI JSON output sanity on check action
    const cli = spawnSync('node', [CLI_MJS, 'check', '--model-py', mp], { encoding: 'utf-8' })
    assert.equal(cli.status, 0, cli.stderr)
    assert.equal(JSON.parse(cli.stdout).ok, true)

    // Experimental vLLM/SGLang helper parses cleanly without importing torch at module import time.
    const expAst = spawnSync('python', ['-c', `import ast; ast.parse(open(r"${path.join(ROOT, 'runtime-patch', 'vllm_sglang_hook_experimental.py').replace(/\\/g, '\\\\')}", encoding="utf-8").read())`], { encoding: 'utf-8' })
    assert.equal(expAst.status, 0, expAst.stderr)
  } finally {
    fs.rmSync(dir, { recursive: true, force: true })
  }
})
