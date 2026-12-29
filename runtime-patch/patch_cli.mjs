#!/usr/bin/env node
// Zero-dependency CLI wrapper around the built plugin patcher (../lib/patcher.js).
import { pathToFileURL } from 'node:url'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const here = path.dirname(fileURLToPath(import.meta.url))
const mod = await import(pathToFileURL(path.resolve(here, '..', 'lib', 'patcher.js')).href)

function argValue(args, name) {
  const i = args.indexOf(name)
  return i >= 0 && i + 1 < args.length ? args[i + 1] : undefined
}

const args = process.argv.slice(2)
const cmd = args[0]
const modelPy = argValue(args, '--model-py')
const basis = argValue(args, '--basis')
const force = args.includes('--force')

function usage() {
  console.log(`Usage:
  node patch_cli.mjs verify-basis [--basis <subspace.pt>]
  node patch_cli.mjs check        --model-py <inference/model.py>
  node patch_cli.mjs apply        --model-py <inference/model.py> [--basis <subspace.pt>]
  node patch_cli.mjs restore      --model-py <inference/model.py> [--force]

Notes:
  - apply patches a COPY of your official model.py in place ONLY after writing <model.py>.l15-1214.bak
    and passing Python ast.parse validation. Original weights are never touched.
  - Restart your Python inference server after apply or restore.
  - Marker protocol matches runtime-patch/l15_official_patch.py and the DSH flash1214_guard tool.`)
}

let result
switch (cmd) {
  case 'verify-basis':
    result = mod.verifyBasisFile(basis)
    break
  case 'check':
    if (!modelPy) { usage(); process.exit(2) }
    result = mod.checkModelPyFile(modelPy)
    break
  case 'apply':
    if (!modelPy) { usage(); process.exit(2) }
    result = mod.patchModelPyFile(modelPy, basis)
    break
  case 'restore':
    if (!modelPy) { usage(); process.exit(2) }
    result = mod.restoreModelPyFile(modelPy, force)
    break
  default:
    usage()
    process.exit(2)
}

console.log(JSON.stringify(result, null, 2))
if (result && result.ok === false) process.exit(1)
