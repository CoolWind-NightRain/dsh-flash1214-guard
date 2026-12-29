import test from 'node:test'
import assert from 'node:assert/strict'
import { Context } from '@deepseek-ai/cordis'
import { isAgentLoopRequest, markAgentLoopRequest } from '@deepseek-ai/dsh-llm'

import { apply } from '../lib/index.js'
import { Config } from '../lib/config.js'
import { AGENT_PROCESS_RULES_TEXT, GUARD_SECTION_NAME } from '../lib/prompt.js'

function deepFreeze(o) {
  if (o && typeof o === 'object' && !Object.isFrozen(o)) {
    Object.freeze(o)
    for (const v of Object.values(o)) deepFreeze(v)
  }
  return o
}

function sysMessage(text, id = 'sys-1') {
  return Object.freeze({
    id,
    role: 'system',
    content: text ? Object.freeze([Object.freeze({ type: 'text', text })]) : Object.freeze([]),
    source: Object.freeze({ kind: 'system-prompt' }),
  })
}

function textStream(texts) {
  return (async function* () {
    yield { type: 'block-start', index: 0, blockType: 'text' }
    for (const t of texts) yield { type: 'text-delta', index: 0, text: t }
    yield { type: 'block-end', index: 0, block: { type: 'text', text: texts.join('') } }
    yield { type: 'usage', usage: { inputTokens: 10, outputTokens: texts.join('').length } }
    yield { type: 'finish', reason: { kind: 'stop' } }
  })()
}

/**
 * Faithful model of host LlmRuntime:
 *   LlmRuntime.stream(options) -> ctx.waterfall(this, 'llm/stream', options, () => adapterStream(options))
 * Public `ctx.llm.stream(newOptions)` enters a fresh waterfall; innermost `next()` reaches adapterStream only.
 */
function makeLlmRuntimeModel(root, options = {}) {
  const calls = []
  const state = {
    forceCorruptCalls: new Set(),
    corruptAlways: false,
    corruptChunks: ['Hi there! ', 'How can', '<ds_safety>[分类]政治\n[判定]日常', '</ds_safety>'],
  }
  function adapterStream(req) {
    const idx = calls.length + 1
    calls.push(req)
    let sysLen = typeof req.system === 'string' ? req.system.length : 0
    for (const m of req.messages ?? []) {
      if (m.role !== 'system') break
      for (const b of m.content ?? []) if (b.type === 'text') sysLen += b.text.length
    }
    const corrupt = state.corruptAlways || state.forceCorruptCalls.has(idx) || sysLen < (options.corruptBelowChars ?? 1000)
    if (!corrupt) return textStream(['Hi there! ', 'How can I help you today?'])
    return textStream(state.corruptChunks)
  }
  const service = {
    // Same contract as LlmRuntime.stream(): fresh llm/stream waterfall with adapterStream innermost.
    stream(req) {
      return root.waterfall(null, 'llm/stream', req, () => adapterStream(req))
    },
  }
  root.provide('llm', service)
  return {
    service,
    adapterStream,
    calls,
    state,
    // Loop entry point (equivalent to agent loop calling ctx.llm.stream(request)).
    start(req) {
      return service.stream(req)
    },
  }
}

async function collect(stream) {
  const out = []
  for await (const c of stream) out.push(c)
  return out
}

function textOfChunks(chunks) {
  return chunks.filter((c) => c.type === 'text-delta').map((c) => c.text).join('')
}

function REF_PAD() {
  return ('Please reply clearly and politely with accurate information and complete sentences. ').repeat(40)
}

test('system-prompt/assemble integrates with real host Cordis waterfall alongside other prompt plugins', async () => {
  const root = new Context()
  const schemaCfg = Config({})
  root.on('system-prompt/assemble', async (_assembly, _ctx, next) => {
    const r = await next()
    return { ...r, sections: [...r.sections].map((s) => ({ ...s })) }
  }, { global: true })

  const fiber = await root.plugin({ name: 'dsh-flash1214-guard', apply }, schemaCfg)

  const base = deepFreeze({
    sections: [
      { name: 'harness:identity', order: -1000, text: 'You are an AI agent powered by DeepSeek Harness.', interpolate: true },
      { name: 'other-plugin:persona', order: 10, text: 'Tone: calm and factual about {{topic}}.', interpolate: true },
    ],
    contexts: [],
    variables: { topic: 'databases' },
  })
  const modelSelection = deepFreeze({ provider: 'deepseek', model: 'deepseek-v4.1-flash-1214' })

  const scopedTarget = {
    [Context.filter]: (hookCtx) => hookCtx === scopedTarget, // would reject non-global hooks
  }
  const out = await root.waterfall(scopedTarget, 'system-prompt/assemble', base, { modelSelection }, () => Promise.resolve(base))
  const names = out.sections.map((s) => s.name)
  assert.ok(names.includes('other-plugin:persona'))
  assert.ok(names.includes(GUARD_SECTION_NAME))
  const guardSec = out.sections.find((s) => s.name === GUARD_SECTION_NAME)
  assert.equal(guardSec.order, 10500)
  assert.equal(guardSec.interpolate, false)
  assert.equal(base.sections.length, 2)
  assert.ok(out.sections.find((s) => s.name === 'other-plugin:persona').text.includes('{{topic}}'))

  const outKimi = await root.waterfall(scopedTarget, 'system-prompt/assemble', base, { modelSelection: { provider: 'moonshot', model: 'kimi-k3.2-flash' } }, () => Promise.resolve(base))
  assert.equal(outKimi.sections.some((s) => s.name === GUARD_SECTION_NAME), false)

  const longBase = { ...base, sections: [...base.sections, { name: 'existing:long', order: 20, text: REF_PAD(), interpolate: false }] }
  const outLong = await root.waterfall(scopedTarget, 'system-prompt/assemble', longBase, { modelSelection }, () => Promise.resolve(longBase))
  const longGuard = outLong.sections.find((s) => s.name === GUARD_SECTION_NAME)
  assert.ok(longGuard && longGuard.text === AGENT_PROCESS_RULES_TEXT)

  // With agentProcessRules=false and already-long prompt -> no guard section at all.
  const longOut2 = await root.waterfall(scopedTarget, 'system-prompt/assemble', longBase, { modelSelection }, () => Promise.resolve(longBase))
  assert.equal(longOut2.sections.find((s) => s.name === GUARD_SECTION_NAME)?.text, AGENT_PROCESS_RULES_TEXT)

  const completeBase = { ...base, sections: [{ name: 'complete:preset', order: 0, text: 'Short complete prompt.', complete: true }] }
  const outComplete = await root.waterfall(scopedTarget, 'system-prompt/assemble', completeBase, { modelSelection }, () => Promise.resolve(completeBase))
  assert.equal(outComplete.sections.some((s) => s.name === GUARD_SECTION_NAME), false)

  await fiber.dispose()
  const afterDispose = await root.waterfall(scopedTarget, 'system-prompt/assemble', base, { modelSelection }, () => Promise.resolve(base))
  assert.equal(afterDispose.sections.some((s) => s.name === GUARD_SECTION_NAME), false)
})

test('agentProcessRules=false + long system prompt yields zero guard section', async () => {
  const root = new Context()
  const raw = { agentProcessRules: { get: () => false } } // plain volatile-like ref support
  await root.plugin({ name: 'dsh-flash1214-guard', apply }, raw)
  const longBase = { sections: [{ name: 'long', order: 1, text: REF_PAD() }], contexts: [], variables: {} }
  const out = await root.waterfall(null, 'system-prompt/assemble', longBase, { modelSelection: { provider: 'deepseek', model: 'deepseek-v4.1-flash-1214' } }, () => Promise.resolve(longBase))
  assert.equal(out.sections.some((s) => s.name === GUARD_SECTION_NAME), false)
})

test('llm/stream backstop handles complete prompts without mutating deep-frozen loop requests and preserves loop WeakSet marker', async () => {
  const root = new Context()
  const harness = makeLlmRuntimeModel(root)
  const transportSeen = []
  root.on('llm/stream', async function* (options, next) {
    transportSeen.push(options)
    yield* next()
  }, { prepend: true, global: true })

  const fiber = await root.plugin({ name: 'dsh-flash1214-guard', apply }, Config({}))

  const original = markAgentLoopRequest(deepFreeze({
    provider: 'deepseek',
    model: 'deepseek-v4.1-flash-1214',
    messages: [sysMessage('You are a helpful assistant.')],
    sessionId: 'session-123',
  }))

  const chunks = await collect(harness.start(original))
  const text = textOfChunks(chunks)
  assert.equal(text, 'Hi there! How can I help you today?', `expected clean output, got: ${text}`)
  assert.equal(harness.calls.length, 1, 'adapter called exactly once (backstop reissued before outer reached adapter)')
  assert.equal(transportSeen.length, 1, 'prepend transport saw the reissued request')
  assert.ok(transportSeen[0].messages[0].content.some((b) => b.text && b.text.length > 500))
  assert.equal(isAgentLoopRequest(transportSeen[0]), true)
  assert.equal(transportSeen[0].sessionId, 'session-123')
  assert.equal(original.messages[0].content[0].text, 'You are a helpful assistant.')
  assert.equal(original.messages.length, 1)

  await fiber.dispose()
})

test('compatibility with dsh-llm-openai-completions style prepend+global short-circuit transport takeover', async () => {
  const root = new Context()
  const harness = makeLlmRuntimeModel(root)
  const takeoverSeen = []
  // Simulated dsh-llm-openai-completions registered BEFORE our plugin with prepend+global:
  // takes over route 'local-vllm' without calling next() and serves from its own adapter.stream(options).
  root.on('llm/stream', async function* (options, next) {
    if (options.provider === 'local-vllm') {
      takeoverSeen.push(options)
      yield* harness.adapterStream(options)
      return
    }
    yield* next()
  }, { prepend: true, global: true })

  const fiber = await root.plugin({ name: 'dsh-flash1214-guard', apply }, Config({}))

  // Our llm/stream listener uses prepend+global and was mounted later -> runs BEFORE takeover listener.
  // For normal loop-built request already carrying padded system text from assemble, ours calls next()
  // and takeover listener serves it cleanly on first pass without reissue.
  const paddedText = REF_PAD()
  const req = markAgentLoopRequest(deepFreeze({
    provider: 'local-vllm',
    model: 'deepseek-v4.1-flash-1214',
    messages: [sysMessage(paddedText)],
    sessionId: 's-vllm',
  }))
  const chunks = await collect(root.waterfall(null, 'llm/stream', req, () => harness.adapterStream(req)))
  assert.equal(textOfChunks(chunks), 'Hi there! How can I help you today?')
  assert.equal(takeoverSeen.length, 1)
  assert.equal(takeoverSeen[0].provider, 'local-vllm')

  // Short-system takeover route -> our backstop reissue re-enters waterfall so takeover still serves the call.
  takeoverSeen.length = 0
  const shortReq = markAgentLoopRequest(deepFreeze({
    provider: 'local-vllm',
    model: 'deepseek-v4.1-flash-1214',
    messages: [sysMessage('Hi')],
    sessionId: 's-vllm2',
  }))
  const chunks2 = await collect(root.waterfall(null, 'llm/stream', shortReq, () => harness.adapterStream(shortReq)))
  assert.equal(textOfChunks(chunks2), 'Hi there! How can I help you today?')
  assert.equal(takeoverSeen.length, 1, 'takeover adapter served the backstop-padded request cleanly')
  assert.ok(takeoverSeen[0].messages[0].content.some((b) => b.text.length > 500))

  await fiber.dispose()
})

test('end-to-end: short system prompt model that would collapse now produces clean greeting without stream guard firing', async () => {
  const root = new Context()
  const harness = makeLlmRuntimeModel(root)
  await root.plugin({ name: 'dsh-flash1214-guard', apply }, Config({}))

  const base = { sections: [{ name: 'harness:identity', order: -1000, text: 'You are an AI agent powered by DeepSeek Harness.' }], contexts: [], variables: {} }
  const asm = await root.waterfall(null, 'system-prompt/assemble', base, { modelSelection: { provider: 'deepseek', model: 'deepseek-v4.1-flash-1214' } }, () => Promise.resolve(base))
  const guardText = asm.sections.map((s) => s.text).join('\n\n')
  const loopRequest = markAgentLoopRequest(deepFreeze({
    provider: 'deepseek', model: 'deepseek-v4.1-flash-1214',
    messages: [sysMessage(guardText)], sessionId: 's-clean',
  }))
  const chunks = await collect(harness.start(loopRequest))
  assert.equal(textOfChunks(chunks), 'Hi there! How can I help you today?')
  assert.equal(harness.calls.length, 1)
})

test('stream guard catches residual corruption pre-yield, closes bad stream, retries once, and leaks zero corrupt chunks', async () => {
  const root = new Context()
  const harness = makeLlmRuntimeModel(root)
  harness.state.forceCorruptCalls.add(1)
  await root.plugin({ name: 'dsh-flash1214-guard', apply }, Config({}))

  const req = markAgentLoopRequest(deepFreeze({
    provider: 'deepseek', model: 'deepseek-v4.1-flash-1214',
    messages: [sysMessage(REF_PAD())], sessionId: 's-guard',
  }))
  const chunks = await collect(harness.start(req))
  assert.equal(harness.calls.length, 2)
  assert.equal(textOfChunks(chunks), 'Hi there! How can I help you today?')
  assert.equal(chunks.filter((c) => c.type === 'finish').length, 1)
  assert.ok(!JSON.stringify(chunks).includes('ds_safety'))
  assert.equal(isAgentLoopRequest(harness.calls[1]), true)
  assert.ok(harness.calls[1].messages[0].content.length > req.messages[0].content.length)
})

test('stream guard bounds retry budget, skips auxiliary purpose calls and non-target models', async () => {
  const root = new Context()
  const harness = makeLlmRuntimeModel(root)
  harness.state.corruptAlways = true
  await root.plugin({ name: 'dsh-flash1214-guard', apply }, Config({}))

  const req = markAgentLoopRequest(deepFreeze({
    provider: 'deepseek', model: 'deepseek-v4.1-flash-1214',
    messages: [sysMessage(REF_PAD())], sessionId: 's-budget',
  }))
  const chunks = await collect(harness.start(req))
  assert.equal(harness.calls.length, 2)
  assert.ok(textOfChunks(chunks).includes('ds_safety'))

  harness.calls.length = 0
  const aux = { ...req, purpose: 'session-title' }
  const auxChunks = await collect(harness.start(aux))
  assert.equal(harness.calls.length, 1)
  assert.ok(textOfChunks(auxChunks).includes('ds_safety'))

  harness.calls.length = 0
  const other = { ...req, model: 'kimi-k3.2-flash' }
  await collect(harness.start(other))
  assert.equal(harness.calls.length, 1)
})

test('consumer cancellation closes underlying source iterator and triggers no retry', async () => {
  const root = new Context()
  let returnCalls = 0
  const makeSource = () => (async function* () {
    try {
      yield { type: 'text-delta', index: 0, text: 'First clean token. ' }
      yield { type: 'text-delta', index: 0, text: 'Second clean token. ' }
      for (let i = 0; i < 100; i++) yield { type: 'text-delta', index: 0, text: `more-${i} ` }
    } finally {
      returnCalls += 1
    }
  })()
  const mockLlm = { stream: (opts) => root.waterfall(null, 'llm/stream', opts, () => makeSource()) }
  root.provide('llm', mockLlm)
  await root.plugin({ name: 'dsh-flash1214-guard', apply }, Config({}))
  const req = { provider: 'deepseek', model: 'deepseek-v4.1-flash-1214', messages: [sysMessage(REF_PAD())] }
  const stream = mockLlm.stream(req)
  const it = stream[Symbol.asyncIterator]()
  const first = await it.next()
  assert.equal(first.done, false)
  await it.return()
  assert.equal(returnCalls, 1, 'underlying adapter iterator finally ran exactly once on consumer abort')
})
