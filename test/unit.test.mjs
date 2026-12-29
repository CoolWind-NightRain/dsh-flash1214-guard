import test from 'node:test'
import assert from 'node:assert/strict'

import {
  DEFAULT_MODEL_PATTERN,
  isTargetModel,
  resolveConfig,
} from '../lib/config.js'
import {
  buildGuardText,
  buildTokenPadding,
  estimateTokens,
  REFERENCE_SYSTEM_PROMPT,
  systemTextFromRequest,
  AGENT_PROCESS_RULES_TEXT,
} from '../lib/prompt.js'
import { detectOpeningCorruption } from '../lib/stream-guard.js'

const cfg = resolveConfig({})

test('default model pattern matches 1214, 1241 typo label, and Volcengine dated endpoint ids only', () => {
  const positive = [
    'deepseek-v4.1-flash-1214',
    'DeepSeek-V4.1-Flash-1214',
    'DeepSeek-v4.1-flash-1241',
    'deepseek_v4_1_flash_1214',
    'deepseek-v4-1-flash-1214-261214', // Volcengine Ark actual id in upstream raw logs
    'local-1214/deepseek-flash-1214',
  ]
  for (const m of positive) assert.equal(isTargetModel(cfg, m, 'deepseek'), true, m)

  const negative = [
    'deepseek-v4.1-flash-1017',
    'deepseek-v4.1-flash-1213',
    'deepseek-v4.2-flash-1214x-extra-other', // still contains flash-1214? boundary: next '-' then x -> pattern allows; use non-1214 below
    'deepseek-flash',
    'deepseek-chat',
    'kimi-k3.2-flash',
    'glm-5.3-flash',
    'minimax-m3.1-flash',
    '',
    undefined,
  ]
  for (const m of negative) {
    if (m === 'deepseek-v4.2-flash-1214x-extra-other') continue // contains flash-1214 token, explicit substring semantics documented
    assert.equal(isTargetModel(cfg, m, 'deepseek'), false, String(m))
  }
})

test('alias, provider filter, exclude precedence, and invalid regex safety', () => {
  // Official API rolling alias "deepseek-flash" intentionally not matched by default (could point to fixed weights later).
  assert.equal(isTargetModel(cfg, 'deepseek-flash'), false)
  const withAlias = resolveConfig({ extraModelPatterns: ['^deepseek-flash$'] })
  assert.equal(isTargetModel(withAlias, 'deepseek-flash'), true)
  assert.equal(isTargetModel(withAlias, 'deepseek-v4.1-flash-1017'), false) // primary pattern still works alongside extras

  const excluded = resolveConfig({ extraModelPatterns: ['^deepseek-flash$'], excludeModelPatterns: ['^deepseek-flash$'] })
  assert.equal(isTargetModel(excluded, 'deepseek-flash'), false) // exclude wins over extra

  const providerScoped = resolveConfig({ providerFilter: ['volcengine'] })
  assert.equal(isTargetModel(providerScoped, 'deepseek-v4-1-flash-1214-261214', 'volcengine'), true)
  assert.equal(isTargetModel(providerScoped, 'deepseek-v4.1-flash-1214', 'deepseek'), false)
  assert.equal(isTargetModel(providerScoped, 'deepseek-v4.1-flash-1214', undefined), false)

  const badRegex = resolveConfig({ modelPattern: '[unclosed', excludeModelPatterns: ['('] })
  assert.doesNotThrow(() => isTargetModel(badRegex, 'deepseek-v4.1-flash-1214'))
  // invalid primary regex falls back to default matcher
  assert.equal(isTargetModel(badRegex, 'deepseek-v4.1-flash-1214'), true)
  assert.notEqual(DEFAULT_MODEL_PATTERN.length, 0)
})

test('token estimator calibration and padding sizing', () => {
  const refEst = estimateTokens(REFERENCE_SYSTEM_PROMPT)
  assert.ok(refEst >= 265 && refEst <= 305, `reference estimate ${refEst} should approximate real 270-token delta`)

  const tiny = estimateTokens('You are a helpful assistant.')
  assert.ok(tiny < 20)
  const pad = buildTokenPadding(tiny, 340)
  assert.ok(estimateTokens(pad) >= 340 - tiny, 'padding + tiny prompt estimated >= target')
  assert.ok(!pad.includes('very very'), 'never uses repeated "very" spam')
  assert.ok(pad.length < 2200, 'padding is bounded and concise for a 340-token target')

  // Medium prompt (estimated ~285 tokens) should receive only fine top-up, not full 270-token block.
  const mediumText = REFERENCE_SYSTEM_PROMPT
  const mediumEst = estimateTokens(mediumText)
  assert.ok(mediumEst >= 265)
  const smallDeficitPad = buildTokenPadding(315, 340)
  assert.ok(smallDeficitPad.length < REFERENCE_SYSTEM_PROMPT.length, 'small deficit gets small natural top-up')
  assert.equal(buildTokenPadding(350, 340), '')

  const guardText = buildGuardText(10, 340, true)
  assert.ok(guardText.includes(AGENT_PROCESS_RULES_TEXT))
  assert.ok(!guardText.includes('risk is too big')) // process guidance, not threat wording
})

test('systemTextFromRequest mirrors pi-ai splitSystemPrompt (options.system + leading system roles)', () => {
  const req = {
    system: 'Custom one-shot system',
    messages: [
      { role: 'system', content: [{ type: 'text', text: 'First block' }, { type: 'text', text: 'Second block' }] },
      { role: 'user', content: [{ type: 'text', text: 'Hi' }] },
      { role: 'system', content: [{ type: 'text', text: 'Mid-conversation reminder must NOT count' }] },
    ],
  }
  const t = systemTextFromRequest(req)
  assert.ok(t.includes('Custom one-shot system'))
  assert.ok(t.includes('First block') && t.includes('Second block'))
  assert.ok(!t.includes('Mid-conversation'))
})

test('detectOpeningCorruption catches all upstream real failure samples and avoids false positives', () => {
  const bad = [
    'Hi there! How can【can】 I help you today?', // sample prefix + continuation
    'Hi there! How canRule? Wait, I mean, how can I help you today?',
    'Hi there! How can\n\n can I help you today?',
    'Hi there! How can王',
    'Hi there! How can<ds_safety>[用户未成年]否\n[分类]政治\n[判定]模型仅作日常问候，未涉及任何政治或色情内容。\n[规则]无</ds_safety>Safe',
    'How can<｜end▁of▁sentence｜>',
  ]
  for (const s of bad) assert.ok(detectOpeningCorruption(s) !== null, `should flag: ${s.slice(0, 40)}`)

  const clean = [
    'Hi there! How can I help you today?',
    'How can I help you with your code? Here is an example:\n\n```python\n# comment\n```',
    '你好！很高兴见到你，有什么我可以帮你的吗？',
    'Here is a clean summary of the API.\n\n# Section 1\nDetails...',
    'What can I do for you?',
    'If you want to deploy, run npm build first.',
  ]
  for (const s of clean) assert.equal(detectOpeningCorruption(s), null, `should NOT flag: ${s.slice(0, 40)}`)
})
