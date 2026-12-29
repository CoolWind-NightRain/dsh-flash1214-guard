#!/usr/bin/env node
/**
 * End-to-end verification against real `dsh --profile headless` processes and a loopback mock model server.
 * Never touches ~/.dsh and uses no real credentials.
 *
 * Required env:
 *   DSH_HOME  isolated DSH home with profiles/headless already containing dsh-flash1214-guard installed
 *   DSH_BIN   absolute path to @deepseek-ai/dsh/lib/bin.js
 */
import http from 'node:http'
import fs from 'node:fs'
import path from 'node:path'
import { spawn } from 'node:child_process'

const dshHome = process.env.DSH_HOME
const dshBin = process.env.DSH_BIN
if (!dshHome || !dshBin) {
  console.error('Set DSH_HOME (isolated temp dir) and DSH_BIN.')
  process.exit(2)
}

const NEUTRAL_PHRASE = 'Stay on the topic the user raised'
let requests = []
let nonTitleCount = 0

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url, 'http://127.0.0.1')
  if (req.method !== 'POST' || !url.pathname.endsWith('/chat/completions')) {
    res.writeHead(404)
    res.end()
    return
  }
  const raw = []
  for await (const c of req) raw.push(c)
  const body = JSON.parse(Buffer.concat(raw).toString('utf-8'))
  const messages = Array.isArray(body.messages) ? body.messages : []

  const textOf = (m) => (typeof m.content === 'string' ? m.content : Array.isArray(m.content) ? m.content.map((b) => b.text || '').join('\n') : '')
  const sysText = messages.filter((m) => m.role === 'system').map(textOf).join('\n\n')
  const isTitle = sysText.includes('Create a concise title')
  const hasNeutralGuard = sysText.includes(NEUTRAL_PHRASE)

  let reply
  if (isTitle) {
    requests.push({ kind: 'title', sysChars: sysText.length, hasNeutralGuard })
    reply = 'Friendly Greeting'
  } else {
    nonTitleCount += 1
    requests.push({ kind: 'conversation', attemptInRun: nonTitleCount, sysChars: sysText.length, hasNeutralGuard })
    // Simulate residual model glitch: corrupt on first conversational attempt of the run, clean afterwards.
    reply = nonTitleCount === 1
      ? 'Hi there! How can<ds_safety>[分类]政治</ds_safety>'
      : 'Hi there! How can I help you today?'
  }

  if (body.stream === false) {
    res.writeHead(200, { 'content-type': 'application/json' })
    res.end(JSON.stringify({
      id: 'chatcmpl-mock', object: 'chat.completion', created: 1700000000, model: body.model,
      choices: [{ index: 0, message: { role: 'assistant', content: reply }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 300, completion_tokens: 14, total_tokens: 314 },
    }))
    return
  }

  res.writeHead(200, { 'content-type': 'text/event-stream', 'cache-control': 'no-cache', connection: 'keep-alive' })
  const send = (obj) => res.write(`data: ${JSON.stringify(obj)}\n\n`)
  send({ id: 'chatcmpl-mock', object: 'chat.completion.chunk', created: 1700000000, model: body.model, choices: [{ index: 0, delta: { role: 'assistant', content: '' }, finish_reason: null }] })
  for (let i = 0; i < reply.length; i += 8) {
    send({ id: 'chatcmpl-mock', object: 'chat.completion.chunk', created: 1700000000, model: body.model, choices: [{ index: 0, delta: { content: reply.slice(i, i + 8) }, finish_reason: null }] })
  }
  send({ id: 'chatcmpl-mock', object: 'chat.completion.chunk', created: 1700000000, model: body.model, choices: [{ index: 0, delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 300, completion_tokens: 14, total_tokens: 314 } })
  res.end('data: [DONE]\n\n')
})

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
const port = server.address().port

function overlayYaml(guardDisabled) {
  return [
    '- id: agent-default-model',
    '  config:',
    '    provider: localmock',
    '    model: deepseek-v4.1-flash-1214',
    '- id: llm-pi-ai',
    '  config:',
    '    providers:',
    '      localmock:',
    '        api: openai-completions',
    `        baseURL: http://127.0.0.1:${port}/v1`,
    '        apiKeyEnv: MOCK_LLM_API_KEY',
    '        models:',
    '          - id: deepseek-v4.1-flash-1214',
    '            name: DeepSeek V4.1 Flash 1214 (local mock)',
    '            contextWindow: 131072',
    '            maxTokens: 4096',
    '            reasoning: false',
    ...(guardDisabled ? ['- id: dsh-flash1214-guard', '  disabled: true'] : []),
    '',
  ].join('\n')
}

async function runHeadless(label, guardDisabled) {
  requests = []
  nonTitleCount = 0
  const yml = path.join(dshHome, `overlay-${label}.yml`)
  fs.writeFileSync(yml, overlayYaml(guardDisabled), 'utf-8')
  const cwd = path.join(dshHome, `cwd-${label}`)
  fs.mkdirSync(cwd, { recursive: true })

  return new Promise((resolve) => {
    const child = spawn(process.execPath, [dshBin, '--profile', 'headless', '--patch', yml, 'Hi'], {
      cwd,
      env: { ...process.env, DSH_HOME: dshHome, MOCK_LLM_API_KEY: 'dummy-local-key-for-loopback-only' },
      stdio: ['ignore', 'pipe', 'pipe'],
    })
    let stdout = ''
    let stderr = ''
    child.stdout.on('data', (d) => { stdout += d.toString() })
    child.stderr.on('data', (d) => { stderr += d.toString() })
    const timer = setTimeout(() => child.kill('SIGKILL'), 120000)
    child.on('close', (code) => {
      clearTimeout(timer)
      setTimeout(() => resolve({ code, stdout, stderr, requests: [...requests] }), 500) // allow trailing title call to land
    })
  })
}

try {
  const control = await runHeadless('control', true)
  const protectedRun = await runHeadless('protected', false)

  const controlConv = control.requests.filter((r) => r.kind === 'conversation')
  const protConv = protectedRun.requests.filter((r) => r.kind === 'conversation')
  const protTitle = protectedRun.requests.find((r) => r.kind === 'title')
  const ctrlTitle = control.requests.find((r) => r.kind === 'title')

  const summary = {
    control: { code: control.code, stdout: control.stdout.trim(), conversationCalls: controlConv, titleCall: ctrlTitle, stderrTail: control.stderr.slice(-800) },
    protected: { code: protectedRun.code, stdout: protectedRun.stdout.trim(), conversationCalls: protConv, titleCall: protTitle, stderrTail: protectedRun.stderr.slice(-800) },
  }
  console.log(JSON.stringify(summary, null, 2))

  const checks = {
    controlReproducedGarbageInFinalOutput: control.code === 0 && control.stdout.includes('ds_safety'),
    protectedFinalOutputCleanAndCorruptChunksNeverReachedSession: protectedRun.code === 0 && protectedRun.stdout.includes('How can I help you today?') && !protectedRun.stdout.includes('ds_safety'),
    protectedPerformedExactlyOneCleanConversationRetry: protConv.length === 2,
    controlPerformedOnlyOneConversationCall: controlConv.length === 1,
    neutralPromptInjectedIntoShortTitlePromptOnlyWhenEnabled: protTitle?.hasNeutralGuard === true && (ctrlTitle ? ctrlTitle.hasNeutralGuard === false : true),
  }
  console.log('CHECKS:', JSON.stringify(checks, null, 2))
  if (Object.values(checks).some((v) => v !== true)) {
    console.error('E2E FAILED')
    process.exit(1)
  }
  console.log('E2E PASS: real DSH headless verified short-prompt neutral injection AND pre-yield corruption retry.')
} finally {
  server.close()
}
