declare module '@deepseek-ai/cordis' {
  export interface Context {
    on(event: string, listener: (...args: any[]) => any, options?: { prepend?: boolean; global?: boolean } | boolean): any
    effect(fn: () => any, label?: string): any
    inject(deps: string[], callback: (ctx: Context) => any): any
    reflect?: { get(name: string, strict?: boolean): any }
    get(name: string, strict?: boolean): any
    logger?: { info(...args: any[]): void; warn(...args: any[]): void; debug(...args: any[]): void; error(...args: any[]): void }
  }
}

declare module '@deepseek-ai/schemastery' {
  const z: any
  export default z
}

declare module '@deepseek-ai/dsh-llm' {
  export function markAgentLoopRequest<T>(request: T): T
  export function isAgentLoopRequest(request: any): boolean
}

declare module '@deepseek-ai/dsh-tools' {
  export function defineTool(options: any): any
}
