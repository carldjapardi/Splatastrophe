declare module 'fs' {
  export function mkdirSync(path: string, opts?: { recursive?: boolean }): void;
  export function writeFileSync(path: string, data: string): void;
}
declare module 'os' {
  export function tmpdir(): string;
}
declare module 'path' {
  export function join(...parts: string[]): string;
}
declare const process: { env: Record<string, string | undefined> };
