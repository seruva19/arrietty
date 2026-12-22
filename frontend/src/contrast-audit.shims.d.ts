// Minimal ambient declarations for the W2-22 contrast audit test only.
// The frontend tsconfig does not include @types/node (no new deps allowed);
// the test needs just these builtins to read the real stylesheets and write
// the optional numeric-evidence report.

declare module "node:fs" {
  export function readFileSync(path: string, encoding: string): string;
  export function mkdirSync(path: string, opts?: { recursive?: boolean }): void;
  export function writeFileSync(path: string, data: string): void;
}

declare module "node:path" {
  export function resolve(...parts: string[]): string;
  export function dirname(path: string): string;
}

declare module "node:url" {
  export function fileURLToPath(url: string | URL): string;
}

declare const process: { env: Record<string, string | undefined> };
