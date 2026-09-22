/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Override the API origin, e.g. "https://api.example.org/api". Defaults to "/api". */
  readonly VITE_API_BASE?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}

/**
 * `tokens.js` is plain ESM so the Node theme generator and the React app can
 * share one source of truth. TypeScript infers the shape from the JS itself;
 * this declaration only exists so the module resolves under `allowJs`.
 */
declare module '*/theme/tokens' {
  const theme: typeof import('./theme/tokens').theme;
  export { theme };
  export default theme;
}
