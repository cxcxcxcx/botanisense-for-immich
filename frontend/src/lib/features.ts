// Build-time feature switches. Vite inlines `import.meta.env.VITE_*` as
// literals, so a disabled feature's branches are dead code and its
// lazily-imported modules (and their deps) are dropped from the bundle.

// BotaniSense account integration: sign-in, the Diary tab and "Send to
// BotaniSense". On by default since 0.3.0; nothing is sent to BotaniSense
// until the user connects an account. Build it out completely with
// VITE_BOTANISENSE_ENABLED=0 (Docker: `--build-arg VITE_BOTANISENSE_ENABLED=0`).
export const BOTANISENSE_ENABLED =
  import.meta.env.VITE_BOTANISENSE_ENABLED !== '0' &&
  import.meta.env.VITE_BOTANISENSE_ENABLED !== 'false';
