// Empty browser shim for node-only modules that face-api.js references
// in code paths that never execute outside Node.js.
const shim: Record<string, never> = {};

export default shim;
