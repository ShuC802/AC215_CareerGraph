// ESLint (flat config) for the no-build React frontend.
// app.js is a classic browser script that uses the React globals loaded from vendor/.
import js from '@eslint/js';
import globals from 'globals';

export default [
  { ignores: ['vendor/**', 'node_modules/**'] },
  js.configs.recommended,
  {
    files: ['app.js'],
    languageOptions: {
      ecmaVersion: 2022,
      sourceType: 'script',
      globals: { ...globals.browser, React: 'readonly', ReactDOM: 'readonly' },
    },
  },
  {
    files: ['server.mjs', 'eslint.config.js', 'app.test.mjs'],
    languageOptions: { ecmaVersion: 2022, sourceType: 'module', globals: globals.node },
  },
];
