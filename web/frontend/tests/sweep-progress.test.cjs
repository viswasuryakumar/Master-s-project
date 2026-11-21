const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const Module = require('node:module');
const filename = path.resolve(__dirname, '../src/SweepProgress.tsx');
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = module.paths;
loaded._compile(ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.React, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText, filename);
const { SweepProgressResults, default: Panel } = loaded.exports;
const report = { name: 'demo', run_count: 1, expected_epochs: 2, recorded_epochs: 0,
  states: { pending: 1 }, interpretation: 'Saved history is not live status.', runs: [
    { id: '<script>', dataset: 'Liberty', seed: 42, status: 'pending', expected_epochs: 2,
      recorded_epochs: 0, optimizer_updates: 0, target_tokens: 0, issues: [] }] };

test('run identifiers are escaped and epoch counts remain explicit', () => {
  const html = renderToStaticMarkup(React.createElement(SweepProgressResults, { report }));
  assert.ok(html.includes('&lt;script&gt;'));
  assert.ok(!html.includes('<script>'));
  assert.ok(html.includes('0 / 2'));
});
test('panel requires an explicit bundle selection', () => {
  const html = renderToStaticMarkup(React.createElement(Panel));
  assert.match(html, /disabled=""/);
  assert.ok(html.includes('Listing experiment bundles'));
  assert.ok(html.includes('does not launch training'));
});
