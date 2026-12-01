const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const Module = require('node:module');
const filename = path.resolve(__dirname, '../src/TrainingComparison.tsx');
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = module.paths;
loaded._compile(ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.React, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText, filename);
const { TrainingComparisonResults, default: Panel } = loaded.exports;
const report = { recorded_configuration_matches: false, different_fields: [], missing_fields: ['seed'],
  interpretation: 'Training is not held-out evaluation.', configuration: [], stages: [] };
const render = value => renderToStaticMarkup(React.createElement(TrainingComparisonResults, { report: value }));

test('missing settings warn and empty stages are explained', () => {
  const html = render(report);
  assert.ok(html.includes('role="alert"'));
  assert.ok(html.includes('Neither history'));
});
test('missing epochs display N/A and stage names are escaped', () => {
  const html = render({ ...report, stages: [{ stage: '<script>', presence: 'right_only', common_epochs: 0,
    last_loss_delta: null, epochs: [{ epoch: 1, left: null, right: { loss: 1 }, loss_delta: null,
      class_token_accuracy_delta: null }] }] });
  assert.ok(html.includes('&lt;script&gt;'));
  assert.ok(!html.includes('<script>'));
  assert.ok(html.includes('N/A'));
});
test('comparison requires both history files', () => {
  const html = renderToStaticMarkup(React.createElement(Panel));
  assert.match(html, /disabled=""/);
  assert.ok(html.includes('Left baseline'));
  assert.ok(html.includes('Right candidate'));
});
