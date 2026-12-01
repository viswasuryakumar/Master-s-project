const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const ts = require('typescript');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const Module = require('node:module');
const filename = path.resolve(__dirname, '../src/GroupAnalysis.tsx');
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = module.paths;
loaded._compile(ts.transpileModule(fs.readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.React, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText, filename);
const { GroupResults, default: GroupAnalysis } = loaded.exports;
const summary = { coverage: { total: 3, evaluated: 2, excluded: 1 }, metrics: { accuracy: .5, precision: null, recall: 0, f1: 0 } };
const report = { groups: [{ ...summary, group: '<script>alert(1)</script>', eligible: false, delta_from_overall: { accuracy: -.25 } }],
  overall: summary, ungrouped: summary, group_count: 1, eligible_groups: 0, minimum_support: 5, interpretation: 'Descriptive comparisons.' };
const render = value => renderToStaticMarkup(React.createElement(GroupResults, { report: value }));

test('group names are escaped and support remains visible', () => {
  const html = render(report);
  assert.ok(html.includes('&lt;script&gt;'));
  assert.ok(!html.includes('<script>'));
  assert.ok(html.includes('Low support'));
  assert.ok(html.includes('-25.0 pp'));
});
test('undefined metrics remain N/A', () => {
  assert.ok(render(report).includes('N/A'));
});
test('empty groups explain the column mapping requirement', () => {
  assert.ok(render({ ...report, groups: [], group_count: 0 }).includes('Choose a group column'));
});
test('analysis requires input before it can be started', () => {
  const html = renderToStaticMarkup(React.createElement(GroupAnalysis, { csvText: '', columns: {}, name: 'test' }));
  assert.match(html, /disabled=""/);
  assert.ok(html.includes('No models are loaded'));
});
