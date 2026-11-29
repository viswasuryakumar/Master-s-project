const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const { test } = require('node:test');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const ts = require('typescript');
require.extensions['.tsx'] = (target, file) => {
  const compiled = ts.transpileModule(readFileSync(file, 'utf8'), {
    compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
  });
  target._compile(compiled.outputText, file);
};
const filename = path.resolve(__dirname, '../src/EvaluationWorkspace.tsx');
const compiled = ts.transpileModule(readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
});
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = Module._nodeModulePaths(path.dirname(filename));
loaded._compile(compiled.outputText, filename);
const { default: Workspace, EvaluationResults } = loaded.exports;
const report = {
  name: 'Saved results', coverage: { total: 3, evaluated: 1, excluded: 2, unlabeled: 1, abstained: 1 },
  confusion: { tp: 1, fp: 0, tn: 0, fn: 0 },
  metrics: { accuracy: 1, specificity: null, matthews_correlation: -1 },
};
test('workspace begins with file selection and a disabled submit button', () => {
  const html = renderToStaticMarkup(React.createElement(Workspace));
  assert.match(html, /type="file"/);
  assert.match(html, /disabled=""/);
  assert.match(html, /does not load or run models/);
});
test('report shows counts, undefined metrics and a signed correlation', () => {
  const html = renderToStaticMarkup(React.createElement(EvaluationResults, { report }));
  assert.match(html, /TP 1/);
  assert.match(html, /N\/A/);
  assert.match(html, /-1\.000/);
  assert.match(html, /100\.0%/);
  assert.match(html, /Download JSON/);
});
test('report names are escaped as text', () => {
  const html = renderToStaticMarkup(React.createElement(EvaluationResults, { report: { ...report, name: '<script>alert(1)</script>' } }));
  assert.match(html, /&lt;script&gt;/);
  assert.doesNotMatch(html, /<script>/);
});
