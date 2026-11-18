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
const filename = path.resolve(__dirname, '../src/TrainingHistory.tsx');
const compiled = ts.transpileModule(readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
});
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = Module._nodeModulePaths(path.dirname(filename));
loaded._compile(compiled.outputText, filename);
const { default: Panel, HistoryReport } = loaded.exports;
const report={status:'incomplete',total_epochs:0,total_optimizer_updates:0,total_target_tokens:0,stages:[{stage:'all',status:'incomplete',recorded_epochs:0,expected_epochs:1,first_loss:null,last_loss:null,loss_change:null,epochs:[]}],interpretation:'Training tokens are not held-out accuracy.'};
test('incomplete training is explicit and missing losses stay N/A',()=>{const html=renderToStaticMarkup(React.createElement(HistoryReport,{report}));assert.match(html,/does not contain all configured epochs/);assert.match(html,/N\/A/);assert.doesNotMatch(html,/NaN|Infinity/)});
test('the panel selects a dataset before reading saved history',()=>{const html=renderToStaticMarkup(React.createElement(Panel));assert.match(html,/Dataset/);assert.match(html,/Reading saved training history/)});
