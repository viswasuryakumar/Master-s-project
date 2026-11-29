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
const filename = path.resolve(__dirname, '../src/ThresholdAnalysis.tsx');
const compiled = ts.transpileModule(readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
});
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = Module._nodeModulePaths(path.dirname(filename));
loaded._compile(compiled.outputText, filename);
const { default: Panel, ThresholdResults } = loaded.exports;
const report={coverage:{total:2,with_scores:1,evaluated:1,missing_scores:1,unlabeled_scored:0},interpretation:'Supplied scores only.',curve:[{threshold:0.5,metrics:{precision:null,recall:0,f1:0,accuracy:0},confusion:{tp:0,fp:0,tn:0,fn:1}}]};
test('threshold results distinguish undefined metrics and missing scores',()=>{const html=renderToStaticMarkup(React.createElement(ThresholdResults,{report}));assert.match(html,/N\/A/);assert.match(html,/1 missing scores/);assert.doesNotMatch(html,/NaN|Infinity/)});
test('analysis is disabled until scores are mapped',()=>{const html=renderToStaticMarkup(React.createElement(Panel,{csvText:'data',columns:{score:'',label:'label'},name:'report'}));assert.match(html,/disabled=""/);assert.match(html,/scores are not generated/)});
