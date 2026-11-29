const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const { test } = require('node:test');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const ts = require('typescript');
const filename = path.resolve(__dirname, '../src/ConfusionExplorer.tsx');
const compiled = ts.transpileModule(readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
});
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = Module._nodeModulePaths(path.dirname(filename));
loaded._compile(compiled.outputText, filename);
const { default: Panel, ConfusionMatrix, PredictionRows } = loaded.exports;
const counts={tp:3,fp:2,tn:8,fn:1,excluded:4};
test('matrix labels identify the correct counts',()=>{
 const html=renderToStaticMarkup(React.createElement(ConfusionMatrix,{counts,selected:'fp',onSelect:()=>{}}));
 assert.match(html,/False positives: 2/);
 assert.match(html,/False negatives: 1/);
 assert.match(html,/aria-pressed="true"/);
 assert.match(html,/Excluded · 4/);
});
test('missing predictions are never shown as normal',()=>{
 const items=[{sequence_id:'a',label:1,prediction:null,outcome:'excluded',response:''}];
 const html=renderToStaticMarkup(React.createElement(PredictionRows,{items}));
 assert.match(html,/Not provided/);
 assert.match(html,/EXCLUDED/);
 assert.match(html,/No response text/);
});
test('generated response text is escaped',()=>{
 const items=[{sequence_id:'<id>',label:0,prediction:1,outcome:'fp',response:'<script>bad</script>'}];
 const html=renderToStaticMarkup(React.createElement(PredictionRows,{items}));
 assert.match(html,/&lt;id&gt;/);
 assert.match(html,/&lt;script&gt;/);
 assert.doesNotMatch(html,/<script>/);
});
test('empty filters have an explicit state',()=>{
 const html=renderToStaticMarkup(React.createElement(PredictionRows,{items:[]}));
 assert.match(html,/No predictions match/);
});
test('the explorer begins with loading and outcome controls',()=>{
 const html=renderToStaticMarkup(React.createElement(Panel,{jobId:'job-1'}));
 assert.match(html,/Loading prediction results/);
 assert.match(html,/Search predictions/);
 assert.match(html,/False negatives/);
});
