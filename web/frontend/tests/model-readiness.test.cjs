const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const { test } = require('node:test');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const ts = require('typescript');
const filename = path.resolve(__dirname, '../src/ModelReadiness.tsx');
const compiled = ts.transpileModule(readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
});
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = Module._nodeModulePaths(path.dirname(filename));
loaded._compile(compiled.outputText, filename);
const { default: Panel, ReadinessDetails } = loaded.exports;
const report = {
 dataset: 'Liberty', selected_device: 'cpu', status: 'files_ready', model_loaded: false,
 devices: {torch_installed:true,cpu:true,cuda:false,mps:false,error:null},
 bases: {bert:{status:'files_present',missing:[],issues:[],hidden_size:768,weight_files:['weights']}},
 checkpoint:{status:'structurally_valid',issues:[],projector:{present:true,contents_inspected:false}},
 limitations:['Device execution remains unverified.'],
};
test('ready files are not presented as successful inference', () => {
 const html=renderToStaticMarkup(React.createElement(ReadinessDetails,{report}));
 assert.match(html,/Files ready for a model-load check/);
 assert.match(html,/MODEL LOADED/);
 assert.match(html,/No/);
 assert.match(html,/do not run inference/);
});
test('missing assets are shown without hiding checkpoint findings', () => {
 const value={...report,status:'missing_or_invalid_base_files',bases:{bert:{status:'missing',missing:['vocab.txt'],issues:[],hidden_size:null,weight_files:[]}},checkpoint:{...report.checkpoint,issues:['Adapter configuration missing']}};
 const html=renderToStaticMarkup(React.createElement(ReadinessDetails,{report:value}));
 assert.match(html,/vocab.txt/);
 assert.match(html,/Adapter configuration missing/);
 assert.match(html,/Unknown/);
});
test('runtime initialization errors are visible', () => {
 const value={...report,devices:{...report.devices,torch_installed:false,error:'Runtime failed'}};
 const html=renderToStaticMarkup(React.createElement(ReadinessDetails,{report:value}));
 assert.match(html,/Runtime failed/);
 assert.match(html,/not available in this server environment/);
});
test('device and dataset selectors render', () => {
 const html=renderToStaticMarkup(React.createElement(Panel));
 assert.match(html,/Dataset checkpoint/);
 assert.match(html,/Execution device/);
 assert.match(html,/Refresh readiness/);
});
