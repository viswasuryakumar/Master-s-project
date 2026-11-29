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
const filename = path.resolve(__dirname, '../src/RunComparison.tsx');
const compiled = ts.transpileModule(readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
});
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = Module._nodeModulePaths(path.dirname(filename));
loaded._compile(compiled.outputText, filename);
const { default: Panel, ComparisonReport } = loaded.exports;
const report={left_job:'a',right_job:'b',dataset:'HDFS',coverage:{evaluated_pairs:1,shared_ids:1,left_only:0,right_only:0,conflicting_labels:0,missing_labels:0,missing_predictions:0},left:{metrics:{accuracy:0}},right:{metrics:{accuracy:1}},metric_deltas_right_minus_left:{accuracy:1},paired_outcomes:{both_correct:0,both_wrong:0,left_only_correct:0,right_only_correct:1,disagreements:1},examples:{disagreements:[{sequence_id:'<id>',label:1,left_prediction:0,right_prediction:1}]},interpretation:'Match the same input sequences.'};
test('paired report shows deltas and escaped identifiers',()=>{const html=renderToStaticMarkup(React.createElement(ComparisonReport,{report}));assert.match(html,/\+100.0 pp/);assert.match(html,/&lt;id&gt;/);assert.match(html,/Only right correct: 1/)});
test('paired controls require an explicit input alignment confirmation',()=>{const html=renderToStaticMarkup(React.createElement(Panel));assert.match(html,/same input sequences and identifier mapping/);assert.match(html,/disabled=""/)});
