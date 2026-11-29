const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const path = require('node:path');
const Module = require('node:module');
const { test } = require('node:test');
const React = require('react');
const { renderToStaticMarkup } = require('react-dom/server');
const ts = require('typescript');
require.extensions['.tsx'] = (target, file) => {
  const output = ts.transpileModule(readFileSync(file, 'utf8'), {
    compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
  });
  target._compile(output.outputText, file);
};
const filename = path.resolve(__dirname, '../src/EvaluationJobs.tsx');
const compiled = ts.transpileModule(readFileSync(filename, 'utf8'), {
  compilerOptions: { jsx: ts.JsxEmit.ReactJSX, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
});
const loaded = new Module(filename, module);
loaded.filename = filename;
loaded.paths = Module._nodeModulePaths(path.dirname(filename));
loaded._compile(compiled.outputText, filename);
const { default: Panel, JobDetails } = loaded.exports;
const job = {
 id:'job-1',dataset:'Liberty',device:'cpu',status:'queued',created:1,finished:null,
 processed:0,total:null,sample_limit:20,batch_size:1,metrics:null,error:null,
};
const render=value=>renderToStaticMarkup(React.createElement(JobDetails,{job:value}));
test('queued jobs show an indeterminate progress indicator',()=>{
 const html=render(job);
 assert.match(html,/Waiting for the model worker/);
 assert.match(html,/Evaluation progress/);
 assert.doesNotMatch(html,/value="0"/);
});
test('running jobs display processed batches',()=>{
 const html=render({...job,status:'running',processed:4,total:10});
 assert.match(html,/value="4"/);
 assert.match(html,/max="10"/);
});
test('completed metrics are displayed only after success',()=>{
 const html=render({...job,status:'completed',metrics:{samples:20,accuracy:0.85}});
 assert.match(html,/85.0%/);
 assert.match(html,/>20</);
 assert.doesNotMatch(html,/Evaluation progress/);
});
test('failed job errors are escaped and do not show metrics',()=>{
 const html=render({...job,status:'failed',error:'<script>bad</script>',metrics:{accuracy:1}});
 assert.match(html,/&lt;script&gt;/);
 assert.doesNotMatch(html,/<script>/);
 assert.doesNotMatch(html,/100.0%/);
});
test('the initial panel does not start a model',()=>{
 const html=renderToStaticMarkup(React.createElement(Panel));
 assert.match(html,/Start checkpoint evaluation/);
 assert.match(html,/Sequence limit/);
 assert.match(html,/Loading evaluation jobs/);
});


test('completed jobs expose the three allowed downloads',()=>{
 const html=render({...job,status:'completed',metrics:{samples:1,accuracy:1}});
 for(const filename of ['predictions.csv','metrics.json','run.json'])assert.ok(html.includes('/artifacts/'+filename));
});
test('cancelled jobs explain that model execution did not start',()=>{
 const html=render({...job,status:'cancelled'});
 assert.match(html,/Cancelled before checkpoint execution started/);
 assert.doesNotMatch(html,/Evaluation progress/);
 assert.doesNotMatch(html,/Download predictions/);
});
