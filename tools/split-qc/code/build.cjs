'use strict';
// Rebuild a self-contained HTML file. Node 22+, no package installation.
const fs=require('node:fs');
const path=require('node:path');
const crypto=require('node:crypto');
const read=f=>fs.readFileSync(path.join(__dirname,f),'utf8').replace(/\r\n/g,'\n');
const data=JSON.parse(read('evidence.json'));
if(data.source!=='saved-replay'||data.dataset!=='HYGD-1.1.0'||data.version!=='2.0.0')throw new Error('Unrecognised example');
const script=['csv.js','graph.js','paths.js','scope.js','changes.js','folds.js','paircheck.js','provenance.js',
  'paired.js','records.js','audit.js','scenarios.js','casebook.js','replay.js','panels.js','controller.js'].map(read).join('\n')
  .replace('__EVIDENCE__',()=>JSON.stringify(data).replace(/</g,'\\u003c'));
if(/<\/script/i.test(script))throw new Error('Unexpected closing script tag');
const hash='sha256-'+crypto.createHash('sha256').update(script,'utf8').digest('base64');
const html=read('shell.html').replace('__HASH__',hash).replace('__STYLE__',()=>read('screen.css')).replace('__CODE__',()=>script);
if(/__(?:EVIDENCE|HASH|CODE|STYLE)__/.test(html)) throw new Error('Build incomplete');
const target=process.argv[2]||'HYGD Split QC.html';
fs.writeFileSync(target,html,{encoding:'utf8',mode:0o600,flag:'wx'});
console.log('Saved standalone offline app. SHA-256 '+crypto.createHash('sha256').update(html,'utf8').digest('hex'));
