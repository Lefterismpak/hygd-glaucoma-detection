'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');
const crypto=require('node:crypto');
const {spawnSync}=require('node:child_process');
const root=path.resolve(__dirname,'..');
const read=f=>fs.readFileSync(path.join(root,f),'utf8');

test('offline build matches checked-in file, enforces the script digest and refuses clobber',t=>{
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'split-qc-'));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  const output=path.join(dir,'built.html');
  const run=()=>spawnSync(process.execPath,[path.join(root,'build.cjs'),output],{encoding:'utf8'});
  const first=run();
  assert.equal(first.status,0,first.stderr);
  const html=fs.readFileSync(output,'utf8');
  assert.equal(html,read('../HYGD-Split-QC.html').replaceAll('\r\n','\n'));
  const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  assert.equal(scripts.length,1);
  const digest=crypto.createHash('sha256').update(scripts[0][1]).digest('base64');
  assert.ok(html.includes("script-src 'sha256-"+digest+"'"));
  assert.ok(html.includes("connect-src 'none'"));
  assert.doesNotMatch(html,/<script[^>]+src=|\b(?:localStorage|sessionStorage|XMLHttpRequest|sendBeacon|indexedDB)\b/);
  assert.notEqual(run().status,0);
  assert.equal(fs.readFileSync(output,'utf8'),html);
});

test('synthetic reference templates agree with the demo, including blanks',()=>{
  require('../scenarios.js');
  const rows=HQScenarios.list();
  assert.equal(rows.length,4);
  for(const s of rows){
    assert.equal(s.referenceText.replaceAll('\r\n','\n'),read('examples/tiny/reference-'+s.key+'.csv').replaceAll('\r\n','\n'));
  }
});

test('saved evidence discloses dependence and the joint fold check',()=>{
  const e=JSON.parse(read('evidence.json'));
  assert.equal(e.source,'saved-replay');
  assert.equal(e.version,'2.0.0');
  assert.equal(e.sensitivity.contentAllocations,4);
  assert.equal(e.sensitivity.oneDirect+e.sensitivity.bothDirect,e.sensitivity.cases);
  assert.equal(e.sensitivity.changedGate,0);
  assert.equal(e.jointFolds.status,'CLEAR');
  assert.equal(e.jointFolds.perFold.reduce((a,f)=>a+f.testFiles,0),e.inventory.uniqueHashes);
  assert.equal(e.jointFolds.perFold.reduce((a,f)=>a+f.testGroups,0),e.inventory.groups);
  assert.deepEqual(e.scopeAnalysis.tiers.map(t=>t.files),[2,5,14]);
  assert.doesNotMatch(JSON.stringify(e),/\.(?:jpg|jpeg|png)\b|[0-9a-f]{64}/i);
});
