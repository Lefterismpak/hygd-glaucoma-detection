'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const path=require('node:path');
const fs=require('node:fs');
const {spawnSync}=require('node:child_process');
const root=path.resolve(__dirname,'..'), fixture=path.join(root,'examples','tiny');
require('../csv.js');require('../graph.js');require('../paths.js'); require('../scope.js'); require('../paircheck.js');require('../provenance.js'); require('../folds.js');
require('../audit.js');require('../replay.js');

function cli(...args) {
  const cmd=spawnSync(process.execPath,[path.join(root,'cli.cjs'),...args],{encoding:'utf8'});
  assert.equal(cmd.error,undefined);
  assert.ok(!cmd.signal);
  return cmd;
}
const file=n=>path.join(fixture,n+'.csv');
const inputs=(labelText,splitText)=>{
 const read=f=>fs.readFileSync(f,'utf8');
 return {
  labelsText:labelText??read(file('Labels')),splitText:splitText??read(file('03-grouped')),
  files:fs.readdirSync(path.join(fixture,'Images')).filter(f=>f.endsWith('.png')).map(name=>{
   const f=path.join(fixture,'Images',name);
   return {name,size:fs.statSync(f).size,read:async()=>fs.promises.readFile(f)};
  })
 };
};
for(const [n,status,exit,counts] of [
 ['01-direct','BLOCK',1,[0,1,1]],['02-excluded','BLOCK',1,[0,0,1]],['03-grouped','CLEAR',0,[0,0,0]]
])test('CLI packaged fixture '+n,async()=>{
  const cmd=cli('--root',fixture,'--split',file(n));
  assert.equal(cmd.status,exit);assert.equal(cmd.stderr,'');
  const r=JSON.parse(cmd.stdout);
  assert.equal(r.status,status);
  assert.deepEqual([r.summary.split.crossIds,r.summary.split.crossHashes,r.summary.split.crossGroups],counts);
  assert.equal(r.dataset,'OTHER');
  assert.doesNotMatch(cmd.stdout,/\.png|[a-f0-9]{64}|\/Users\/|\\Users\\/);
  const a=await HQAudit.run(inputs(null,fs.readFileSync(file(n),'utf8')));
  assert.deepEqual(a.report,r);
});
test('CLI inventory refuses to infer zero overlap',()=>{
 const cmd=cli('--root',fixture);
 assert.equal(cmd.status,3);assert.equal(JSON.parse(cmd.stdout).summary.split,null);
});
test('strict mode and release replay cannot pass on a consistent subset',()=>{
 for(const option of ['--require-hygd','--replay']){
  const cmd=cli('--root',fixture,option);
  assert.equal(cmd.status,2);assert.equal(cmd.stdout,'');assert.match(cmd.stderr,/RELEASE_MISMATCH/);
 }
});
test('CLI cannot replay on an investigator-provided split',()=>{
 const cmd=cli('--root',fixture,'--split',file('01-direct'),'--replay');
 assert.equal(cmd.status,2);assert.equal(cmd.stdout,'');assert.match(cmd.stderr,/USAGE/);
});
test('CLI cannot leak a path on error',()=>{
 const cmd=cli('--root',path.join(fixture,'SENSITIVE-SYNTHETIC-NAME'));
 assert.equal(cmd.status,2);assert.equal(cmd.stdout,'');assert.doesNotMatch(cmd.stderr,/SENSITIVE|Users|\.csv/);
});
test('CLI argument mistakes do not produce an audit',()=>{
 for(const args of [[],['--root',fixture,'--root',fixture],['--root'],['--split',file('01-direct')],['--root',fixture,'--extra'],['--root',fixture,'--require-hygd','--require-hygd']]) {
  const x=cli(...args);assert.equal(x.status,2);assert.equal(x.stdout,'');
 }
});
test('train-only, test-only and missing test are invalid for split auditing',async()=>{
 const x=inputs();for(const parts of [['train','train','train','train'],['test','test','test','excluded'],['excluded','excluded','excluded','excluded'],['train','val','excluded','train'],['val','test','excluded','test']]){
  const splitText='Image Name,Split\n'+parts.map((p,i)=>'abcd'[i]+'.png,'+p).join('\n');
  await assert.rejects(HQAudit.run({...x,splitText}),/SPLIT_PARTITIONS/);
 }
});
test('mixed labels on different files call for review, not automatic label correction',async()=>{
 const x=inputs();x.labelsText=x.labelsText.replace('c.png,Β,GON+','c.png,Β,GON-');
 const r=(await HQAudit.run(x)).report;
 assert.equal(r.status,'REVIEW');assert.equal(r.summary.conflictHashes,0);
 assert.equal(r.summary.conflictGroups,1);assert.equal(r.summary.conflictIds,1);
});
test('unsafe precision at the ends of the decimal scale is rejected',()=>{
 for (const score of ['-1e-400','10.0000000000000001','-0.01']){
  assert.throws(()=>HQCSV.labels('Image Name,Patient,Label,Quality Score\nx.png,01,GON+,'+score),/CSV_QUALITY/);
 }
});
test('inventory re-audit retains excluded rows and handles unknown source distinctly',async()=>{
 const x=inputs();const inv=await HQAudit.run({...x,splitText:null});
 await assert.rejects(HQReplay.replay(inv,x.labelsText),/REPLAY_DATA/);
 const split=fs.readFileSync(file('02-excluded'),'utf8');
 const re=inv.compare(split);
 assert.equal(re.report.status,'BLOCK');assert.equal(inv.report.status,'NO_SPLIT');
 assert.throws(()=>inv.compare('Image Name,Split\na.png,train\n'),/SPLIT_COVERAGE/);
 assert.equal(inv.compare(x.splitText).report.status,'CLEAR');
});
test('incorrect read lengths, over-limit, zero and thrown file reads cannot give a verdict',async()=>{
 for(const size of [0,1,64*1024*1024+1]){
  const a=inputs();a.files[0].size=size;
  await assert.rejects(HQAudit.run(a),/FILE_SIZE|FILE_READ/);
 }
 const b=inputs();b.files[0].read=async()=>{throw new Error('synthetic sensitive name');};
 await assert.rejects(HQAudit.run(b),e=>e.message==='FILE_READ');
});
test('a different file encoding can escape exact detection',async()=>{
 // Same one-pixel image, valid tEXt metadata added before IEND.
 const x=inputs();const b=await x.files.find(f=>f.name==='a.png').read();
 const meta=Buffer.from('Note\u0000Demo','binary');
 const payload=Buffer.concat([Buffer.from('tEXt'),meta]);let crc=0xffffffff;
 for(const v of payload){
   crc^=v; for(let j=0;j<8;j++)crc=(crc>>>1)^((crc&1)?0xedb88320:0);
 }
 const begin=Buffer.alloc(4),end=Buffer.alloc(4);
 begin.writeUInt32BE(meta.length);end.writeUInt32BE((crc^0xffffffff)>>>0);
 const changed=Buffer.concat([b.subarray(0,-12),begin,payload,end,b.subarray(-12)]);
 const second=x.files.find(f=>f.name==='b.png');
 second.read=async()=>changed;second.size=changed.length;
 x.splitText=fs.readFileSync(file('01-direct'),'utf8');
 const r=(await HQAudit.run(x)).report;
 assert.equal(r.summary.duplicateSets,0);assert.equal(r.status,'CLEAR');
});
