'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
for(const f of ['csv','graph','paths','scope','provenance','changes','folds','paircheck','paired','records','scenarios','audit'])require('../'+f+'.js');
const tiny=path.join(__dirname,'..','examples','tiny');
const load=file=>fs.readFileSync(path.join(tiny,file),'utf8');
const read=async()=>HQAudit.run({
  labelsText:load('Labels.csv'),splitText:load('02-excluded.csv'),
  files:['a.png','b.png','c.png','d.png'].map(name=>{
    const f=path.join(tiny,'Images',name);
    return {name,size:fs.statSync(f).size,read:()=>fs.readFileSync(f)};
  })
});
const roles={T:'train',X:'test',E:'excluded',V:'validation'};
const csv=s=>'Image Name,Split\n'+[...s].map((c,i)=>i+'.png,'+roles[c]).join('\n');
function bare(s,n=0) {
  const keys=[...s].map((_,i)=>i+'.png');
  return HQAudit.run({labelsText:'Image Name,Patient\n'+keys.map((k,i)=>k+',K'+i).join('\n'),splitText:csv(s),
    files:keys.map((name,i)=>({name,size:9,read:()=>Uint8Array.of(137,80,78,71,13,10,26,10,n+i)}))});
}

test('do not read a conflict elsewhere as evidence against an observed active overlap',async()=>{
  const audit=await bare('TXEE');
  const ref='Image Name,Subject,Capture\n0.png,S,A\n1.png,S,B\n2.png,X,C\n3.png,Y,C';
  const joint=HQAudit.supplement(audit,null,ref).summary;
  assert.equal(joint.audit.status,'CLEAR');
  assert.equal(joint.reference.status,'INDETERMINATE');
  assert.equal(joint.status,'BLOCK');
  assert.deepEqual(joint.reasons,['REFERENCE_OVERLAP','REFERENCE_INDETERMINATE']);
  assert.equal(joint.reference.trainingReview.tiers[2].observedMisses,1);
});
test('a missing validation reference does not invalidate the fully observed train/test pair',async()=>{
  const audit=await bare('TVX');
  const ref='Image Name,Subject,Capture\n0.png,A,A\n1.png,,B\n2.png,C,C';
  const result=HQAudit.supplement(audit,null,ref).summary;
  assert.equal(result.status,'REVIEW');
  assert.deepEqual(result.reference.pairs.map(p=>[p.missingSubjects,p.status]),
    [[1,'INDETERMINATE'],[0,'NO_OVERLAP_FOUND'],[1,'INDETERMINATE']]);
});
test('one excluded bridge, four independent source accounts, no automatic overrides',async()=>{
  const audit=await read();
  assert.equal(audit.paths.length,1);
  assert.deepEqual(audit.paths[0].steps.map(x=>x.via),[null,'file','id']);
  assert.deepEqual(audit.report.boundaryReview,[{a:'train',b:'test',directRows:2,fullRows:2}]);
  for(const item of HQScenarios.list()){
    const s=HQAudit.supplement(audit,null,item.referenceText).summary;
    assert.equal(s.status,'BLOCK');
    assert.equal(s.reference.status,item.expected);
    assert.equal(s.reference.observedOverlapOutsideGroups,item.key==='outside');
    const t=s.reference.trainingReview;
    assert.equal(t.tiers[0].observedMisses,['outside','shared'].includes(item.key)?1:0);
    assert.equal(t.tiers[2].unresolved,item.key==='unknown'?1:0);
    assert.equal(t.tiers[2].withoutMatch,item.key==='misfiled'?1:0);
    assert.doesNotMatch(JSON.stringify(s),/a\.png|b\.png|[a-f0-9]{64}/);
  }
  assert.deepEqual(Object.keys(audit),['report']);
  assert.throws(()=>audit.reviewPacket('other'));
});
test('original two-hop bridge has no direct packet and is independently classifiable',async()=>{
  const input={labelsText:'Image Name,Patient\n0.png,X\n1.png,Y\n2.png,Y\n3.png,Z\n4.png,Z',
    files:[0,0,1,1,2].map((h,i)=>({name:i+'.png',size:4,read:()=>Uint8Array.of(255,216,255,h)})),splitText:csv('TEEEX')};
  const a=await HQAudit.run(input);
  assert.equal(a.reviewPacket('direct').boundaries[0].records.length,0);
  assert.equal(a.reviewPacket('full').boundaries[0].records.length,2);
  assert.equal(a.report.connectivity.viaExcludedGroups,1);
  const reference='Image Name,Subject,Capture\n0.png,A,Q\n1.png,A,Q\n2.png,B,W\n3.png,B,W\n4.png,A,Z';
  const m=a.provenance(reference).summary.trainingReview;
  assert.deepEqual(m.extra,{supported:1,unresolved:0,withoutMatch:0});
  assert.deepEqual(m.tiers.map(t=>t.capturesLost),[0,0,1]);
  assert.equal(a.provenance(reference.replace('4.png,A,Z','4.png,A,')).summary.trainingReview.tiers[0].capturesLost,null);
});
test('complementary labels or identical names cannot link separately loaded inventories',async()=>{
  const a=await bare('TX'), b=await bare('XT',5);
  assert.notEqual(await a.inventoryFingerprint(),await b.inventoryFingerprint());
  assert.throws(()=>HQFolds.check([a,b]));
  assert.throws(()=>HQChanges.compare(a.details,b.details));
  const ok=a.compare(csv('XT'));
  assert.equal(await a.inventoryFingerprint(),await ok.inventoryFingerprint());
  const s=HQFolds.check([a,ok]).summary;
  assert.equal(s.status,'CLEAR');assert.equal(s.labelsProvided,false);
  assert.equal(a.report.summary.conflictGroups,null);
  assert.throws(()=>HQFolds.check([a,{report:{status:'CLEAR'},details:ok.details}]));
  assert.throws(()=>HQFolds.check([a,{report:a.report,details:ok.details}]));
});
test('seconds differences use complete pairs, not differences of marginal medians',()=>{
  const s=HQPaired.evaluate('Case,Reference,Usual,Direct,Full\nA,accept,accept,accept,accept\nB,reject,reject,reject,reject\nC,unknown,reject,reject,accept',
    'Case,Usual,Direct,Full\nA,4,0,10\nB,,100,110\nC,1,200,101');
  assert.equal(s.fullVsDirect.medianSecondsDifference,10);
  assert.equal(s.fullVsUsual.medianSecondsDifference,53);
  assert.equal(s.fullVsUsual.timedPairs,2);
});
const records=['usual','direct','full'].map((arm,i)=>({
  schema:'split-qc-review-v1',version:'2.0.0',caseCode:'C0077',reviewerCode:'R000'+i,arm,
  decision:i===2?'reject':'accept',reason:i===2?'linked_group':'no_issue',elapsedSeconds:i+0.125,
  startedAt:'2026-01-11T00:00:00.000Z',decidedAt:'2026-01-11T00:00:0'+i+'.125Z',
  reviewedImages:i?8:null,unnecessaryImages:i?0:null
}));
const refs='Case,Reference\nC0077,reject';
const logged=(rows,ref=refs)=>HQRecords.evaluate(rows.map(r=>JSON.stringify(r)),ref);
test('three separate operator logs result in one de-identified paired observation',()=>{
  const s=logged(records.toReversed());
  assert.equal(s.fullVsDirect.gains,1);assert.equal(s.fullVsDirect.medianSecondsDifference,1);
  assert.equal(s.burden.full.unnecessaryCases,1);
  assert.equal(s.burden.usual.reviewedCases,0);
  assert.doesNotMatch(JSON.stringify(s),/R000|C0077|2026-/);
  assert.equal(logged(records,refs.replace('reject','unknown')).fullVsDirect.delta,null);
});
test('operator logs reject duplicate roles, operator reuse, partial or malformed submissions',()=>{
  for(const replacement of [{arm:'full'},{reviewerCode:'R0001'},{unnecessaryImages:3},{caseCode:'other'},
    {elapsedSeconds:-1},{decision:'maybe'},{reason:'other text'},{version:'1.0.0'},{startedAt:'invalid'}]){
    assert.throws(()=>logged([{...records[0],...replacement},...records.slice(1)]),/LOG_/);
  }
  assert.throws(()=>logged([{...records[0],elapsedSeconds:7200},...records.slice(1)]),/LOG_TIME/);
  assert.throws(()=>logged(records.slice(1)),/LOG_INCOMPLETE/);
  assert.throws(()=>logged(records,refs+'\nC0077,reject'),/LOG_INVALID/);
  assert.throws(()=>HQRecords.evaluate(['{}','{}','bad'],refs),/LOG_INVALID/);
});

test('the cross-session lock identifies an inventory change separately from a changed assignment', async()=>{
  const a=await bare('TXVE'), b=await bare('TXVE',4);
  const text=JSON.stringify(await HQChanges.makeLock(a));
  assert.equal(await HQChanges.verifyLock(await bare('TXVE'),text),true);
  assert.doesNotMatch(text,/png|K[0-9]/);
  await assert.rejects(HQChanges.verifyLock(a.compare(csv('XTVE')),text),/LOCK_ASSIGNMENTS/);
  await assert.rejects(HQChanges.verifyLock(b,text),/LOCK_INVENTORY/);
  await assert.rejects(HQChanges.verifyLock(a,'{'),/LOCK_INVALID/);
  await assert.rejects(HQChanges.verifyLock(a,text.replace('2.0.0','1.0.0')),/LOCK_INVALID/);
});
test('private operator packets distinguish different links even when every row is flagged',async()=>{
  async function run(ids) {
    return HQAudit.run({labelsText:'Image Name,Patient\n'+[...ids].map((id,i)=>i+'.png,'+id).join('\n'),
      files:[0,1,2,3].map(i=>({name:i+'.png',size:4,read:()=>Uint8Array.of(255,216,255,i)})),splitText:csv('TTXX')});
  }
  const a=await run('ABAB'), b=await run('ABBA');
  const ref='Image Name,Subject,Capture\n0.png,A,C1\n1.png,B,C2\n2.png,A,C3\n3.png,B,C4';
  const [yes,no]=[a,b].map(x=>x.provenance(ref).summary);
  assert.equal(yes.trainingReview.tiers[1].supported,2);
  assert.equal(no.trainingReview.tiers[1].supported,2);
  assert.equal(yes.pairReview[0].tiers[1].matchedPairs,2);
  assert.equal(no.pairReview[0].tiers[1].matchedPairs,0);
  assert.equal(no.pairReview[0].tiers[1].missedPairs,2);
  for(const arm of ['full','direct']){
    const records=x=>x.reviewPacket(arm).boundaries[0].records;
    assert.deepEqual(records(a).map(r=>r.name),records(b).map(r=>r.name));
    assert.notDeepEqual(records(a).map(r=>r.unit),records(b).map(r=>r.unit));
  }
});
