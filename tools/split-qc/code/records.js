;(function () {
  'use strict';
  const arms = ['usual','direct','full'];
  const reasons = ['no_issue','shared_id','same_file','linked_group','unresolved_source','label_conflict','other'];
  const validTime = value => typeof value==='string' && Number.isFinite(Date.parse(value)) &&
    new Date(value).toISOString()===value;
  const count = v => v === null || (Number.isSafeInteger(v) && v>=0 && v<=10000);
  const caseKey = value => typeof value === 'string' && /^C[0-9]{4,8}$/.test(value);
  function check(ok) { if (!ok) throw new Error('LOG_INVALID'); }

  // Coordinator-only import. Never infer the assigned reference from a
  // structural warning, a missing reviewer, or the majority of decisions.
  function evaluate(texts, referenceText) {
    check(Array.isArray(texts) && texts.length>0 && texts.length<=3000);
    const [header,...refs] = HQCSV.records(referenceText);
    check(header.length===2 && header[0]==='Case' && header[1]==='Reference');
    const groups = new Map();
    for (const row of refs) {
      check(row.length===2 && caseKey(row[0]) && !groups.has(row[0]) &&
        ['accept','reject','unknown'].includes(row[1]));
      groups.set(row[0],{reference:row[1],operators:new Set(),records:new Map()});
    }
    if (texts.length!==3*groups.size) throw new Error('LOG_INCOMPLETE');
    for (const text of texts) {
      check(typeof text==='string' && text.length<=4096);
      let r;
      try { r=JSON.parse(text); } catch {throw new Error('LOG_INVALID');}
      check(r && typeof r==='object' && !Array.isArray(r) &&
        r.schema==='split-qc-review-v1' && r.version===HQAudit.VERSION &&
        caseKey(r.caseCode) && groups.has(r.caseCode) &&
        typeof r.reviewerCode==='string' && /^R[0-9]{4,8}$/.test(r.reviewerCode) &&
        arms.includes(r.arm) && reasons.includes(r.reason) && ['accept','reject','pending'].includes(r.decision) &&
        typeof r.elapsedSeconds==='number' && Number.isFinite(r.elapsedSeconds) && r.elapsedSeconds>=0 &&
        r.elapsedSeconds<1e10 && Number(r.elapsedSeconds.toFixed(3))===r.elapsedSeconds &&
        validTime(r.startedAt) && validTime(r.decidedAt) && r.startedAt<=r.decidedAt &&
        count(r.reviewedImages) && count(r.unnecessaryImages) &&
        (r.unnecessaryImages===null || (r.reviewedImages!==null && r.unnecessaryImages<=r.reviewedImages)));
      // Timestamp drift can reflect clock changes, interruption or bad input.
      // Refuse to summarise incoherent timings until the coordinator checks them.
      const clockSeconds=(Date.parse(r.decidedAt)-Date.parse(r.startedAt))/1000;
      if(Math.abs(clockSeconds-r.elapsedSeconds)>Math.max(1,clockSeconds*0.01))throw new Error('LOG_TIME');
      const group = groups.get(r.caseCode);
      if (group.records.has(r.arm) || group.operators.has(r.reviewerCode)) throw new Error('LOG_REPEAT');
      group.operators.add(r.reviewerCode);
      group.records.set(r.arm,r);
    }
    const decisions = ['Case,Reference,Usual,Direct,Full'], times = ['Case,Usual,Direct,Full'];
    const burden = Object.fromEntries(arms.map(arm=>[arm,{
      reviewedCases:0,reviewedImages:0,unnecessaryCases:0,unnecessaryImages:0
    }]));
    for (const [key,group] of groups) {
      if (group.records.size!==3) throw new Error('LOG_INCOMPLETE');
      const records = arms.map(a=>group.records.get(a));
      decisions.push([key,group.reference,...records.map(r=>r.decision)].join(','));
      times.push([key,...records.map(r=>r.elapsedSeconds)].join(','));
      for (const r of records) {
        const b=burden[r.arm];
        if (r.reviewedImages!==null) {b.reviewedCases++;b.reviewedImages+=r.reviewedImages;}
        if (r.unnecessaryImages!==null) {b.unnecessaryCases++;b.unnecessaryImages+=r.unnecessaryImages;}
      }
    }
    // No names, codes, timestamps, case-level decisions or derived CSVs in this return value.
    return {...HQPaired.evaluate(decisions.join('\n'),times.join('\n')),burden};
  }
  globalThis.HQRecords=Object.freeze({evaluate});
})();
