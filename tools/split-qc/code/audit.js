;(function () {
  'use strict';
  const VERSION = '2.0.0';
  // Non-serializable audit identities. Comparisons consume rows from one
  // run/compare family only. A matching filename list cannot bind image bytes.
  const snapshotOf = new WeakMap();
  function sameSnapshot(first, second, report) {
    if (!Array.isArray(first) || !Array.isArray(second)) return false;
    const a = snapshotOf.get(first[0]), b = snapshotOf.get(second[0]);
    return Boolean(a && b && a.family === b.family &&
      first.length === a.size && second.length === b.size &&
      (!report || (b.report === report && snapshotOf.get(report) === b)) &&
      first.every(row => snapshotOf.get(row) === a) &&
      second.every(row => snapshotOf.get(row) === b));
  }

  // Verified separately against PhysioNet v1.1.0 SHA256SUMS.txt.
  // This is a digest of sorted "<file sha256>  <basename>\n" lines, not a row-level manifest.
  const HYGD_IMAGES = '28eca4f6b2b5d43dabbc674822985e228bcc807bce42b0acda8f9dd486973fd0';
  const HYGD_LABELS = 'c2f4e6e756f6f5f9d9d900f613cf329116da9897877e480cc9782bc042d4c0f5';
  const MiB = 1024 * 1024;
  const png = [137,80,78,71,13,10,26,10];
  const citation = Object.freeze({
    database: 'Contains information from Hillel Yaffe Glaucoma Dataset v1.1.0, available under ODC Attribution License v1.0.',
    datasetURL: 'https://physionet.org/content/hillel-yaffe-glaucoma-dataset/1.1.0/',
    licenseURL: 'https://physionet.org/content/hillel-yaffe-glaucoma-dataset/view-license/1.1.0/',
    references: ['10.13026/m92s-0z95','10.1109/TBME.2025.3576688','10.1038/s44360-026-00096-z']
  });

  function fail(code) { throw new Error(code); }
  async function digest(bytes) {
    if (!globalThis.crypto?.subtle?.digest) fail('CRYPTO_MISSING');
    const data = await globalThis.crypto.subtle.digest('SHA-256', bytes);
    return Array.from(new Uint8Array(data), b => b.toString(16).padStart(2, '0')).join('');
  }

  // Signature screening only. No claims about decoding, fundus content or grading.
  function format(b) {
    if (png.every((value,i) => value === b[i])) return 'PNG';
    if (b[0] === 255 && b[1] === 216 && b[2] === 255) return 'JPEG';
    return 'OTHER';
  }

  function assignments(rows,splitText) {
    if (splitText === null) return null;
    const splits = HQCSV.splits(splitText);
    if (splits.size !== rows.length || rows.some(r => !splits.has(r.name))) fail('SPLIT_COVERAGE');
    const active = new Set(splits.values());
    active.delete('excluded');
    if (!active.has('train') || !active.has('test')) fail('SPLIT_PARTITIONS');
    return splits;
  }

  function matchFiles(rows,files) {
    if (!Array.isArray(files) || files.length !== rows.length) fail('FILE_COUNT');
    const disk = new Map();
    let total = 0;
    for (const f of files) {
      if (!f || typeof f.name !== 'string' || typeof f.read !== 'function') fail('FILE_SELECTION');
      if (disk.has(f.name)) fail('FILE_DUPLICATE');
      if (!Number.isSafeInteger(f.size) || f.size < 1 || f.size > 64*MiB) fail('FILE_SIZE');
      total += f.size;
      if (total > 8192*MiB) fail('FILE_SIZE');
      disk.set(f.name,f);
    }
    if (rows.some(r => !disk.has(r.name))) fail('FILE_SELECTION');
    return disk;
  }

  async function identity(rows, labelsText) {
    if (rows.length !== 747) return 'OTHER';
    const encoder = new TextEncoder();
    const labelDigest = await digest(encoder.encode(labelsText));
    const ordered = [...rows].sort((a,b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
    const tree = ordered.map(r => r.hash + '  ' + r.name + '\n').join('');
    return labelDigest === HYGD_LABELS && await digest(encoder.encode(tree)) === HYGD_IMAGES
      ? 'HYGD-1.1.0' : 'OTHER';
  }

  function outcome(s) {
    const reasons = [];
    const p = s.split;
    if (p?.crossIds) reasons.push('SHARED_ID');
    if (p?.crossHashes) reasons.push('SHARED_CONTENT');
    if (p?.crossGroups) reasons.push('LINKED_PARTITIONS');
    if (s.conflictHashes) reasons.push('SAME_FILE_DIFFERENT_LABELS');
    if (s.formats.OTHER) reasons.push('UNKNOWN_HEADER');
    const blocked = reasons.length > 0;
    if (!p) reasons.push('NO_ASSIGNMENTS');
    const copies = p && Object.values(p.withinCopies).some(n => n > 0);
    if (copies) reasons.push('INTERNAL_COPIES');
    if (s.conflictGroups) reasons.push('MIXED_LABEL_GROUP');
    if (s.extensionMismatches) reasons.push('CHECK_EXTENSION');
    const status = blocked ? 'BLOCK' : !p ? 'NO_SPLIT' :
      copies || s.conflictGroups ? 'REVIEW' : 'CLEAR';
    return {status, reasons};
  }

  function makeResult(rows,dataset) {
    const {summary,details} = HQGraph.analyze(rows);
    const labelsProvided = rows.every(row => row.label !== null);
    if (!labelsProvided) {
      summary.conflictHashes = summary.conflictIds = summary.conflictGroups = null;
      for (const d of details) d.conflict = null;
    }
    const joined = rows.map((row,i) => ({...row,group:details[i].group}));
    const links = HQPaths.explain(joined);
    const scopes = HQScope.analyze(joined);
    const endpoints = summary.split ? HQScope.boundaries(joined) : null;
    const report = {version:VERSION,source:'local',dataset,...outcome(summary),labelsProvided,summary,
      boundaryReview:endpoints?.summary ?? null,
      connectivity:links?.summary ?? null,scopeAnalysis:scopes?.summary ?? null,
      scope:'Exact file contents and supplied IDs only. The original inventory includes excluded rows. No subject identification, re-export detection, clinical validation or estimate of performance impact.'};
    if (dataset === 'HYGD-1.1.0') report.attribution = citation;
    const groupByName = new Map(details.map(x=>[x.name,x.group]));
    const groupCodes = new Map();
    const multiplicity = new Map();
    for (const row of rows) {
      const g = groupByName.get(row.name);
      if (!groupCodes.has(g)) groupCodes.set(g,new Set());
      groupCodes.get(g).add(row.id);
      multiplicity.set(row.hash, (multiplicity.get(row.hash)||0)+1);
    }
    // Local review aids never go to the aggregate report.
    const classes = new Map();
    const order = [...rows].sort((a,b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
    for (const r of order) {
      if (multiplicity.get(r.hash)>1 && !classes.has(r.hash)) classes.set(r.hash,'D'+String(classes.size+1).padStart(5,'0'));
    }
    const annotated = details.map((d,i)=>({...d,split:rows[i].split,
      duplicateClass:classes.get(rows[i].hash)||null,
      linked:groupCodes.get(d.group).size>1,format:rows[i].format}));
    // The public JSON is report only. Keep the optional local path and
    // provenance aids out of even an accidental JSON.stringify(result).
    const result = {report};
    Object.defineProperties(result, {
      details: {value:annotated},
      paths: {value:links?.paths ?? null},
      scopeDetails: {value:scopes?.details ?? null},
      reviewPacket: {value:arm => {
        if (!endpoints || !['direct','full'].includes(arm)) fail('SPLIT_REQUIRED');
        return {version:VERSION,arm,...HQScope.packet(joined,endpoints,arm)};
      }},
      provenance: {value:text=>HQProvenance.check(joined,text,scopes?.details)}
    });
    return result;
  }

  async function run({labelsText,splitText=null,files,onProgress}) {
    const parsed = HQCSV.labels(labelsText);
    const splits = assignments(parsed,splitText);
    const disk = matchFiles(parsed,files);
    const rows = [];
    // Sequential I/O bounds live memory to one image plus hashing buffers.
    for (const r of parsed) {
      const f = disk.get(r.name);
      let bytes;
      try { bytes = await f.read(); } catch { fail('FILE_READ'); }
      if (!(bytes instanceof Uint8Array) || bytes.byteLength !== f.size) fail('FILE_READ');
      const hash = await digest(bytes);
      rows.push({...r,hash,format:format(bytes),split:splits ? splits.get(r.name) : null});
      if (onProgress) onProgress(rows.length, parsed.length);
    }
    const dataset = await identity(rows, labelsText);
    // The local inventory fingerprint binds filenames, byte contents and
    // the exact original table. Never place it in an aggregate report.
    const inventoryFingerprint = async () => {
      const pairs = rows.map(r => [r.name,r.hash]).sort((a,b) => a[0]<b[0]?-1:a[0]>b[0]?1:0);
      return digest(new TextEncoder().encode(JSON.stringify([labelsText,pairs])));
    };
    const family = {};
    function auditSnapshot(current) {
      const result = makeResult(current,dataset);
      const token = {family,report:result.report,size:current.length};
      snapshotOf.set(result.report,token);
      Object.freeze(result.report);
      for (const row of result.details) {
        snapshotOf.set(row,token);
        Object.freeze(row);
      }
      Object.freeze(result.details);
      Object.defineProperties(result,{compare:{value:compare},inventoryFingerprint:{value:inventoryFingerprint}});
      return result;
    }
    function compare(nextSplit) {
      if (typeof nextSplit !== 'string') fail('SPLIT_REQUIRED');
      const map = assignments(rows,nextSplit);
      return auditSnapshot(rows.map(r => ({...r,split:map.get(r.name)})));
    }
    return auditSnapshot(rows);
  }

  // A weak or inconsistent ancillary source cannot overturn a stop.
  // The aggregate keeps each evidence channel as well as a single joint disposition.
  function supplement(audit, baselineText=null, referenceText=null) {
    if (!audit.report.summary.split) fail('SPLIT_REQUIRED');
    const before = baselineText === null ? null : audit.compare(baselineText);
    const diff = before && HQChanges.compare(before.details,audit.details);
    const independent = referenceText === null ? null : audit.provenance(referenceText);
    const changes = diff?.summary ?? null, reference = independent?.summary ?? null;
    const reasons = [...audit.report.reasons];
    const locked = !changes || (changes.testLocked && changes.validationLocked);
    if (changes && !changes.testLocked) reasons.push('TEST_CHANGED');
    if (changes && !changes.validationLocked) reasons.push('VALIDATION_CHANGED');
    const overlap = reference && (reference.status === 'OVERLAP' ||
      reference.confirmedGroups>0 || reference.missedGroups>0 || reference.sharedSubjects>0);
    if (overlap) reasons.push('REFERENCE_OVERLAP');
    const unresolved = reference?.status === 'INDETERMINATE';
    if (unresolved) reasons.push('REFERENCE_INDETERMINATE');
    const status = !locked || overlap || audit.report.status === 'BLOCK' ? 'BLOCK' :
      unresolved || audit.report.status === 'REVIEW' ? 'REVIEW' : 'CLEAR';
    const summary = {status,reasons,audit:audit.report,changes,reference};
    const result = {summary};
    Object.defineProperties(result,{
      before:{value:before}, changes:{value:diff?.details ?? null},
      provenance:{value:independent?.details ?? null}
    });
    return result;
  }

  globalThis.HQAudit = Object.freeze({run, supplement, sameSnapshot, VERSION, citation});
})();
