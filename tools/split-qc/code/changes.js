;(function () {
  'use strict';

  const splits = Object.freeze(['train', 'validation', 'test', 'excluded']);

  function token(value) {
    return typeof value === 'string' && value !== '' && value === value.trim() &&
      !/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u.test(value);
  }

  function index(details) {
    if (!Array.isArray(details) || !details.length || details.length > 10000) {
      throw new Error('CHANGES_INPUT');
    }
    const byName = new Map(), seen = new Set();
    for (const row of details) {
      if (!row || typeof row !== 'object') throw new Error('CHANGES_INPUT');
      const {name, group, split} = row;
      if (!token(name) || /[\\/:]/.test(name) || name.endsWith('.') || !token(group)) {
        throw new Error('CHANGES_INPUT');
      }
      if (!splits.includes(split)) throw new Error('SPLIT_REQUIRED');
      // Mirror CSV ambiguity checks, but retain exact spelling for alignment.
      const key = name.normalize('NFC').toLowerCase().toUpperCase().normalize('NFC');
      if (seen.has(key)) throw new Error('CHANGES_INVENTORY');
      seen.add(key);
      byName.set(name, {group, split});
    }
    return byName;
  }

  // Both audits must use one held inventory. Matching group codes alone cannot
  // establish that separately loaded files contain the same bytes.
  function compare(beforeDetails, afterDetails) {
    const before = index(beforeDetails), after = index(afterDetails);
    if (before.size !== after.size || !globalThis.HQAudit?.sameSnapshot(beforeDetails,afterDetails)) {
      throw new Error('CHANGES_INVENTORY');
    }
    const details = [];
    const counts = splits.map(() => splits.map(() => 0));
    let testAdded = 0, testRemoved = 0, validationAdded = 0, validationRemoved = 0;
    let newlyExcluded = 0, restored = 0;
    for (const name of [...before.keys()].sort()) {
      const {group, split: from} = before.get(name);
      const next = after.get(name);
      if (!next || next.group !== group) throw new Error('CHANGES_INVENTORY');
      const to = next.split;
      if (from === to) continue;
      details.push({name, from, to});
      counts[splits.indexOf(from)][splits.indexOf(to)]++;
      if (to === 'test') testAdded++;
      if (from === 'test') testRemoved++;
      if (to === 'validation') validationAdded++;
      if (from === 'validation') validationRemoved++;
      if (to === 'excluded') newlyExcluded++;
      if (from === 'excluded') restored++;
    }

    const transitions = [];
    for (const [i, from] of splits.entries()) {
      for (const [j, to] of splits.entries()) {
        const count = counts[i][j];
        if (count) transitions.push({from, to, count});
      }
    }
    const summary = {
      testLocked: testAdded === 0 && testRemoved === 0,
      validationLocked: validationAdded === 0 && validationRemoved === 0,
      changed: details.length, testAdded, testRemoved, validationAdded, validationRemoved,
      newlyExcluded, restored, transitions
    };
    return {summary, details};
  }

  // Local only. UTF-8 compact JSON of [name, split] pairs including exclusions,
  // ordered by raw UTF-16 filename code units. No normalization or final LF.
  async function fingerprint(details) {
    const rows = index(details);
    const vector = [...rows.keys()].sort().map(name => [name, rows.get(name).split]);
    if (!globalThis.crypto?.subtle?.digest) throw new Error('CRYPTO_MISSING');
    try {
      const bytes = new TextEncoder().encode(JSON.stringify(vector));
      const digest = await globalThis.crypto.subtle.digest('SHA-256', bytes);
      return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
    } catch {
      throw new Error('CRYPTO_FAILED');
    }
  }

  // Save privately at the time of the original review. This compares
  // content consistency across sessions, not authorship or chronology.
  async function makeLock(audit) {
    if(!audit?.report?.summary?.split) throw new Error('SPLIT_REQUIRED');
    return {schema:'split-qc-baseline-v1',version:audit.report.version,
      inventory:await audit.inventoryFingerprint(),assignments:await fingerprint(audit.details)};
  }

  async function verifyLock(original, text) {
    if (typeof text!=='string' || text.length>4096) throw new Error('LOCK_INVALID');
    let lock;
    try {lock=JSON.parse(text);} catch {throw new Error('LOCK_INVALID');}
    const expected=await makeLock(original);
    if (!lock || lock.schema!==expected.schema || lock.version!==expected.version ||
        Object.keys(lock).length!==4 || ![lock.inventory,lock.assignments].every(
          value=>typeof value==='string' && /^[a-f0-9]{64}$/.test(value))) throw new Error('LOCK_INVALID');
    if (lock.inventory!==expected.inventory) throw new Error('LOCK_INVENTORY');
    if (lock.assignments!==expected.assignments) throw new Error('LOCK_ASSIGNMENTS');
    return true;
  }
  globalThis.HQChanges = Object.freeze({compare, fingerprint,makeLock,verifyLock});
})();
