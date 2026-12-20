;(function () {
  'use strict';

  const PARTITIONS = ['train', 'validation', 'test'];
  const CODE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
  function fail(code) { throw new Error(code); }

  // Exact full-inventory join. Empty fields mean unknown, never a shared key.
  // Pseudonyms remain opaque and case-sensitive, including leading zeroes.
  function readReference(rows, text) {
    if (!Array.isArray(rows) || !rows.length) fail('REFERENCE_INPUT');
    const [header, ...records] = HQCSV.records(text);
    if (header.length !== 3 || header[0] !== 'Image Name' ||
        header[1] !== 'Subject' || header[2] !== 'Capture') fail('REFERENCE_HEADER');
    if (records.length !== rows.length) fail('REFERENCE_COVERAGE');

    const byName = new Map(), owners = new Map(), conflicts = new Set();
    for (const fields of records) {
      if (fields.length !== 3) fail('REFERENCE_BAD');
      const [name, subject, capture] = fields;
      if ((subject && !CODE.test(subject)) || (capture && !CODE.test(capture))) {
        fail('REFERENCE_CODE');
      }
      if (byName.has(name)) fail('REFERENCE_DUPLICATE');
      byName.set(name, {subject, capture});
      // A capture with multiple known subjects invalidates the reference even
      // when the inconsistency is discovered on an excluded record.
      if (subject && capture) {
        if (owners.has(capture) && owners.get(capture) !== subject) conflicts.add(capture);
        owners.set(capture, subject);
      }
    }

    const active = [], partitions = new Set();
    let missingSubjects = 0, missingCaptures = 0, excludedMissingSubjects = 0, excludedMissingCaptures = 0;
    for (const row of rows) {
      if (!row || typeof row.group !== 'string' || !row.group) fail('REFERENCE_INPUT');
      const ref = byName.get(row.name);
      if (!ref) fail('REFERENCE_COVERAGE');
      byName.delete(row.name);
      if (row.split === 'excluded') {
        if (!ref.subject) excludedMissingSubjects++;
        if (!ref.capture) excludedMissingCaptures++;
        continue;
      }
      if (!PARTITIONS.includes(row.split)) fail('SPLIT_REQUIRED');
      partitions.add(row.split);
      if (!ref.subject) missingSubjects++;
      if (!ref.capture) missingCaptures++;
      active.push({name: row.name, group: row.group, split: row.split, ...ref});
    }
    if (!partitions.has('train') || !partitions.has('test')) fail('SPLIT_PARTITIONS');
    return {active, partitions, conflicts, missingSubjects, missingCaptures,
      excludedMissingSubjects, excludedMissingCaptures};
  }

  function spans(mask) { return (mask & (mask - 1)) !== 0; }

  // Index a code by the active partitions it occupies in each original group.
  function record(index, code, group, bit) {
    if (!code) return;
    if (!index.has(code)) index.set(code, {mask: 0, groups: new Map()});
    const item = index.get(code);
    item.mask |= bit;
    item.groups.set(group, (item.groups.get(group) || 0) | bit);
  }

  // Counts describe distinct observed keys. A conflicted capture may be
  // shared descriptively but cannot establish a confirmed or missed link.
  function mark(index, groups, conflicts) {
    let shared = 0;
    for (const [code, item] of index) {
      if (!spans(item.mask)) continue;
      shared++;
      if (conflicts?.has(code)) continue;
      for (const [group, mask] of item.groups) {
        const state = groups.get(group);
        if (spans(mask)) state.confirmed = true;
        // A key spanning multiple partitions AND groups gives each such
        // group a cross-partition counterpart in a different group. Count
        // both ends, even if a group also has an internal witness.
        if (item.groups.size > 1) state.missed = true;
      }
    }
    return shared;
  }

  function inspect(active, conflicts, withDetails) {
    const groups = new Map(), subjects = new Map(), captures = new Map();
    for (const {group, split, subject, capture} of active) {
      const bit = 1 << PARTITIONS.indexOf(split);
      if (!groups.has(group)) groups.set(group, {
        mask: 0, confirmed: false, missed: false, conflict: false,
        missingSubjects: 0, missingCaptures: 0
      });
      const state = groups.get(group);
      state.mask |= bit;
      if (!subject) state.missingSubjects++;
      if (!capture) state.missingCaptures++;
      if (conflicts.has(capture)) state.conflict = true;
      record(subjects, subject, group, bit);
      record(captures, capture, group, bit);
    }

    const counts = {
      sharedSubjects: mark(subjects, groups),
      sharedCaptures: mark(captures, groups, conflicts),
      confirmedGroups: 0, unconfirmedGroups: 0, indeterminateGroups: 0, missedGroups: 0
    };
    const details = [];
    for (const [group, state] of groups) {
      const {mask, confirmed, missed, conflict, missingSubjects, missingCaptures} = state;
      if (missed) counts.missedGroups++;
      let classification = null;
      if (spans(mask)) {
        if (confirmed) {
          counts.confirmedGroups++;
          classification = 'CONFIRMED';
        } else if (conflict || missingSubjects || missingCaptures) {
          counts.indeterminateGroups++;
          classification = 'INDETERMINATE';
        } else {
          counts.unconfirmedGroups++;
          classification = 'UNCONFIRMED';
        }
      }
      if (withDetails) details.push({group, classification, missed, missingSubjects, missingCaptures, conflict});
    }
    return {counts, details};
  }

  // Records touched by each TRAINING-ONLY rule. A row is supported if an
  // active test row shares a subject or an unconflicted capture. Incomplete
  // evidence never counts as a negative. This is coverage of rows, not
  // matching-pair sensitivity or a recommendation to exclude a record.
  function effects(active, conflicts, flags) {
    const floor = new Map(flags.map(r=>[r.name,r.rule]));
    const test = active.filter(r=>r.split === 'test');
    const subjects = new Set(test.map(r=>r.subject).filter(Boolean));
    const captures = new Set(test.map(r=>r.capture).filter(x=>x && !conflicts.has(x)));
    const incomplete = r => !r.subject || !r.capture || conflicts.has(r.capture);
    const testIncomplete = test.some(incomplete);
    const training = active.filter(r=>r.split === 'train');
    const rules = ['file','direct','full'];
    const assess = r => subjects.has(r.subject) || captures.has(r.capture) ? 'supported' :
      testIncomplete || incomplete(r) ? 'unresolved' : 'withoutMatch';
    const coverage = rows=> {
      const out = {supported:0,withoutMatch:0,unresolved:0};
      for (const row of rows) out[assess(row)]++;
      return out;
    };
    const total = coverage(training);
    const captureComplete = active.every(r=>r.capture && !conflicts.has(r.capture));
    const base = new Set(active.map(r=>r.capture));
    const tiers = rules.map((rule,i)=>{
      const flagged = training.filter(r=>floor.has(r.name) && rules.indexOf(floor.get(r.name)) <= i);
      const measured = coverage(flagged);
      const remove = new Set(flagged.map(r=>r.name));
      const remaining = new Set(active.filter(r=>!remove.has(r.name)).map(r=>r.capture));
      return {rule,...measured,observedMisses:total.supported-measured.supported,
        capturesLost:captureComplete ? base.size-remaining.size : null};
    });
    const extra = coverage(training.filter(r=>floor.get(r.name) === 'full'));
    return {total,tiers,extra};
  }

  function check(rows, referenceText, scopeDetails) {
    const {active, partitions, conflicts, missingSubjects, missingCaptures,
      excludedMissingSubjects, excludedMissingCaptures} = readReference(rows, referenceText);
    const {counts, details} = inspect(active, conflicts, true);
    // Each distinct group/key counts once overall, regardless of pair count.
    const pairs = [];
    for (const [i, a] of PARTITIONS.entries()) {
      if (!partitions.has(a)) continue;
      for (const b of PARTITIONS.slice(i + 1)) {
        if (!partitions.has(b)) continue;
        const subset = active.filter(r => r.split === a || r.split === b);
        const pair = inspect(subset, conflicts, false).counts;
        const missingSubjects = subset.filter(r => !r.subject).length;
        const missingCaptures = subset.filter(r => !r.capture).length;
        const conflicted = subset.some(r => conflicts.has(r.capture));
        const status = conflicted ? 'INDETERMINATE' :
          pair.confirmedGroups || pair.missedGroups ? 'OVERLAP' :
          missingSubjects || missingCaptures ? 'INDETERMINATE' : 'NO_OVERLAP_FOUND';
        pairs.push({a,b,status,missingSubjects,missingCaptures,conflicted,...pair});
      }
    }
    const status = conflicts.size ? 'INDETERMINATE' :
      counts.confirmedGroups || counts.missedGroups ? 'OVERLAP' :
      missingSubjects || missingCaptures ? 'INDETERMINATE' : 'NO_OVERLAP_FOUND';
    const summary = {
      status, rows: rows.length, activeRows: active.length, missingSubjects, missingCaptures,
      ...counts, conflictingCaptures: conflicts.size,
      observedOverlapOutsideGroups: counts.missedGroups > 0, pairs
    };
    if (scopeDetails) {
      summary.excludedMissingSubjects = excludedMissingSubjects;
      summary.excludedMissingCaptures = excludedMissingCaptures;
      summary.trainingReview = effects(active,conflicts,scopeDetails);
      summary.pairReview = HQPairCheck.compare(rows,active,conflicts);
    }
    details.sort((a, b) => a.group < b.group ? -1 : a.group > b.group ? 1 : 0);
    return {summary, details};
  }

  globalThis.HQProvenance = Object.freeze({check});
})();
