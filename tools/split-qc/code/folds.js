;(function () {
  'use strict';

  // Inputs must be full audits from one held inventory. A filename and a
  // group code alone cannot establish byte identity across separate runs.
  function check(results) {
    if (!Array.isArray(results) || results.length < 2 || results.length > 20) {
      throw new Error('FOLD_COUNT');
    }
    const files = new Map(), groups = new Map(), perFold = [];
    const fixed = ['group', 'duplicateClass', 'format', 'linked', 'duplicate',
      'crossId', 'conflict', 'representative'];

    for (const [i, result] of results.entries()) {
      const index = i + 1;
      const {report, details} = result || {};
      if (!['CLEAR', 'REVIEW', 'BLOCK'].includes(report?.status) ||
          !Array.isArray(details) || !details.length || !report.summary?.split?.counts ||
          typeof report.labelsProvided !== 'boolean' || !Array.isArray(report.reasons) ||
          report.version !== globalThis.HQAudit?.VERSION ||
          !globalThis.HQAudit?.sameSnapshot(results[0].details, details, report)) {
        throw new Error('FOLD_AUDIT');
      }
      if (report.dataset !== results[0].report.dataset ||
          (i && details.length !== files.size) ||
          (report.summary?.files !== undefined && report.summary.files !== details.length)) {
        throw new Error('FOLD_INVENTORY');
      }

      const seen = new Set(), roles = new Map();
      const counts = {train: 0, validation: 0, test: 0, excluded: 0};
      for (const row of details) {
        if (!row || typeof row.name !== 'string' || !row.name ||
            typeof row.group !== 'string' || !row.group || seen.has(row.name)) {
          throw new Error('FOLD_INVENTORY');
        }
        seen.add(row.name);
        if (!i) files.set(row.name, {original: row, tests: [], excluded: []});
        const file = files.get(row.name);
        if (!file || fixed.some(key => file.original[key] !== row[key])) {
          throw new Error('FOLD_INVENTORY');
        }
        if (typeof row.split !== 'string' || !Object.hasOwn(counts, row.split)) {
          throw new Error('FOLD_PARTITIONS');
        }
        counts[row.split]++;
        if (row.split === 'excluded') {
          file.excluded.push(index);
          continue;
        }
        if (row.split === 'test') file.tests.push(index);
        if (!roles.has(row.group)) roles.set(row.group, new Set());
        roles.get(row.group).add(row.split);
      }

      if (!counts.train || !counts.test) throw new Error('FOLD_PARTITIONS');
      const reported = report.summary?.split?.counts;
      if (reported && Object.keys(counts).some(key => counts[key] !== reported[key])) {
        throw new Error('FOLD_AUDIT');
      }
      let status = report.status, testGroups = 0;
      for (const [group, partitions] of roles) {
        if (!groups.has(group)) groups.set(group, {tests: [], crossings: []});
        const active = groups.get(group);
        if (partitions.size > 1) {
          status = 'BLOCK';
          active.crossings.push(index);
        }
        if (partitions.has('test')) {
          testGroups++;
          active.tests.push(index);
        }
      }
      perFold.push({index, status, testFiles: counts.test, testGroups});
    }

    // Count each file/group active in ANY fold, including validation. A file
    // excluded in all folds is outside coverage, even in an active group.
    const details = [], reasons = [];
    let neverTestedGroups = 0, repeatedGroups = 0, neverTestedFiles = 0;
    let repeatedFiles = 0, unstableExclusions = 0;
    for (const group of [...groups.keys()].sort()) {
      const {tests, crossings} = groups.get(group);
      if (!tests.length) neverTestedGroups++;
      if (tests.length > 1) repeatedGroups++;
      if (tests.length !== 1 || crossings.length) details.push({group, tests, crossings});
    }
    for (const name of [...files.keys()].sort()) {
      const {original, tests, excluded} = files.get(name);
      if (excluded.length === results.length) continue;
      if (excluded.length) unstableExclusions++;
      if (!tests.length) neverTestedFiles++;
      if (tests.length > 1) repeatedFiles++;
      if (tests.length !== 1 || excluded.length) {
        details.push({name, group: original.group, tests, excluded});
      }
    }

    if (perFold.some(f => f.status === 'BLOCK')) reasons.push('FOLD_BLOCK');
    if (unstableExclusions) reasons.push('UNSTABLE_EXCLUSIONS');
    if (neverTestedGroups) reasons.push('NEVER_TESTED_GROUPS');
    if (repeatedGroups) reasons.push('REPEATED_GROUPS');
    if (neverTestedFiles) reasons.push('NEVER_TESTED_FILES');
    if (repeatedFiles) reasons.push('REPEATED_FILES');
    const blocked = reasons.length > 0;
    if (perFold.some(f => f.status === 'REVIEW')) reasons.push('FOLD_REVIEW');
    const status = blocked ? 'BLOCK' : reasons.length ? 'REVIEW' : 'CLEAR';
    const {version,dataset,labelsProvided,attribution} = results[0].report;
    const summary = {version,dataset,labelsProvided,...(attribution ? {attribution} : {}),
      status, folds: results.length, activeGroups: groups.size,
      neverTestedGroups, repeatedGroups, neverTestedFiles, repeatedFiles,
      unstableExclusions, reasons, perFold};
    return {summary, details};
  }

  globalThis.HQFolds = Object.freeze({check});
})();
