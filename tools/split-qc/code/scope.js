;(function () {
  'use strict';

  // Alternative training-only exclusions on the same validated inventory.
  // Group membership is structural and supplies no independent subject evidence.
  function analyze(rows) {
    if (!Array.isArray(rows)) throw new Error('SCOPE_INPUT');
    const train = [];
    const testIds = new Set(), testHashes = new Set(), testGroups = new Set();
    const fixedHashes = new Set(), activeHashes = new Set();
    for (const row of rows) {
      if (!row) throw new Error('SCOPE_INPUT');
      if (row.split === null || row.split === 'excluded') continue;
      activeHashes.add(row.hash);
      if (row.split === 'train') train.push(row);
      else fixedHashes.add(row.hash);
      if (row.split === 'test') {
        testIds.add(row.id);
        testHashes.add(row.hash);
        testGroups.add(row.group);
      }
    }
    if (!train.length || !testIds.size) return null;

    // One hop between IDs through any original file, including excluded copies.
    // Freeze the source side before collecting neighbours to avoid chaining.
    const sourceHashes = new Set(), directIds = new Set(testIds);
    for (const row of rows) if (testIds.has(row.id)) sourceHashes.add(row.hash);
    for (const row of rows) if (sourceHashes.has(row.hash)) directIds.add(row.id);

    const rules = [
      ['file', row => testHashes.has(row.hash)],
      ['direct', row => directIds.has(row.id)],
      ['full', row => testGroups.has(row.group)]
    ];
    const details = [], seen = new Set(), flaggedGroups = {};
    const extraHashes = new Set(), extraGroups = new Set();
    const tiers = rules.map(([rule, flags]) => {
      const ids = new Set(), groups = new Set(), sharedLeft = new Set();
      const trainLeft = new Set(), activeLeft = new Set(fixedHashes);
      let files = 0;
      for (const row of train) {
        if (!flags(row)) {
          trainLeft.add(row.hash);
          activeLeft.add(row.hash);
          if (testGroups.has(row.group)) sharedLeft.add(row.group);
          continue;
        }
        files++;
        ids.add(row.id);
        groups.add(row.group);
        // Only the local review list is incremental. Each tier counts all flags.
        if (seen.has(row.name)) continue;
        seen.add(row.name);
        details.push({name: row.name, rule});
        if (rule === 'full') {
          extraHashes.add(row.hash);
          extraGroups.add(row.group);
        }
      }
      flaggedGroups[rule] = groups.size;
      return {
        rule, files, ids: ids.size, distinctTrainLeft: trainLeft.size,
        lostContents: activeHashes.size - activeLeft.size, groupsLeft: sharedLeft.size
      };
    });
    details.sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
    const summary = {
      tiers, extraRows: tiers[2].files - tiers[1].files,
      extraContents: extraHashes.size, extraGroups: extraGroups.size,
      directFlaggedGroups: flaggedGroups.direct, fullFlaggedGroups: flaggedGroups.full
    };
    return {summary, details};
  }

  // Separate operator packets. The investigator can compare the same rules
  // on validation boundaries without exposing the full graph to a direct reader.
  function boundaries(rows) {
    const active = ['train','validation','test'].filter(k => rows.some(r => r.split === k));
    const direct = [], full = [], summary = [];
    for (const [i,a] of active.entries()) for (const b of active.slice(i+1)) {
      const first = [], all = [];
      for (const [side,other] of [[a,b],[b,a]]) {
        // Only these two partitions can supply endpoints. All original
        // records, even those marked excluded, still participate in linking.
        const view = rows.map(r => ({...r, split:r.split === side ? 'train' :
          r.split === other ? 'test' : 'excluded'}));
        for (const {name,rule} of analyze(view).details) {
          const record = {name, split:side};
          all.push(record);
          if (rule !== 'full') first.push(record);
        }
      }
      direct.push({a,b,records:first});
      full.push({a,b,records:all});
      summary.push({a,b,directRows:first.length,fullRows:all.length});
    }
    return {direct,full,summary};
  }

  // Compact private packet. Match active endpoints across each boundary
  // if they have the same unit or occur in the same one-hop set. No dense
  // pair list, individual digest, personal identifier, or reference truth.
  function packet(rows, boundaries, arm) {
    const units=new Map(), codes=new Map(), hashes=new Map();
    const direct=arm==='direct';
    for (const r of [...rows].sort((a,b)=>a.name<b.name?-1:a.name>b.name?1:0)) {
      if (!codes.has(r.id)) codes.set(r.id,'U'+String(codes.size+1).padStart(6,'0'));
      const unit=direct?codes.get(r.id):r.group;
      units.set(r.name,unit);
      if (direct) {
        if (!hashes.has(r.hash)) hashes.set(r.hash,new Set());
        hashes.get(r.hash).add(unit);
      }
    }
    const pairs = boundaries[arm].map(({a,b,records})=>({
      a,b,records:records.map(r=>({...r,unit:units.get(r.name)}))
    }));
    const used = new Set(pairs.flatMap(p=>p.records.map(r=>r.unit)));
    const sameFileSets = [...hashes.values()].map(set=>[...set].filter(u=>used.has(u))).filter(set=>set.length>1);
    return {boundaries:pairs,
      matchingRule:direct?'Same unit or both units inside ONE sameFileSets entry. Never concatenate sets.':
        'Same unit. Each unit is an original connected component.',
      ...(direct?{sameFileSets}:{})};
  }

  globalThis.HQScope = Object.freeze({analyze,boundaries,packet});
})();
