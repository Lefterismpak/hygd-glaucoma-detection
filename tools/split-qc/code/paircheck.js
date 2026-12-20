;(function () {
  'use strict';

  function code(table, key) {
    if (!table.has(key)) table.set(key, table.size + 1);
    return table.get(key);
  }

  function boundary(a, b, left, right, filesById, idsByFile) {
    // Each counter vector holds confirmed, unresolved and negative pairs.
    const all = [0, 0, 0], file = [0, 0, 0], direct = [0, 0, 0], full = [0, 0, 0];
    const stamp = new Uint32Array(filesById.length);
    let source = 0;
    for (const x of left) {
      // Rows of one ID are contiguous. Mark neighbours of that ID once,
      // including itself. Never expand from a marked neighbour.
      if (x.id !== source) {
        source = x.id;
        for (const hash of filesById[source]) {
          for (const id of idsByFile[hash]) stamp[id] = source;
        }
      }
      for (let j = 0; j < right.length; j++) {
        const y = right[j];
        const match = (x.subject !== 0 && x.subject === y.subject) ||
          (x.capture !== 0 && x.capture === y.capture);
        const evidence = match ? 0 : x.incomplete || y.incomplete ? 1 : 2;
        all[evidence]++;
        if (x.hash === y.hash) file[evidence]++;
        if (stamp[y.id] === source) direct[evidence]++;
        if (x.group === y.group) full[evidence]++;
      }
    }

    const [confirmedPairs, unresolvedPairs] = all;
    function tier(rule, [matchedPairs, uncertainPairs, unsupportedPairs]) {
      const flaggedPairs = matchedPairs + uncertainPairs + unsupportedPairs;
      const missedPairs = confirmedPairs - matchedPairs;
      return {rule, flaggedPairs, matchedPairs, missedPairs, unsupportedPairs, uncertainPairs};
    }
    return {
      a, b, possiblePairs: left.length * right.length, confirmedPairs, unresolvedPairs,
      tiers: [tier('file', file), tier('direct', direct), tier('full', full)]
    };
  }

  function compare(rows, active, conflicts) {
    const ids = new Map(), hashes = new Map(), groups = new Map();
    const subjects = new Map(), captures = new Map(), byName = new Map();
    const filesById = [], idsByFile = [];
    // Keep distinct original ID/file incidences, including exclusions.
    // Memory scales with inventory size even when every ID shares a file.
    for (const r of rows) {
      if (!r || typeof r.id !== 'string' || typeof r.hash !== 'string' || !r.id || !r.hash) {
        throw new Error('PAIR_INPUT');
      }
      const id = code(ids, r.id), hash = code(hashes, r.hash);
      if (!filesById[id]) filesById[id] = new Set();
      if (!idsByFile[hash]) idsByFile[hash] = [];
      if (!filesById[id].has(hash)) {
        filesById[id].add(hash);
        idsByFile[hash].push(id);
      }
      if (r.split !== 'excluded') byName.set(r.name, {id, hash, group: r.group, split: r.split});
    }

    const parts = new Map([['train', []], ['validation', []], ['test', []]]);
    for (const r of active) {
      const row = byName.get(r.name);
      if (!row || row.group !== r.group || row.split !== r.split || !parts.has(r.split)) {
        throw new Error('PAIR_INPUT');
      }
      byName.delete(r.name);
      // Zero is reserved for absent or unusable evidence. A valid match
      // on either field still counts if the other field is incomplete.
      const subject = r.subject ? code(subjects, r.subject) : 0;
      const capture = r.capture && !conflicts.has(r.capture) ? code(captures, r.capture) : 0;
      parts.get(r.split).push({
        id: row.id, hash: row.hash, group: code(groups, row.group),
        subject, capture, incomplete: !subject || !capture
      });
    }
    if (byName.size) throw new Error('PAIR_INPUT');
    const observed = [...parts.keys()].filter(k => parts.get(k).length);
    for (const key of observed) parts.get(key).sort((x, y) => x.id - y.id);

    // Enumerate each cross-partition file pair once. Only counts leave the loop.
    const result = [];
    for (const [i, a] of observed.entries()) {
      for (const b of observed.slice(i + 1)) {
        result.push(boundary(a, b, parts.get(a), parts.get(b), filesById, idsByFile));
      }
    }
    return result;
  }

  globalThis.HQPairCheck = Object.freeze({compare});
})();
