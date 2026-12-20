;(function () {
  'use strict';

  // Exclusions do not participate in overlap counts. They still connect records.
  const bits = new Map([[null, 0], ['excluded', 0], ['train', 1], ['validation', 2], ['test', 4]]);
  const active = ['train', 'validation', 'test'];

  function extensionFormat(name) {
    const dot = name.lastIndexOf('.');
    const extension = dot < 0 ? '' : name.slice(dot + 1).toLowerCase();
    if (extension === 'jpg' || extension === 'jpeg') return 'JPEG';
    if (extension === 'png') return 'PNG';
    return 'OTHER';
  }

  function spanning(entity) {
    // At least two active bits are set.
    return (entity.mask & (entity.mask - 1)) !== 0;
  }

  function count(table, predicate) {
    let n = 0;
    for (const entity of table.values()) if (predicate(entity)) n++;
    return n;
  }

  function splitSummary(rows, counts, ids, hashes, groups) {
    const pairs = [];
    const withinCopies = {train: 0, validation: 0, test: 0};
    let testFilesSeenInTrain = 0;
    for (const [i, a] of active.entries()) {
      if (!counts[a]) continue;
      const bitA = bits.get(a);
      withinCopies[a] = counts[a] - count(hashes, e => e.mask & bitA);
      for (const b of active.slice(i + 1)) {
        if (!counts[b]) continue;
        const both = bitA | bits.get(b);
        const shared = e => (e.mask & both) === both;
        let bSharedFiles = 0;
        for (const row of rows) {
          if (row.split === b && (hashes.get(row.hash).mask & bitA)) bSharedFiles++;
        }
        pairs.push({
          a, b,
          ids: count(ids, shared),
          hashes: count(hashes, shared),
          groups: count(groups, shared),
          bSharedFiles
        });
        if (a === 'train' && b === 'test') testFilesSeenInTrain = bSharedFiles;
      }
    }
    return {
      counts, pairs,
      crossIds: count(ids, spanning),
      crossHashes: count(hashes, spanning),
      crossGroups: count(groups, spanning),
      testFilesSeenInTrain, withinCopies
    };
  }

  function analyze(rows) {
    if (!Array.isArray(rows) || !rows.length || !rows[0]) throw new Error('GRAPH_INPUT');
    const hasSplit = rows[0].split !== null;
    const counts = {train: 0, validation: 0, test: 0, excluded: 0};
    const formats = {JPEG: 0, PNG: 0, OTHER: 0};
    let extensionMismatches = 0;
    const ids = new Map(), hashes = new Map(), groups = new Map();
    const parent = new Int32Array(rows.length), rank = new Uint8Array(rows.length);

    function find(i) {
      while (parent[i] !== i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
      }
      return i;
    }

    function join(i, j) {
      let a = find(i), b = find(j);
      if (a === b) return;
      if (rank[a] < rank[b]) [a, b] = [b, a];
      parent[b] = a;
      if (rank[a] === rank[b]) rank[a]++;
    }

    function record(table, key, i) {
      const row = rows[i];
      let e = table.get(key);
      if (!e) {
        e = {first: i, minName: row.name, size: 0, mixedLabels: false, mixedIds: false, mask: 0};
        table.set(key, e);
      }
      e.size++;
      e.mask |= bits.get(row.split);
      if (row.name < e.minName) e.minName = row.name;
      if (row.label !== rows[e.first].label) e.mixedLabels = true;
      if (row.id !== rows[e.first].id) e.mixedIds = true;
      return e;
    }

    // CSV and file validation belong to the caller. Link every original row by
    // both exact keys before grouping, including all copies and excluded rows.
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i];
      if (!row || typeof row.name !== 'string' || !bits.has(row.split) ||
          (row.split !== null) !== hasSplit || !['JPEG', 'PNG', 'OTHER'].includes(row.format)) {
        throw new Error('GRAPH_INPUT');
      }
      if (hasSplit) counts[row.split]++;
      formats[row.format]++;
      if (row.format !== extensionFormat(row.name)) extensionMismatches++;
      parent[i] = i;
      join(i, record(ids, row.id, i).first);
      join(i, record(hashes, row.hash, i).first);
    }

    for (let i = 0; i < rows.length; i++) record(groups, find(i), i);

    // Component names depend on the input filenames, never on union roots,
    // input order or the host's locale. All names are unique at this point.
    const ordered = Array.from(groups.values()).sort((a, b) =>
      a.minName < b.minName ? -1 : a.minName > b.minName ? 1 : 0
    );
    ordered.forEach((g, i) => { g.code = 'G' + String(i + 1).padStart(6, '0'); });

    const summary = {
      files: rows.length, ids: ids.size, uniqueHashes: hashes.size,
      duplicateSets: count(hashes, e => e.size > 1),
      extraCopies: rows.length - hashes.size,
      crossIdSets: count(hashes, e => e.mixedIds),
      conflictHashes: count(hashes, e => e.mixedLabels),
      conflictIds: count(ids, e => e.mixedLabels),
      conflictGroups: count(groups, e => e.mixedLabels),
      groups: groups.size, linkedGroups: count(groups, e => e.mixedIds),
      formats, extensionMismatches,
      split: hasSplit ? splitSummary(rows, counts, ids, hashes, groups) : null
    };

    const details = rows.map((row, i) => {
      const group = groups.get(find(i)), hash = hashes.get(row.hash);
      return {
        name: row.name, group: group.code,
        duplicate: hash.size > 1, crossId: hash.mixedIds,
        conflict: group.mixedLabels,
        crossSplit: hasSplit ? spanning(group) : null,
        hashAcross: hasSplit ? spanning(hash) : null,
        idAcross: hasSplit ? spanning(ids.get(row.id)) : null,
        representative: row.name === hash.minName
      };
    });
    return {summary, details};
  }

  globalThis.HQGraph = {analyze};
})();
