;(function () {
  'use strict';

  function index(rows, field) {
    const buckets = new Map();
    for (const row of rows) {
      const key = row[field];
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(row);
    }
    return buckets;
  }

  // Multi-source BFS. Each equal-key bucket is a clique, so its first visit
  // reaches every eligible member at the earliest possible distance.
  function shortest(rows, ids, files, a, b, allowExcluded) {
    const queue = rows.filter(row => row.split === a);
    const previous = new Map();
    for (const row of queue) previous.set(row, null);
    const expanded = new Set();

    for (let head = 0; head < queue.length; head++) {
      const row = queue[head];
      if (row.split === b) {
        const steps = [];
        for (let current = row; current; current = previous.get(current)) {
          const parent = previous.get(current);
          const via = !parent ? null : parent.id === current.id ? 'id' : 'file';
          steps.push({name: current.name, split: current.split, via});
        }
        return steps.reverse();
      }
      // Ties use filename order for sources and bucket members, ID before file.
      for (const bucket of [ids.get(row.id), files.get(row.hash)]) {
        if (expanded.has(bucket)) continue;
        expanded.add(bucket);
        for (const next of bucket) {
          if (!allowExcluded && next.split === 'excluded') continue;
          if (previous.has(next)) continue;
          previous.set(next, row);
          queue.push(next);
        }
      }
    }
    return null;
  }

  // Input groups come from the full inventory. Only summary is shareable.
  function explain(rows) {
    if (!Array.isArray(rows)) throw new Error('PATH_INPUT');
    if (rows.every(row => row?.split === null)) return null;
    const active = ['train', 'validation', 'test'];
    const observed = new Set();
    for (const row of rows) {
      if (!row || typeof row.name !== 'string' || typeof row.group !== 'string' ||
          row.id == null || row.hash == null ||
          (row.split !== 'excluded' && !active.includes(row.split))) {
        throw new Error('PATH_INPUT');
      }
      observed.add(row.split);
    }

    const groups = index(rows, 'group');
    const components = [];
    for (const group of [...groups.keys()].sort()) {
      const members = groups.get(group);
      const splits = new Set(members.map(row => row.split));
      splits.delete('excluded');
      if (splits.size < 2) continue;
      members.sort((x, y) => x.name < y.name ? -1 : x.name > y.name ? 1 : 0);
      components.push({group, members, splits, ids: index(members, 'id'), files: index(members, 'hash')});
    }

    const pairs = [], paths = [], dependent = new Set();
    const partitions = active.filter(split => observed.has(split));
    for (const [i, a] of partitions.entries()) {
      for (const b of partitions.slice(i + 1)) {
        const pair = {a, b, groups: 0, activeOnly: 0, viaExcluded: 0};
        for (const {group, members, splits, ids, files} of components) {
          if (!splits.has(a) || !splits.has(b)) continue;
          // A path through another active partition also counts. Use excluded
          // rows only when no active component connects this specific pair.
          const activeSteps = shortest(members, ids, files, a, b, false);
          const steps = activeSteps || shortest(members, ids, files, a, b, true);
          if (!steps) throw new Error('PATH_DISCONNECTED');
          const viaExcluded = !activeSteps;
          pair.groups++;
          if (viaExcluded) {
            pair.viaExcluded++;
            dependent.add(group);
          } else {
            pair.activeOnly++;
          }
          paths.push({a, b, group, viaExcluded, steps});
        }
        pairs.push(pair);
      }
    }
    return {summary: {pairs, viaExcludedGroups: dependent.size}, paths};
  }

  globalThis.HQPaths = Object.freeze({explain});
})();
