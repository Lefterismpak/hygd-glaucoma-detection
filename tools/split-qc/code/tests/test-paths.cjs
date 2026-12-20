'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
require('../paths.js');
const { explain } = globalThis.HQPaths;

const train = 'train', validation = 'validation', testSet = 'test', excluded = 'excluded';
const pairs = [[train, validation], [train, testSet], [validation, testSet]];

function row(name, id, token, split, group = 'G000001') {
  return { name: name + '.jpg', id: 'synthetic-' + id, hash: token.toString(16).padStart(64, '0'),
    label: null, quality: null, format: 'JPEG', split, group };
}

test('no split is distinct from observed partitions with zero crossings', () => {
  const rows = [row('a', 'A', 1, train), row('b', 'B', 2, testSet, 'G000002')];
  assert.equal(explain(rows.map(r => ({ ...r, split: null }))), null);
  assert.deepEqual(explain(rows), {
    summary: { pairs: [{ a: train, b: testSet, groups: 0, activeOnly: 0, viaExcluded: 0 }],
      viaExcludedGroups: 0 },
    paths: []
  });
});

test('excluded links count once per group across all three boundaries', () => {
  // The first group is a chain with an excluded row on each side of validation.
  // The second has a direct train–validation edge and two excluded-only crossings.
  const second = 'G000002';
  const rows = [
    row('a', 'A', 1, train), row('b', 'A', 2, excluded), row('c', 'B', 2, validation),
    row('d', 'B', 3, excluded), row('e', 'C', 3, testSet),
    row('f', 'D', 4, train, second), row('g', 'D', 5, validation, second),
    row('h', 'D', 6, excluded, second), row('i', 'E', 6, testSet, second),
    row('j', 'F', 7, excluded, 'G000003')
  ];
  const result = explain(rows);
  assert.deepEqual(result.summary, {
    pairs: [
      { a: train, b: validation, groups: 2, activeOnly: 1, viaExcluded: 1 },
      { a: train, b: testSet, groups: 2, activeOnly: 0, viaExcluded: 2 },
      { a: validation, b: testSet, groups: 2, activeOnly: 0, viaExcluded: 2 }
    ],
    viaExcludedGroups: 2
  });
  assert.equal(result.paths.length, 6);
  for (const [a, b] of pairs) {
    for (const group of ['G000001', second]) {
      const match = result.paths.filter(p => p.a === a && p.b === b && p.group === group);
      assert.equal(match.length, 1);
      assert.equal(match[0].viaExcluded, !(group === second && a === train && b === validation));
    }
  }
  assert.deepEqual(explain(rows.toReversed()), result);
});

// Fixed six-cycle. Alternating ID and file edges are the only possible moves.
// Between any two vertices the two simple paths are the two arcs of the cycle.
function cycle(splits) {
  return [['A', 1], ['A', 2], ['B', 2], ['B', 3], ['C', 3], ['C', 1]]
    .map(([id, token], i) => row(String(i), id, token, splits[i]));
}

test('a longer active route through validation wins over an excluded shortcut', () => {
  const rows = cycle([train, excluded, testSet, validation, validation, validation]);
  const result = explain(rows);
  assert.deepEqual(result.paths.find(p => p.a === train && p.b === testSet), {
    a: train, b: testSet, group: 'G000001', viaExcluded: false,
    steps: [
      { name: '0.jpg', split: train, via: null },
      { name: '5.jpg', split: validation, via: 'file' },
      { name: '4.jpg', split: validation, via: 'id' },
      { name: '3.jpg', split: validation, via: 'file' },
      { name: '2.jpg', split: testSet, via: 'id' }
    ]
  });
});

function arcs(rows, a, b) {
  const candidates = [];
  for (let i = 0; i < 6; i++) {
    if (rows[i].split !== a) continue;
    for (const direction of [-1, 1]) {
      const steps = [{ name: rows[i].name, split: a, via: null }];
      let j = i;
      for (let distance = 1; distance < 6; distance++) {
        const k = (j + direction + 6) % 6;
        // Forward edges from even vertices share ID. Odd ones share file.
        const via = (direction === 1 ? j : k) % 2 === 0 ? 'id' : 'file';
        steps.push({ name: rows[k].name, split: rows[k].split, via });
        if (rows[k].split === b) {
          candidates.push({ steps, viaExcluded: steps.some(s => s.split === excluded) });
          break;
        }
        j = k;
      }
    }
  }
  return candidates.sort((x, y) => x.viaExcluded - y.viaExcluded || x.steps.length - y.steps.length);
}

test('all 4096 split assignments on a cycle match the shortest eligible arcs, including ties', () => {
  const sets = [train, validation, testSet, excluded];
  for (let code = 0; code < 4096; code++) {
    const splits = Array.from({ length: 6 }, (_, i) => sets[(code >> (2 * i)) & 3]);
    const rows = cycle(splits);
    const tag = splits.join('/');
    const result = explain(rows);
    const expected = [];
    for (const [a, b] of pairs) {
      if (!splits.includes(a) || !splits.includes(b)) continue;
      const candidates = arcs(rows, a, b);
      const { viaExcluded, steps } = candidates[0];
      expected.push({ a, b, groups: 1, activeOnly: Number(!viaExcluded), viaExcluded: Number(viaExcluded) });
      const path = result.paths.find(p => p.a === a && p.b === b);
      assert.ok(path, tag);
      const eligible = candidates.filter(c => c.viaExcluded === viaExcluded && c.steps.length === steps.length);
      const chosen = eligible.find(c => c.steps.every((s, i) => s.name === path.steps[i]?.name));
      assert.ok(chosen, tag);
      assert.deepEqual(path, { a, b, group: 'G000001', ...chosen }, tag);
    }
    assert.equal(result.paths.length, expected.length, tag);
    assert.deepEqual(result.summary, {
      pairs: expected, viaExcludedGroups: Number(expected.some(p => p.viaExcluded))
    }, tag);
    assert.deepEqual(explain([rows[3], rows[5], rows[2], rows[0], rows[4], rows[1]]), result, tag);
  }
});

test('10,000 copies with tied sources yield one stable two-step witness', () => {
  const rows = Array.from({ length: 10000 }, (_, i) =>
    row(String(i), 'D', 1, i === 9999 ? testSet : train));
  const result = explain(rows);
  assert.deepEqual(result.summary, {
    pairs: [{ a: train, b: testSet, groups: 1, activeOnly: 1, viaExcluded: 0 }],
    viaExcludedGroups: 0
  });
  assert.equal(result.paths.length, 1);
  const { steps } = result.paths[0];
  assert.equal(steps.length, 2);
  assert.equal(steps[0].split, train);
  assert.equal(steps[0].via, null);
  assert.equal(steps[1].name, '9999.jpg');
  assert.ok(['id', 'file'].includes(steps[1].via));
  assert.deepEqual(explain(rows.toReversed()), result);
});
