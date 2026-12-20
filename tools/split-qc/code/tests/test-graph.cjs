'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
require('../graph.js');
const { analyze } = globalThis.HQGraph;

// All names, IDs and 64-digit hash tokens are synthetic.
function row(name, id, token, split = null, label = 'GON-', format = 'JPEG') {
  return { name, id, hash: token.toString(16).padStart(64, '0'),
    split, label, quality: null, format };
}

test('excluded links preserve transitive groups without direct active ID or hash overlap', () => {
  // A --(hash 2)-- B --(hash 3)-- C. Neither intermediate hash is active.
  const rows = [
    row('a.jpg', 'A', 1, 'train'),
    row('b.jpg', 'A', 2, 'excluded'),
    row('c.jpg', 'B', 2, 'excluded'),
    row('d.jpg', 'B', 3, 'excluded'),
    row('e.jpg', 'C', 3, 'excluded'),
    row('f.jpg', 'C', 4, 'test'),
    row('g.jpg', 'D', 5, 'test')
  ];
  const { summary, details } = analyze(rows);
  assert.deepStrictEqual(summary, {
    files: 7, ids: 4, uniqueHashes: 5, duplicateSets: 2, extraCopies: 2,
    crossIdSets: 2, conflictHashes: 0, conflictIds: 0, conflictGroups: 0,
    groups: 2, linkedGroups: 1, formats: { JPEG: 7, PNG: 0, OTHER: 0 },
    extensionMismatches: 0,
    split: {
      counts: { train: 1, validation: 0, test: 2, excluded: 4 },
      pairs: [{ a: 'train', b: 'test', ids: 0, hashes: 0, groups: 1, bSharedFiles: 0 }],
      crossIds: 0, crossHashes: 0, crossGroups: 1, testFilesSeenInTrain: 0,
      withinCopies: { train: 0, validation: 0, test: 0 }
    }
  });
  const first = details[0].group;
  const last = details[6].group;
  assert.equal(typeof first, 'string');
  assert.equal(typeof last, 'string');
  assert.notEqual(first, last);
  assert.deepStrictEqual(details, rows.map(({ name }, i) => ({
    name, group: i === 6 ? last : first, duplicate: i >= 1 && i <= 4,
    crossId: i >= 1 && i <= 4, conflict: false, crossSplit: i !== 6,
    hashAcross: false, idAcross: false, representative: i !== 2 && i !== 4
  })));
});

test('three active partitions count distinct entities and directional shared rows', () => {
  const { summary, details } = analyze([
    row('a.jpg', 'T', 1, 'train'),
    row('b.jpg', 'T', 1, 'train'),
    row('c.jpg', 'T', 1, 'validation'),
    row('d.jpg', 'T', 1, 'test'),
    row('e.jpg', 'T', 1, 'test'),
    row('f.jpg', 'T', 1, 'test'),
    row('g.jpg', 'T', 1, 'excluded'),
    row('h.jpg', 'U', 2, 'train'),
    row('i.jpg', 'V', 2, 'test'),
    row('j.jpg', 'V', 2, 'test'),
    row('k.jpg', 'W', 3, 'validation'),
    row('l.jpg', 'W', 4, 'test'),
    row('m.jpg', 'X', 5, 'validation'),
    row('n.jpg', 'X', 5, 'validation')
  ]);
  assert.deepStrictEqual(summary.split, {
    counts: { train: 3, validation: 4, test: 6, excluded: 1 },
    pairs: [
      { a: 'train', b: 'validation', ids: 1, hashes: 1, groups: 1, bSharedFiles: 1 },
      { a: 'train', b: 'test', ids: 1, hashes: 2, groups: 2, bSharedFiles: 5 },
      { a: 'validation', b: 'test', ids: 2, hashes: 1, groups: 2, bSharedFiles: 3 }
    ],
    crossIds: 2, crossHashes: 2, crossGroups: 3, testFilesSeenInTrain: 5,
    withinCopies: { train: 1, validation: 1, test: 3 }
  });
  assert.equal(summary.duplicateSets, 3);
  assert.equal(summary.extraCopies, 9);
  assert.equal(summary.crossIdSets, 1);
  assert.equal(summary.linkedGroups, 1);
  assert.equal(summary.groups, 4);
  // One excluded row belongs to an ID and a hash shared by all three active sets.
  for (const [i, d] of details.entries()) {
    assert.equal(d.crossSplit, i < 12);
    assert.equal(d.hashAcross, i < 10);
    assert.equal(d.idAcross, i < 7 || i === 10 || i === 11);
    assert.equal(d.crossId, i >= 7 && i < 10);
  }
});

test('no split reports ID-only and hash-only label conflicts across their whole components', () => {
  const { summary, details } = analyze([
    row('a.jpg', 'A', 1),
    row('b.jpg', 'A', 2, null, 'GON+'),
    row('c.jpg', 'B', 2, null, 'GON+'),
    row('d.jpg', 'C', 3, null, 'GON+'),
    row('e.jpg', 'D', 3),
    row('f.jpg', 'D', 4),
    row('g.jpg', 'E', 5, null, 'GON+'),
    row('h.jpg', 'E', 5, null, 'GON+'),
    row('i.jpg', 'F', 6, null, 'GON-', 'PNG')
  ]);
  assert.deepStrictEqual(summary, {
    files: 9, ids: 6, uniqueHashes: 6, duplicateSets: 3, extraCopies: 3,
    crossIdSets: 2, conflictHashes: 1, conflictIds: 1, conflictGroups: 2,
    groups: 4, linkedGroups: 2, formats: { JPEG: 8, PNG: 1, OTHER: 0 },
    extensionMismatches: 1, split: null
  });
  for (const [i, d] of details.entries()) {
    assert.equal(d.conflict, i < 6);
    assert.equal(d.crossSplit, null);
    assert.equal(d.hashAcross, null);
    assert.equal(d.idAcross, null);
  }
});

test('an excluded conflicting copy is retained for label checks, never counted as a partition', () => {
  const { summary, details } = analyze([
    row('b.jpg', '001', 1, 'train'),
    row('a.jpg', '001', 1, 'excluded', 'GON+'),
    row('c.jpg', '1', 2, 'test')
  ]);
  assert.equal(summary.ids, 2);
  assert.equal(summary.groups, 2);
  assert.equal(summary.conflictHashes, 1);
  assert.equal(summary.conflictIds, 1);
  assert.equal(summary.conflictGroups, 1);
  assert.deepStrictEqual(summary.split.pairs, [
    { a: 'train', b: 'test', ids: 0, hashes: 0, groups: 0, bSharedFiles: 0 }
  ]);
  assert.equal(summary.split.crossGroups, 0);
  assert.deepStrictEqual(details.map(d => d.conflict), [true, true, false]);
  assert.deepStrictEqual(details.map(d => d.representative), [false, true, true]);
});

test('group markers and raw lexical representatives survive permutations and keep input order', () => {
  const original = [
    row('z.jpg', 'C', 9, 'test'),
    row('a.jpg', 'A', 7, 'validation'),
    row('Z.jpg', 'B', 7, 'train'),
    row('c.jpg', 'B', 8, 'test'),
    row('b.jpg', 'C', 9, 'excluded')
  ];
  const baseline = analyze(original.map(r => ({ ...r })));
  assert.deepStrictEqual(baseline.details.map(d => d.name), original.map(r => r.name));
  assert.deepStrictEqual(baseline.details.map(d => d.representative),
    [false, false, true, true, true]);
  const groups = baseline.details.map(d => d.group);
  assert.equal(groups[0], groups[4]);
  assert.equal(groups[1], groups[2]);
  assert.equal(groups[2], groups[3]);
  assert.notEqual(groups[0], groups[1]);
  for (const order of [[4, 3, 2, 1, 0], [1, 0, 3, 4, 2], [3, 4, 0, 2, 1]]) {
    const result = analyze(order.map(i => ({ ...original[i] })));
    assert.deepStrictEqual(result.summary, baseline.summary);
    assert.deepStrictEqual(result.details, order.map(i => baseline.details[i]));
  }
});

test('all 256 assignments of an ID–hash–ID chain agree with its fixed edge structure', () => {
  const sets = ['train', 'validation', 'test', 'excluded'];
  const active = sets.slice(0, 3);
  for (let code = 0; code < 256; code++) {
    const s = [0, 1, 2, 3].map(i => sets[(code >> (2 * i)) & 3]);
    const { summary, details } = analyze([
      row('a.jpg', 'A', 1, s[0]), row('b.jpg', 'A', 2, s[1]),
      row('c.jpg', 'B', 2, s[2]), row('d.jpg', 'B', 3, s[3])
    ]);
    const tag = s.join('/');
    const present = active.filter(set => s.includes(set));
    const crosses = (i, j) => s[i] !== s[j] && s[i] !== 'excluded' && s[j] !== 'excluded';
    const pairs = [];
    for (const [index, a] of present.entries()) {
      for (const b of present.slice(index + 1)) {
        const joins = (i, j) => Number((s[i] === a && s[j] === b) || (s[i] === b && s[j] === a));
        pairs.push({ a, b, ids: joins(0, 1) + joins(2, 3), hashes: joins(1, 2),
          groups: 1, bSharedFiles: joins(1, 2) });
      }
    }
    const seen = Number(s.slice(1, 3).includes('train') && s.slice(1, 3).includes('test'));
    assert.deepStrictEqual(summary.split, {
      counts: Object.fromEntries(sets.map(set => [set, s.filter(v => v === set).length])),
      pairs, crossIds: Number(crosses(0, 1)) + Number(crosses(2, 3)),
      crossHashes: Number(crosses(1, 2)), crossGroups: Number(present.length > 1),
      testFilesSeenInTrain: seen,
      withinCopies: Object.fromEntries(active.map(set => [set, Number(s[1] === set && s[2] === set)]))
    }, tag);
    assert.equal(summary.groups, 1, tag);
    assert.deepStrictEqual(details.map(d => d.crossSplit), Array(4).fill(present.length > 1), tag);
    assert.deepStrictEqual(details.map(d => d.idAcross),
      [crosses(0, 1), crosses(0, 1), crosses(2, 3), crosses(2, 3)], tag);
    assert.deepStrictEqual(details.map(d => d.hashAcross),
      [false, crosses(1, 2), crosses(1, 2), false], tag);
  }
});
