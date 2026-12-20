'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
require('../scope.js');
const { analyze } = globalThis.HQScope;

// Synthetic complete-inventory groups are assigned by hand, independently of HQGraph.
function fixture(records) {
  return Object.freeze(records.map(([group, id, token, split], i) => Object.freeze({
    name: String(i + 1).padStart(2, '0') + '.jpg',
    group: 'G' + String(group).padStart(6, '0'), id,
    hash: token.toString(16).padStart(64, '0'),
    label: null, quality: null, format: 'JPEG', split
  })));
}

function tier(rule, files, ids, distinctTrainLeft, lostContents, groupsLeft) {
  return { rule, files, ids, distinctTrainLeft, lostContents, groupsLeft };
}

function check(rows, summary, flagged) {
  const result = analyze(rows);
  assert.deepStrictEqual(result.summary, summary);
  const byName = (a, b) => a.name.localeCompare(b.name);
  assert.deepStrictEqual([...result.details].sort(byName),
    flagged.map(([i, rule]) => ({ name: rows[i - 1].name, rule })).sort(byName));
  assert.deepStrictEqual(analyze(Object.freeze([...rows].reverse())), result);
}

test('scope is unavailable without both an active training set and an active test set', () => {
  for (const [a, b] of [[null, null], ['train', 'validation'], ['validation', 'test'],
    ['train', 'excluded'], ['excluded', 'test']]) {
    assert.equal(analyze(fixture([[1, 'A', 1, a], [1, 'B', 1, b]])), null);
  }
});

test('overlap with validation alone leaves every training row untouched', () => {
  const rows = fixture([
    [1, 'A', 1, 'train'], [1, 'B', 1, 'validation'], [1, 'B', 2, 'train'],
    [2, 'C', 3, 'test'], [2, 'C', 4, 'validation']
  ]);
  check(rows, {
    tiers: ['file', 'direct', 'full'].map(rule => tier(rule, 0, 0, 2, 0, 0)),
    extraRows: 0, extraContents: 0, extraGroups: 0, directFlaggedGroups: 0, fullFlaggedGroups: 0
  }, []);
});

test('only active test bytes trigger file, while original links flag every direct ID', () => {
  const rows = fixture([
    [1, 'A', 1, 'test'], [1, 'C', 1, 'train'], [1, 'C', 1, 'train'],
    [1, 'C', 3, 'train'], [1, 'A', 4, 'train'], [1, 'A', 4, 'excluded'],
    // The test ID and E share content 5 only through excluded records.
    [2, 'B', 2, 'test'], [2, 'B', 5, 'excluded'], [2, 'D', 5, 'train'],
    [2, 'E', 5, 'excluded'], [2, 'E', 6, 'train'], [2, 'D', 6, 'validation'],
    [3, 'Y', 9, 'train'], [3, 'Z', 9, 'test']
  ]);
  check(rows, {
    tiers: [
      tier('file', 3, 2, 4, 0, 2),
      tier('direct', 7, 5, 0, 3, 0),
      tier('full', 7, 5, 0, 3, 0)
    ],
    extraRows: 0, extraContents: 0, extraGroups: 0, directFlaggedGroups: 3, fullFlaggedGroups: 3
  }, [[2, 'file'], [3, 'file'], [4, 'direct'], [5, 'direct'],
    [9, 'direct'], [11, 'direct'], [13, 'file']]);
});

test('indirect links add rows in both previously flagged and newly flagged groups', () => {
  const rows = fixture([
    // A shares 2 with B, which shares 3 with C. Only B is a direct training ID.
    [1, 'A', 1, 'test'], [1, 'A', 2, 'excluded'], [1, 'B', 2, 'excluded'],
    [1, 'B', 3, 'train'], [1, 'C', 3, 'train'], [1, 'C', 4, 'train'],
    [1, 'C', 4, 'train'], [1, 'C', 5, 'train'], [1, 'D', 5, 'validation'],
    // F connects E to G, but F has no training row.
    [2, 'E', 6, 'test'], [2, 'E', 7, 'excluded'], [2, 'F', 7, 'excluded'],
    [2, 'F', 8, 'validation'], [2, 'G', 8, 'train'], [2, 'G', 9, 'train'],
    [3, 'H', 10, 'train'], [3, 'I', 10, 'validation']
  ]);
  // After direct, content 3 survives in C. Full removes 3, 4, 5, 8, 9 from
  // training, but 5 and 8 remain active in validation. Only 3, 4, 9 are lost.
  check(rows, {
    tiers: [
      tier('file', 0, 0, 6, 0, 2),
      tier('direct', 1, 1, 6, 0, 2),
      tier('full', 7, 3, 1, 3, 0)
    ],
    extraRows: 6, extraContents: 5, extraGroups: 2, directFlaggedGroups: 1, fullFlaggedGroups: 2
  }, [[4, 'direct'], [5, 'full'], [6, 'full'], [7, 'full'],
    [8, 'full'], [14, 'full'], [15, 'full']]);
});
