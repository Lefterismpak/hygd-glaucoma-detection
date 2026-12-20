'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
require('../paircheck.js');
const { compare } = globalThis.HQPairCheck;

// Synthetic [split, original ID, file token, group, subject, capture].
function verify(tuples, expected, conflicts = []) {
  const rows = [], active = [];
  tuples.forEach(([split, id, file, group, subject, capture], i) => {
    const key = { name: i + '.jpg', split, group: 'G' + String(group).padStart(6, '0') };
    rows.push({ ...key, id, hash: file.toString(16).padStart(64, '0'),
      format: 'JPEG', label: null, quality: null });
    if (split !== 'excluded') active.push({ ...key, subject, capture });
  });
  assert.deepEqual(compare(rows, active, new Set(conflicts)), expected);
  assert.deepEqual(compare([...rows].reverse(), active, new Set(conflicts)), expected);
}

// Each tier specifies matched, unsupported and uncertain flagged pairs, in order.
function pair(a, b, possiblePairs, confirmedPairs, unresolvedPairs, file, direct = file, full = direct) {
  const tiers = [file, direct, full].map(([matchedPairs, unsupportedPairs, uncertainPairs], i) => ({
    rule: ['file', 'direct', 'full'][i],
    flaggedPairs: matchedPairs + unsupportedPairs + uncertainPairs,
    matchedPairs, missedPairs: confirmedPairs - matchedPairs, unsupportedPairs, uncertainPairs
  }));
  return { a, b, possiblePairs, confirmedPairs, unresolvedPairs, tiers };
}

test('the same alerted rows can have entirely correct or entirely wrong pairings', () => {
  const rows = (first, second) => [
    ['train', 'A', 1, 1, 'A', 'c1'], ['train', 'B', 2, 2, 'B', 'c2'],
    ['test', 'A', 1, 1, first, 'c3'], ['test', 'B', 2, 2, second, 'c4']
  ];
  verify(rows('A', 'B'), [pair('train', 'test', 4, 2, 0, [2, 0, 0])]);
  verify(rows('B', 'A'), [pair('train', 'test', 4, 2, 0, [0, 2, 0])]);
});

test('excluded A-B and B-C links count once each for direct, while A-C needs full', () => {
  verify([
    ['test', 'C', 1, 1, 'S', 'x'], ['validation', 'B', 2, 1, 'S', 'y'],
    ['train', 'A', 3, 1, 'S', 'z'], ['test', 'A', 4, 1, 'Q', 'q'],
    ['excluded', 'A', 5, 1], ['excluded', 'B', 5, 1],
    ['excluded', 'A', 6, 1], ['excluded', 'B', 6, 1],
    ['excluded', 'B', 7, 1], ['excluded', 'C', 7, 1]
  ], [
    pair('train', 'validation', 1, 1, 0, [0, 0, 0], [1, 0, 0]),
    pair('train', 'test', 2, 1, 0, [0, 0, 0], [0, 1, 0], [1, 1, 0]),
    pair('validation', 'test', 2, 1, 0, [0, 0, 0], [1, 1, 0])
  ]);
});

test('only independent matches resolve incomplete or conflicted evidence', () => {
  // S still matches S. B matches without subjects. X is conflicted and blanks never match.
  verify([
    ['train', 'A', 1, 1, 'S', 'A'], ['train', 'A', 2, 1, '', 'B'],
    ['train', 'A', 3, 1, 'P', 'X'], ['test', 'A', 3, 1, 'S', 'X'],
    ['test', 'A', 2, 1, '', 'B'], ['test', 'A', 1, 1, 'Q', 'C'],
    ['test', 'A', 4, 1, '', '']
  ], [pair('train', 'test', 12, 2, 9, [1, 1, 1], [2, 1, 9])], ['X']);
});

test('count file pairs with multiplicity but never count both witnesses twice', () => {
  verify([
    ['train', 'A', 1, 1, 'S', 'c'], ['train', 'A', 1, 1, 'S', 'c'],
    ['test', 'B', 1, 1, 'S', 'c'], ['test', 'B', 1, 1, 'S', 'c'],
    ['test', 'C', 2, 2, 'S', 'd']
  ], [pair('train', 'test', 6, 6, 0, [4, 0, 0])]);
});
