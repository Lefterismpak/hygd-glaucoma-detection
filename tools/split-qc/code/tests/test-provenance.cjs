'use strict';

const { test } = require('node:test');
const assert = require('node:assert/strict');
require('../csv.js');
require('../paircheck.js');require('../provenance.js');
const { check } = globalThis.HQProvenance;

const header = 'Image Name,Subject,Capture';
const csv = lines => [header, ...lines].join('\r\n');

// Each synthetic tuple is [original group number, split, subject, capture].
function fixture(tuples) {
  const rows = tuples.map(([group, split], i) => ({
    name: 'image' + i + '.jpg', split, group: 'G' + String(group).padStart(6, '0'),
    id: 'localId' + group, hash: i.toString(16).padStart(64, '0'),
    format: 'JPEG', label: null, quality: null
  }));
  const lines = tuples.map(([, , subject, capture], i) =>
    [rows[i].name, subject, capture].join(','));
  return { rows, lines };
}

function verify(tuples, expected) {
  const { rows, lines } = fixture(tuples);
  const { pairs, ...summary } = check(rows, csv(lines)).summary;
  assert.deepEqual(summary, {
    status: 'NO_OVERLAP_FOUND', rows: rows.length, activeRows: rows.length,
    missingSubjects: 0, missingCaptures: 0, sharedSubjects: 0, sharedCaptures: 0,
    conflictingCaptures: 0, missedGroups: 0, observedOverlapOutsideGroups: false,
    confirmedGroups: 0, unconfirmedGroups: 0, indeterminateGroups: 0, ...expected
  });
  return pairs;
}

test('codes preserve case and leading zeros, and exclusions contribute no matches or missingness', () => {
  verify([
    [1, 'train', '001', 'X._-'],
    [1, 'train', '001', 'X._-'],
    [1, 'test', '1', 'x._-'],
    [2, 'train', 'constructor', '0'],
    [3, 'test', 'Constructor', 'A'.repeat(128)],
    [4, 'excluded', '001', 'X._-'],
    [1, 'excluded', '', '']
  ], { activeRows: 5, unconfirmedGroups: 1 });
});

test('blanks never match and a reliable match takes precedence over missing data', () => {
  const unknown = [[1, 'train', '', ''], [1, 'test', '', '']];
  verify(unknown, {
    status: 'INDETERMINATE', missingSubjects: 2, missingCaptures: 2, indeterminateGroups: 1
  });
  verify([
    ...unknown, [2, 'train', '', 'C'], [2, 'test', '', 'C'],
    [3, 'validation', 'S', ''], [3, 'test', 'S', '']
  ], {
    status: 'OVERLAP', missingSubjects: 4, missingCaptures: 4,
    sharedSubjects: 1, sharedCaptures: 1, confirmedGroups: 2, indeterminateGroups: 1
  });
});

test('a conflicted capture counts descriptively but cannot confirm a group or prove a missed link', () => {
  verify([
    [1, 'train', 'P', 'C'], [1, 'test', 'Q', 'C'], [2, 'test', 'Q', 'C']
  ], {
    status: 'INDETERMINATE', sharedCaptures: 1, conflictingCaptures: 1, indeterminateGroups: 1
  });
  // An excluded entry invalidates the capture, even if its own group is inactive.
  verify([
    [1, 'train', 'P', 'C'], [2, 'test', '', 'C'], [3, 'excluded', 'Q', 'C']
  ], {
    status: 'INDETERMINATE', activeRows: 2, missingSubjects: 1,
    sharedCaptures: 1, conflictingCaptures: 1
  });
  verify([
    [1, 'train', 'P', 'A'], [1, 'test', 'P', 'B'],
    [2, 'excluded', 'Q', 'C'], [3, 'excluded', 'R', 'C']
  ], {
    status: 'INDETERMINATE', activeRows: 2, sharedSubjects: 1,
    conflictingCaptures: 1, confirmedGroups: 1
  });
});

test('a confirmation in one pair does not carry over to another pair', () => {
  const pairs = verify([
    [1, 'train', 'A', 'C1'], [1, 'validation', 'A', 'C2'], [1, 'test', 'B', 'C3'],
    [2, 'train', 'B', 'C4'], [3, 'test', 'A', 'C5']
  ], {
    status: 'OVERLAP', sharedSubjects: 2, confirmedGroups: 1,
    missedGroups: 3, observedOverlapOutsideGroups: true
  });
  assert.deepEqual(pairs.map(p => [
    p.a, p.b, p.sharedSubjects, p.confirmedGroups, p.unconfirmedGroups, p.missedGroups
  ]), [
    ['train', 'validation', 1, 1, 0, 0],
    ['train', 'test', 2, 0, 1, 3],
    ['validation', 'test', 1, 0, 1, 2]
  ]);
});

test('a capture alone can reveal an overlap outside groups with no original crossing', () => {
  verify([
    [1, 'train', '', 'same'], [2, 'validation', '', 'same'], [3, 'test', 'S', 'other']
  ], {
    status: 'OVERLAP', missingSubjects: 2, sharedCaptures: 1,
    missedGroups: 2, observedOverlapOutsideGroups: true
  });
});

test('join by exact filename, tolerate quoted CSV, and keep codes out of all results', () => {
  const { rows, lines } = fixture([
    [1, 'train', 'hiddenSubject', 'hiddenCapture'], [1, 'test', 'hiddenSubject', 'hiddenCapture'],
    [2, 'test', 'hiddenOther', 'hiddenOtherCapture'], [2, 'validation', '', '']
  ]);
  rows[0].name = 'private,"0".jpg';
  lines[0] = '"private,""0"".jpg",hiddenSubject,hiddenCapture';
  const result = check(rows, csv(lines));
  assert.equal(result.summary.confirmedGroups, 1);
  assert.deepEqual(check(rows, csv([...lines].reverse())), result);
  assert.deepEqual(check([...rows].reverse(), csv(lines)), result);
  assert.doesNotMatch(JSON.stringify(result), /hidden|localId|[0-9a-f]{64}/);
  assert.doesNotMatch(JSON.stringify(result.summary), /private|\.jpg/);
});

test('reference requires exact full inventory coverage, header, field count and safe opaque codes', () => {
  const { rows, lines } = fixture([
    [1, 'train', 'S1', 'C1'], [2, 'test', 'S2', 'C2'], [3, 'excluded', 'S3', 'C3']
  ]);
  const bad = [
    csv(lines.slice(0, 2)), csv([...lines, 'extra.jpg,X,Y']), csv([lines[0], lines[1], lines[1]]),
    csv(lines).replace('image0', 'Image0'), csv(lines).replace(header, 'Image Name,Capture,Subject'),
    csv(lines).replace(header, header + ','), csv(lines).replace(',C1', ''),
    csv(lines).replace('C1', 'C1,'), csv(lines).replace('S3', 'S3 '), header
  ];
  for (const code of ['.x', '_x', '-x', ' X', 'X ', 'X Y', 'X/Y', 'é', 'A'.repeat(129), '=hidden']) {
    for (const field of ['S1', 'C1']) bad.push(csv(lines).replace(field, code));
  }
  for (const text of bad) {
    assert.throws(() => check(rows, text), { message: /^[A-Z][A-Z0-9_]*$/ });
  }
});

test('one shared code at the inventory limit counts once and every distinct endpoint counts once', () => {
  const tuples = Array.from({ length: 10000 }, (_, i) =>
    [i + 1, i % 2 ? 'train' : 'test', 'common', 'common']);
  verify(tuples, {
    status: 'OVERLAP', sharedSubjects: 1, sharedCaptures: 1,
    missedGroups: 10000, observedOverlapOutsideGroups: true
  });
});
