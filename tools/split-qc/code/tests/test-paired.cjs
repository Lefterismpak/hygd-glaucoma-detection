'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
require('../csv.js');
require('../paired.js');
const {evaluate} = globalThis.HQPaired;

const HEADER = 'Case,Reference,Usual,Direct,Full';
const TIMES = 'Case,Usual,Direct,Full';
const YES = ['accept', 'reject'];
const CALLS = [...YES, 'pending'];

// Independent oracle for exactly two cases. Enumerate *complete* reference
// vectors and score both methods against each one before taking extrema.
function oracle(rows, other) {
  const known = rows.filter(r => r.ref !== 'unknown');
  const gains = known.filter(r => r.full === r.ref && r[other] !== r.ref).length;
  const losses = known.filter(r => r.full !== r.ref && r[other] === r.ref).length;
  const possible = r => r.ref === 'unknown' ? YES : [r.ref];
  const differences = [];
  for (const first of possible(rows[0])) {
    for (const second of possible(rows[1])) {
      const truths = [first, second];
      const score = method => rows.filter((r, i) => r[method] === truths[i]).length;
      differences.push((score('full') - score(other)) / 2);
    }
  }
  return {
    timedPairs:0, medianSecondsDifference:null,
    gains, losses, delta: known.length ? (gains - losses) / known.length : null,
    lower: Math.min(...differences), upper: Math.max(...differences)
  };
}

test('sharp bounds, known-case differences and counts for all 6,561 two-case tables', () => {
  const options = [];
  for (const ref of [...YES, 'unknown']) {
    for (const usual of CALLS) for (const direct of CALLS) for (const full of CALLS) {
      options.push({ref, usual, direct, full});
    }
  }
  for (const a of options) for (const b of options) {
    const rows = [a, b];
    const csv = [HEADER, ...rows.map((r, i) =>
      ['C' + i, r.ref, r.usual, r.direct, r.full].join(','))].join('\n');
    const known = rows.filter(r => r.ref !== 'unknown');
    const counts = method => ({
      correct: known.filter(r => r[method] === r.ref).length,
      falseAccept: known.filter(r => r[method] === 'accept' && r.ref === 'reject').length,
      falseReject: known.filter(r => r[method] === 'reject' && r.ref === 'accept').length,
      pending: rows.filter(r => r[method] === 'pending').length,
      timed: 0, medianSeconds: null
    });
    assert.deepEqual(evaluate(csv), {
      cases: 2, known: known.length, unknown: 2 - known.length,
      accepted: known.filter(r=>r.ref==='accept').length, rejected:known.filter(r=>r.ref==='reject').length,
      methods: {usual: counts('usual'), direct: counts('direct'), full: counts('full')},
      fullVsDirect: oracle(rows, 'direct'), fullVsUsual: oracle(rows, 'usual')
    }, csv);
  }
});

test('timers include pending and unknown cases, skip blanks and keep zero', () => {
  const decisions = [
    'A,accept,accept,reject,pending', 'a,reject,accept,pending,reject',
    '001,unknown,pending,reject,accept', '1,unknown,pending,pending,pending'
  ];
  const times = ['1,20,2,', 'A,2.5,,', '"001",0,17,', 'a,10,1.5,'];
  const result = evaluate('\uFEFF' + [HEADER, ...decisions].join('\r\n'),
    [TIMES, ...times].join('\r\n') + '\r\n');
  assert.deepEqual(result, {
    cases: 4, known: 2, unknown: 2, accepted:1, rejected:1,
    methods: {
      usual: {correct: 1, falseAccept: 1, falseReject: 0, pending: 2, timed: 4, medianSeconds: 6.25},
      direct: {correct: 0, falseAccept: 0, falseReject: 1, pending: 2, timed: 3, medianSeconds: 2},
      full: {correct: 1, falseAccept: 0, falseReject: 0, pending: 2, timed: 0, medianSeconds: null}
    },
    fullVsDirect: {timedPairs:0, medianSecondsDifference:null, gains: 1, losses: 0, delta: 0.5, lower: 0, upper: 0.5},
    fullVsUsual: {timedPairs:0, medianSecondsDifference:null, gains: 1, losses: 1, delta: 0, lower: 0, upper: 0.25}
  });
  assert.deepEqual(evaluate([HEADER, ...decisions.reverse()].join('\n'),
    [TIMES, ...times.reverse()].join('\n')), result);
});

const TWO = HEADER + '\nC1,accept,accept,reject,pending\nC2,unknown,pending,accept,reject';
function rejects(csv, times, code) {
  assert.throws(() => evaluate(csv, times), err =>
    err.constructor === Error && err.message === code);
}

test('decision table rejects malformed rows, invalid vocabulary and unsafe or repeated codes', () => {
  rejects('', undefined, 'CSV_EMPTY');
  rejects(HEADER, undefined, 'CSV_EMPTY');
  rejects(TWO.replace('Direct,Full', 'Full,Direct'), undefined, 'CSV_HEADER');
  rejects(TWO + ',extra', undefined, 'CSV_BAD');
  rejects(TWO.replace(',pending\n', '\n'), undefined, 'CSV_BAD');
  rejects(TWO.replace('C2', 'C1'), undefined, 'CSV_DUPLICATE');
  for (const code of ['', ' C2', 'C2 ', 'Cπ', '=C2', 'C/2', 'x'.repeat(65)]) {
    rejects(TWO.replace('C2', code), undefined, 'PAIRED_CASE');
  }
  for (const ref of ['', 'pending', 'Reject', 'unknown ']) {
    rejects(TWO.replace('unknown', ref), undefined, 'PAIRED_REFERENCE');
  }
  for (const field of [2, 3, 4]) for (const value of ['', 'unknown', 'ACCEPT', 'pending ']) {
    const row = ['C1', 'unknown', 'accept', 'reject', 'pending'];
    row[field] = value;
    rejects(HEADER + '\n' + row.join(','), undefined, 'PAIRED_DECISION');
  }
});

test('time table requires the same exact case set once, even when all times are absent', () => {
  const blank = TIMES + '\nC2,,,\nC1,,,';
  assert.deepEqual(evaluate(TWO, blank), evaluate(TWO));
  rejects(TWO, '', 'CSV_EMPTY');
  rejects(TWO, TIMES, 'CSV_EMPTY');
  rejects(TWO, blank.replace('Usual,Direct', 'Direct,Usual'), 'CSV_HEADER');
  rejects(TWO, blank + ',', 'CSV_BAD');
  rejects(TWO, blank.slice(0, -1), 'CSV_BAD');
  rejects(TWO, blank.replace('C2', 'C1'), 'CSV_DUPLICATE');
  rejects(TWO, blank.replace('C2', 'C 2'), 'PAIRED_CASE');
  for (const rows of ['C1,,,', 'C1,,,\nC2,,,\nC3,,,', 'C1,,,\nc2,,,', 'C1,,,\nC3,,,']) {
    rejects(TWO, TIMES + '\n' + rows, 'PAIRED_ALIGNMENT');
  }
});

test('timers reject signed, non-decimal, non-finite and underflowing values in every column', () => {
  for (const value of ['-1', '+2', '1e3', '0x10', ' ', '1.2 ', 'NaN', 'Infinity',
    '9'.repeat(400), '0.' + '0'.repeat(400) + '1']) {
    for (const field of [1, 2, 3]) {
      const row = ['C2', '', '', ''];
      row[field] = value;
      rejects(TWO, TIMES + '\nC1,,,\n' + row.join(','), 'PAIRED_TIME');
    }
  }
  const large = '1' + '0'.repeat(308);
  const result = evaluate(TWO, TIMES + '\nC2,,,' + large + '\nC1,,,' + large);
  assert.equal(result.methods.full.medianSeconds, 1e308);
  assert.equal(result.methods.full.timed, 2);
});
