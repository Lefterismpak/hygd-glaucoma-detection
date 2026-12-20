'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
require('../csv.js');
require('../graph.js');
require('../paths.js');
require('../scope.js');
require('../paircheck.js');require('../provenance.js');
require('../changes.js');
require('../folds.js');
require('../audit.js');

const code = {message: /^[A-Z][A-Z_0-9]*$/};

// Each string assigns one partition per file. Use one held audit for all
// comparisons. The synthetic bytes exercise signature screening only.
async function inventory(names, ids = [], contents = []) {
  const csvName = name => '"' + name.replaceAll('"', '""') + '"';
  const labels = names.map((name, i) => csvName(name) + ',private-id-' + (ids[i] ?? i) + ',GON+');
  const files = names.map((name, i) => ({
    name, size: 9,
    read: async () => contents[i] === null ? new Uint8Array(9) :
      Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10, contents[i] ?? i)
  }));
  const base = await HQAudit.run({labelsText: ['Image Name,Patient,Label', ...labels].join('\n'), files});
  const partitions = {R: 'train', V: 'val', T: 'test', X: 'excluded'};
  function fold(roles) {
    assert.equal(roles.length, names.length);
    const rows = names.map((name, i) => csvName(name) + ',' + partitions[roles[i]]);
    return base.compare(['Image Name,Split', ...rows.reverse()].join('\n'));
  }
  return {base, fold};
}

test('equal test and validation counts can hide different members', async () => {
  const {fold} = await inventory(['z.png', 'a.png', 'c.png', 'b.png', 'k.png', 'd.png', 'e.png', 'f.png']);
  const before = fold('TVRRXXTR').details;
  const after = fold('VTXXRTXR').details;
  const result = HQChanges.compare(before, after.toReversed());
  assert.deepEqual(result, HQChanges.compare(before.toReversed(), after));
  const {transitions, ...counts} = result.summary;
  assert.deepEqual(counts, {
    testLocked: false, validationLocked: false, changed: 7,
    testAdded: 2, testRemoved: 2, validationAdded: 1, validationRemoved: 1,
    newlyExcluded: 3, restored: 2
  });
  assert.deepEqual(transitions.map(t => [t.from, t.to, t.count]).sort(), [
    ['excluded', 'test', 1], ['excluded', 'train', 1], ['test', 'excluded', 1],
    ['test', 'validation', 1], ['train', 'excluded', 2], ['validation', 'test', 1]
  ]);
  assert.deepEqual(result.details, [
    {name: 'a.png', from: 'validation', to: 'test'},
    {name: 'b.png', from: 'train', to: 'excluded'},
    {name: 'c.png', from: 'train', to: 'excluded'},
    {name: 'd.png', from: 'excluded', to: 'test'},
    {name: 'e.png', from: 'test', to: 'excluded'},
    {name: 'k.png', from: 'excluded', to: 'train'},
    {name: 'z.png', from: 'test', to: 'validation'}
  ]);
});

test('test and validation locks are independent and ignore row order', async () => {
  const {fold} = await inventory(['a.png', 'b.png', 'c.png', 'd.png']);
  const before = fold('TVRR').details;
  for (const [roles, testLocked, validationLocked] of [
    ['TVRR', true, true], ['TVRX', true, true], ['TRVR', true, false], ['RVTR', false, true]
  ]) {
    const {summary, details} = HQChanges.compare(before, fold(roles).details.toReversed());
    assert.equal(summary.testLocked, testLocked);
    assert.equal(summary.validationLocked, validationLocked);
    if (roles === 'TVRR') {
      assert.equal(summary.changed, 0);
      assert.deepEqual(summary.transitions, []);
      assert.deepEqual(details, []);
    }
  }
});

test('local digest uses exact UTF-16 name order and compact UTF-8 JSON, including exclusions', async () => {
  const {fold} = await inventory(['\uE000.png', 'a,".png', '\u{10000}.png', 'Z.png', 'e\u0301.png']);
  const rows = fold('XTVRR').details;
  const vector = [
    ['Z.png', 'train'], ['a,".png', 'test'], ['e\u0301.png', 'train'],
    ['\u{10000}.png', 'validation'], ['\uE000.png', 'excluded']
  ];
  const expected = createHash('sha256').update(JSON.stringify(vector), 'utf8').digest('hex');
  assert.equal(await HQChanges.fingerprint(rows), expected);
  assert.equal(await HQChanges.fingerprint(rows.toReversed()), expected);
  assert.notEqual(await HQChanges.fingerprint(fold('RTVRR').details), expected);
});

test('controls reject missing assignments, duplicate names and mismatched inventories safely', async () => {
  const {base, fold} = await inventory(['private-a.png', 'private-b.png', 'private-c.png']);
  const first = fold('TRR'), second = fold('RTT');
  const rows = second.details;
  const replace = patch => [{...rows[0], ...patch}, ...rows.slice(1)];
  const invalid = [
    [], base.details, replace({group: null}), replace({split: 'private-value'}),
    replace({name: rows[1].name}), replace({split: null})
  ];
  for (const details of invalid) {
    await assert.rejects(() => HQChanges.fingerprint(details), code);
  }
  for (const details of [...invalid, rows.slice(1), replace({group: rows[1].group}),
    replace({name: 'private-unrelated.png'})]) {
    assert.throws(() => HQChanges.compare(first.details, details), code);
    assert.throws(() => HQChanges.compare(details, first.details), code);
    assert.throws(() => HQFolds.check([first, {report: second.report, details}]), code);
  }
  assert.throws(() => HQFolds.check([base, second]), code);
  for (const split of ['train', 'test']) {
    const details = rows.map(row => ({...row, split}));
    assert.throws(() => HQFolds.check([first, {report: second.report, details}]), code);
  }
});

test('folds count a group once per test and ignore stable exclusions even inside active groups', async () => {
  const {fold} = await inventory(['a.png', 'b.png', 'c.png', 'd.png', 'e.png', 'f.png'], [1, 1, 2, 3, 1, 4]);
  const folds = ['TTRVXX', 'VVTRXX', 'RRVTXX'].map(fold);
  const result = HQFolds.check(folds);
  assert.deepEqual(result, {
    summary: {
      version:'2.0.0',dataset:'OTHER',labelsProvided:true,
      status: 'CLEAR', folds: 3, activeGroups: 3, neverTestedGroups: 0, repeatedGroups: 0,
      neverTestedFiles: 0, repeatedFiles: 0, unstableExclusions: 0, reasons: [],
      perFold: [
        {index: 1, status: 'CLEAR', testFiles: 2, testGroups: 1},
        {index: 2, status: 'CLEAR', testFiles: 1, testGroups: 1},
        {index: 3, status: 'CLEAR', testFiles: 1, testGroups: 1}
      ]
    },
    details: []
  });
  const shuffled = {report: folds[1].report, details: folds[1].details.toReversed()};
  assert.deepEqual(HQFolds.check([folds[0], shuffled, folds[2]]), result);
});

test('repeating a test three times counts each offending file and group once', async () => {
  const {fold} = await inventory(['private-a.png', 'private-b.png', 'private-c.png', 'private-d.png'], [1, 1, 2, 3]);
  const audits = ['TTRV', 'TTRV', 'TTRV'].map(fold);
  const result = HQFolds.check(audits);
  const reordered = audits.map(({report, details}) => ({report, details: details.toReversed()}));
  assert.deepEqual(HQFolds.check(reordered), result);
  const s = result.summary;
  assert.equal(s.status, 'BLOCK');
  assert.ok(s.perFold.every(f => f.status === 'CLEAR'));
  assert.deepEqual([s.repeatedGroups, s.repeatedFiles, s.neverTestedGroups, s.neverTestedFiles], [1, 2, 2, 2]);
  assert.ok(result.details.length);
  assert.doesNotMatch(JSON.stringify(s), /private-|\.png|G\d{6}|[a-f0-9]{64}/i);
  assert.doesNotMatch(JSON.stringify(result.details), /private-id-|[a-f0-9]{64}/i);
});

test('unstable exclusions count distinct files active in any fold, including validation-only files', async () => {
  const {fold} = await inventory(['a.png', 'b.png', 'c.png', 'd.png', 'e.png', 'f.png']);
  const audits = ['TRRXTX', 'RTRVXX', 'RRTVXX'].map(fold);
  for (const order of [audits, audits.toReversed()]) {
    const {summary: s} = HQFolds.check(order);
    assert.equal(s.status, 'BLOCK');
    assert.equal(s.activeGroups, 5);
    assert.equal(s.unstableExclusions, 2);
    assert.deepEqual([s.neverTestedFiles, s.neverTestedGroups, s.repeatedFiles, s.repeatedGroups], [1, 1, 0, 0]);
  }
  const onlyInstability = HQFolds.check(['TRRXTX', 'RTRTXX', 'RRTVXX'].map(fold)).summary;
  assert.equal(onlyInstability.neverTestedFiles, 0);
  assert.equal(onlyInstability.status, 'BLOCK');
});

test('testing every file once cannot excuse testing one group in different folds', async () => {
  const {fold} = await inventory(['a.png', 'b.png', 'c.png', 'd.png'], [1, 1, 2, 3]);
  const {summary: s} = HQFolds.check(['TXTR', 'XTRT'].map(fold));
  assert.ok(s.perFold.every(f => f.status === 'CLEAR'));
  assert.equal(s.status, 'BLOCK');
  assert.deepEqual([s.neverTestedFiles, s.repeatedFiles, s.repeatedGroups], [0, 0, 1]);
});

test('complete test coverage retains fold reviews and blocks, including train-validation crossings', async () => {
  const {fold} = await inventory(['a.png', 'b.png', 'c.png'], [1, 1, 2], [1, 1, 2]);
  const first = fold('TTR');
  const review = HQFolds.check([first, fold('RRT')]).summary;
  assert.equal(review.status, 'REVIEW');
  assert.ok(review.reasons.length);
  const blocked = HQFolds.check([first, fold('RVT')]).summary;
  assert.deepEqual(blocked.perFold.map(f => f.status), ['REVIEW', 'BLOCK']);
  assert.deepEqual([blocked.neverTestedFiles, blocked.repeatedFiles, blocked.repeatedGroups, blocked.unstableExclusions], [0, 0, 0, 0]);
  assert.equal(blocked.status, 'BLOCK');
});

test('a blocked file header propagates even with perfect group coverage and no crossings', async () => {
  const {fold} = await inventory(['a.png', 'b.png'], [], [null, 1]);
  const audits = ['TR', 'RT'].map(fold);
  assert.ok(audits.every(a => a.report.status === 'BLOCK' && a.report.summary.split.crossGroups === 0));
  const {summary} = HQFolds.check(audits);
  assert.equal(summary.status, 'BLOCK');
  assert.ok(summary.perFold.every(f => f.status === 'BLOCK'));
  assert.ok(summary.reasons.length);
});

test('planned folds accept 2 through 20 audits inclusive', async () => {
  const names = Array.from({length: 20}, (_, i) => 'synthetic-' + i + '.png');
  const {fold} = await inventory(names);
  const audits = names.map((_, i) => fold('R'.repeat(i) + 'T' + 'R'.repeat(19 - i)));
  assert.equal(HQFolds.check(audits).summary.status, 'CLEAR');
  for (const invalid of [[], [audits[0]], [...audits, audits[0]]]) {
    assert.throws(() => HQFolds.check(invalid), code);
  }
});
