'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
require('../csv.js');
require('../graph.js');
require('../paths.js'); require('../scope.js'); require('../paircheck.js');require('../provenance.js'); require('../folds.js');
require('../audit.js');

// Four different, complete 1 x 1 RGB PNGs. Every read returns fresh bytes.
const png = [
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg4GIFAAAdABAbOYUYAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOw4WIFAADRAEw5/LZEAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOo4GIFAAGFAIitTrETAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGPYwsUKAAI5AMQ0f+35AAAAAElFTkSuQmCC'
].map(s => Uint8Array.from(Buffer.from(s, 'base64')));

function file(name, bytes) {
  return { name, size: bytes.length, read: async () => bytes.slice() };
}

// Each row specifies a basename, ID, outcome, partition and image contents.
// The three inputs deliberately use different orders to exercise the filename join.
function inputs(rows) {
  const labels = ['Image Name,Patient,Label,Quality Score,'];
  const splits = ['Image Name,Split'];
  for (const [name, id, label] of rows) labels.push([name, id, label, '5.5', ''].join(','));
  for (const [name, , , split] of rows.slice().reverse()) splits.push([name, split].join(','));
  const files = rows.map(([name, , , , bytes]) => file(name, bytes));
  files.push(files.shift());
  return {
    labelsText: '\uFEFF' + labels.join('\r\n') + '\r\n',
    splitText: splits.join('\n') + '\n',
    files
  };
}

const clean = [
  ['synthetic-a.png', '007', 'GON+', 'train', png[0]],
  ['synthetic-b.png', '7', 'GON-', 'test', png[1]],
  ['synthetic-c.png', 'test-id-c', 'GON+', 'val', png[2]],
  ['synthetic-d.png', 'test-id-d', 'GON-', 'excluded', png[3]]
];

async function run(input) {
  const result = await globalThis.HQAudit.run(input);
  const { report, details } = result;
  assert.equal(report.source, 'local');
  assert.equal(report.version, '2.0.0');
  assert.equal(report.dataset, 'OTHER');
  assert.ok(Array.isArray(report.reasons));
  assert.equal(details.length, input.files.length);
  assert.equal(report.summary.files, input.files.length);
  const json = JSON.stringify(report);
  assert.doesNotMatch(json, /synthetic-|test-id-|[a-f0-9]{64}/i);
  return result;
}

test('CLEAR joins by basename, keeps string IDs distinct, and recognizes val', async () => {
  const args = inputs(clean);
  const updates = [];
  args.onProgress = (done, total) => updates.push([done, total]);
  const { report, details } = await run(args);
  assert.equal(report.status, 'CLEAR');
  const s = report.summary;
  assert.deepEqual([s.ids, s.groups, s.uniqueHashes, s.duplicateSets], [4, 4, 4, 0]);
  assert.deepEqual(s.formats, { JPEG: 0, PNG: 4, OTHER: 0 });
  assert.equal(s.extensionMismatches, 0);
  assert.deepEqual(s.split.counts, { train: 1, validation: 1, test: 1, excluded: 1 });
  assert.deepEqual(s.split.pairs.map(p => [p.a, p.b]), [
    ['train', 'validation'], ['train', 'test'], ['validation', 'test']
  ]);
  assert.deepEqual(details.map(d => d.name), clean.map(row => row[0]));
  assert.ok(details.every(d => d.representative && !d.crossSplit && !d.conflict));
  assert.deepEqual(updates[updates.length - 1], [4, 4]);
});

test('NO_SPLIT describes the inventory without inferring any assignment', async () => {
  const { report, details } = await run({ ...inputs(clean), splitText: null });
  assert.equal(report.status, 'NO_SPLIT');
  assert.equal(report.summary.split, null);
  assert.ok(details.every(d => d.crossSplit === null && d.hashAcross === null && d.idAcross === null));
});

test('REVIEW counts a within-train copy once and chooses the lexical representative', async () => {
  const { report, details } = await run(inputs([
    ['synthetic-z.png', 'test-id-a', 'GON+', 'train', png[0]],
    ['synthetic-a.png', 'test-id-a', 'GON+', 'train', png[0]],
    ['synthetic-b.png', 'test-id-b', 'GON-', 'test', png[1]]
  ]));
  assert.equal(report.status, 'REVIEW');
  const s = report.summary;
  assert.deepEqual([s.uniqueHashes, s.duplicateSets, s.extraCopies, s.crossIdSets], [2, 1, 1, 0]);
  assert.deepEqual(s.split.withinCopies, { train: 1, validation: 0, test: 0 });
  assert.equal(s.split.crossGroups, 0);
  assert.deepEqual(details.map(d => d.representative), [false, true, true]);
  assert.deepEqual(details.map(d => d.duplicate), [true, true, false]);
});

test('BLOCK detects repeated test content across IDs and outranks within-test copies', async () => {
  const { report } = await run(inputs([
    ['synthetic-a.png', 'test-id-a', 'GON+', 'train', png[0]],
    ['synthetic-b.png', 'test-id-b', 'GON+', 'test', png[0]],
    ['synthetic-c.png', 'test-id-b', 'GON+', 'test', png[0]],
    ['synthetic-d.png', 'test-id-d', 'GON-', 'train', png[3]]
  ]));
  assert.equal(report.status, 'BLOCK');
  const s = report.summary.split;
  assert.deepEqual([s.crossIds, s.crossHashes, s.crossGroups], [0, 1, 1]);
  assert.equal(s.pairs.length, 1);
  assert.equal(s.pairs[0].bSharedFiles, 2);
  assert.equal(s.testFilesSeenInTrain, 2);
  assert.equal(s.withinCopies.test, 1);
});

test('BLOCK detects a shared ID without any shared hash', async () => {
  const { report } = await run(inputs([
    ['synthetic-a.png', 'test-id-a', 'GON+', 'train', png[0]],
    ['synthetic-b.png', 'test-id-a', 'GON+', 'test', png[1]],
    ['synthetic-c.png', 'test-id-c', 'GON-', 'train', png[2]]
  ]));
  assert.equal(report.status, 'BLOCK');
  const s = report.summary.split;
  assert.deepEqual([s.crossIds, s.crossHashes, s.crossGroups, s.testFilesSeenInTrain], [1, 0, 1, 0]);
});

test('BLOCK retains the link formed solely by two excluded copies', async () => {
  const { report, details } = await run(inputs([
    ['synthetic-a.png', 'test-id-a', 'GON+', 'train', png[0]],
    ['synthetic-b.png', 'test-id-a', 'GON+', 'excluded', png[1]],
    ['synthetic-c.png', 'test-id-b', 'GON+', 'excluded', png[1]],
    ['synthetic-d.png', 'test-id-b', 'GON+', 'test', png[2]],
    ['synthetic-e.png', 'test-id-c', 'GON-', 'test', png[3]]
  ]));
  assert.equal(report.status, 'BLOCK');
  const s = report.summary;
  assert.deepEqual([s.groups, s.linkedGroups, s.crossIdSets], [2, 1, 1]);
  assert.deepEqual([s.split.crossIds, s.split.crossHashes, s.split.crossGroups], [0, 0, 1]);
  assert.equal(s.split.testFilesSeenInTrain, 0);
  assert.equal(s.split.counts.excluded, 2);
  assert.equal(s.split.pairs[0].groups, 1);
  assert.deepEqual(details.map(d => d.crossSplit), [true, true, true, true, false]);
  assert.ok(details.every(d => !d.hashAcross && !d.idAcross));
});

test('BLOCK catches conflicting outcomes even within a single partition', async () => {
  const { report, details } = await run(inputs([
    ['synthetic-a.png', 'test-id-a', 'GON+', 'train', png[0]],
    ['synthetic-b.png', 'test-id-b', 'GON-', 'train', png[0]],
    ['synthetic-c.png', 'test-id-c', 'GON+', 'test', png[2]]
  ]));
  const s = report.summary;
  assert.equal(report.status, 'BLOCK');
  assert.deepEqual([s.conflictHashes, s.conflictIds, s.conflictGroups], [1, 0, 1]);
  assert.equal(s.split.crossGroups, 0);
  assert.deepEqual(details.map(d => d.conflict), [true, true, false]);
});

test('BLOCK inspects file contents instead of trusting a PNG extension', async () => {
  const args = inputs(clean);
  args.files[0] = file(args.files[0].name, new Uint8Array(64).fill(42));
  const { report } = await run(args);
  assert.equal(report.status, 'BLOCK');
  assert.deepEqual(report.summary.formats, { JPEG: 0, PNG: 3, OTHER: 1 });
});

test('genuine PNG under a jpg name is recognized as PNG with an extension mismatch', async () => {
  const rows = clean.map(row => row.slice());
  rows[0][0] = 'synthetic-a.jpg';
  const { report } = await run(inputs(rows));
  assert.equal(report.summary.formats.PNG, 4);
  assert.equal(report.summary.extensionMismatches, 1);
});

const invalid = [
  ['a missing active image', x => { x.files.pop(); }],
  ['a missing explicitly excluded image', x => { x.files = x.files.filter(f => f.name !== clean[3][0]); }],
  ['an unlabelled extra image', x => { x.files.push(file('synthetic-extra.png', png[1])); }],
  ['a repeated filename replacing another file', x => { x.files[1] = file(x.files[0].name, png[3]); }],
  ['a missing assignment', x => { x.splitText = x.splitText.replace('synthetic-b.png,test\n', ''); }],
  ['an omitted exclusion', x => { x.splitText = x.splitText.replace('synthetic-d.png,excluded\n', ''); }],
  ['an extra assignment', x => { x.splitText += 'synthetic-extra.png,excluded\n'; }],
  ['a wrong filename at the same assignment count', x => {
    x.splitText = x.splitText.replace('synthetic-b.png', 'synthetic-extra.png');
  }],
  ['a missing label without splits', x => {
    x.splitText = null;
    x.labelsText = x.labelsText.replace('synthetic-a.png,007,GON+,5.5,\r\n', '');
  }],
  ['an empty split file presented as assignments', x => { x.splitText = ''; }]
];

for (const [scenario, change] of invalid) {
  test('audit rejects ' + scenario, async () => {
    const args = inputs(clean);
    change(args);
    await assert.rejects(async () => globalThis.HQAudit.run(args), Error);
  });
}
