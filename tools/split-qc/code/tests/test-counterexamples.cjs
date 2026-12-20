'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {crc32} = require('node:zlib');
require('../csv.js');
require('../graph.js');
require('../paths.js');
require('../scope.js');
require('../paircheck.js');require('../provenance.js');
require('../audit.js');

// Complete 1 x 1 RGB images, shared with the synthetic audit fixtures.
const [first, second, third] = [
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg4GIFAAAdABAbOYUYAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOw4WIFAADRAEw5/LZEAAAAAElFTkSuQmCC',
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOo4GIFAAGFAIitTrETAAAAAElFTkSuQmCC'
].map(s => Buffer.from(s, 'base64'));

function addComment(png) {
  // Introduce a valid ancillary chunk before IEND, leaving all pixel data intact.
  const body = Buffer.from('tEXtComment\0synthetic');
  const chunk = Buffer.alloc(body.length + 8);
  chunk.writeUInt32BE(body.length - 4);
  body.copy(chunk, 4);
  chunk.writeUInt32BE(crc32(body), 4 + body.length);
  return Buffer.concat([png.subarray(0, -12), chunk, png.subarray(-12)]);
}

function row(key, id, split, bytes, subject, capture) {
  return {name: 'case-' + key + '.png', id: 'local-' + id, split, bytes,
    subject: 'person-' + subject, capture: 'capture-' + capture};
}

function splitText(rows) {
  return ['Image Name,Split', ...rows.map(r => [r.name, r.split].join(','))].join('\n');
}

function audit(rows) {
  const labels = rows.map(r => [r.name, r.id, 'GON+'].join(','));
  const files = rows.map(({name, bytes}) => ({
    name, size: bytes.length, read: async () => Uint8Array.from(bytes)
  }));
  return HQAudit.run({labelsText: ['Image Name,Patient,Label', ...labels].join('\n'),
    splitText: splitText(rows), files});
}

function reference(result, rows) {
  const lines = rows.map(r => [r.name, r.subject, r.capture].join(',')).reverse();
  const csv = ['Image Name,Subject,Capture', ...lines].join('\n');
  const {summary} = result.provenance(csv);
  const aggregate = JSON.stringify({audit: result.report, reference: summary});
  assert.doesNotMatch(aggregate, /case-[a-e]\.png|(?:local|person|capture)-\d+|GON[+-]|[DG]\d{5,6}|[a-f0-9]{64}/i);
  return summary;
}

// The excluded middle ID joins two distinct captures via two exact copies.
// Its two entries could also be misfiled copies belonging to different subjects.
function bridge(testSubject) {
  return [
    row('a', 1, 'train', first, 1, 1),
    row('b', 2, 'excluded', first, 1, 1),
    row('c', 2, 'excluded', second, testSubject, 2),
    row('d', 3, 'test', second, testSubject, 2),
    row('e', 4, 'train', third, 4, 3)
  ];
}

test('one structural block admits opposite independent accounts of the active records', async () => {
  const rows = bridge(1);
  const result = await audit(rows);
  const before = structuredClone(result.report);
  assert.equal(before.status, 'BLOCK');
  assert.deepEqual(before.scopeAnalysis.tiers.map(t => t.files), [0, 0, 1]);
  assert.equal(before.connectivity.viaExcludedGroups, 1);

  const shared = reference(result, rows);
  const separate = reference(result, bridge(3));
  assert.deepEqual([shared.status, shared.confirmedGroups, shared.sharedCaptures], ['OVERLAP', 1, 0]);
  assert.deepEqual([separate.status, separate.unconfirmedGroups], ['NO_OVERLAP_FOUND', 1]);
  assert.deepEqual(result.report, before);

  // The comparison must use its own active rows, even on a held inventory.
  const next = rows.map(r => r.name === 'case-a.png' ? {...r, split: 'excluded'} : r);
  const changed = result.compare(splitText(next));
  assert.equal(reference(changed, rows).status, 'NO_OVERLAP_FOUND');
  assert.deepEqual(reference(result, rows), shared);
});

test('one omitted excluded record hides a crossing with all active records unchanged', async () => {
  const rows = bridge(1);
  const partial = rows.filter(r => r.name !== 'case-c.png');
  const full = await audit(rows);
  const reduced = await audit(partial);
  assert.deepEqual([full.report.status, reduced.report.status], ['BLOCK', 'CLEAR']);
  assert.deepEqual([full, reduced].map(r => r.report.connectivity.viaExcludedGroups), [1, 0]);
  const a = reference(full, rows);
  const b = reference(reduced, partial);
  assert.deepEqual([a.activeRows, b.activeRows, a.sharedSubjects, b.sharedSubjects], [3, 3, 1, 1]);
  assert.deepEqual([a.confirmedGroups, a.missedGroups, b.confirmedGroups, b.missedGroups], [1, 0, 0, 2]);
  assert.equal(b.status, 'OVERLAP');
});

test('a metadata-only change hides a repeated capture under separate supplied IDs', async () => {
  const rows = [row('a', 1, 'train', first, 1, 1), row('b', 2, 'test', first, 1, 1)];
  const exact = await audit(rows);
  const exported = await audit([rows[0], {...rows[1], bytes: addComment(first)}]);
  assert.deepEqual([exact.report.status, exported.report.status], ['BLOCK', 'CLEAR']);
  assert.deepEqual([exact, exported].map(r => r.report.summary.split.crossHashes), [1, 0]);
  const a = reference(exact, rows);
  const b = reference(exported, rows);
  assert.deepEqual([a.sharedCaptures, b.sharedCaptures, a.confirmedGroups, b.missedGroups], [1, 1, 1, 2]);
  assert.equal(b.status, 'OVERLAP');
  assert.equal(b.observedOverlapOutsideGroups, true);
});

test('a clear split can miss two distinct captures of one subject in validation and test', async () => {
  const rows = [
    row('a', 1, 'train', first, 1, 1),
    row('b', 2, 'validation', second, 2, 2),
    row('c', 3, 'test', third, 2, 3)
  ];
  const result = await audit(rows);
  assert.equal(result.report.status, 'CLEAR');
  assert.equal(result.report.summary.split.crossGroups, 0);
  const ref = reference(result, rows);
  assert.deepEqual([ref.status, ref.sharedSubjects, ref.sharedCaptures], ['OVERLAP', 1, 0]);
  assert.deepEqual(ref.pairs.filter(p => p.missedGroups).map(p => [p.a, p.b, p.missedGroups]),
    [['validation', 'test', 2]]);
});
