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

// The first two files share bytes across two distinct numeric-looking IDs.
// The third subject and capture differ from theirs only by leading zeroes.
const names = ['canaryA83, "Δ".png', 'canaryB83 e\u0301.png', 'canaryC83 (2).png',
  'canaryD83 #7.png', 'canaryE83 [x].png'];
const ids = ['00073916285', '73916285', 'opaqueP81', 'opaqueQ82', 'opaqueQ82'];
const subjects = ['89076542', '89076542', '00089076542', 'subjectK83', 'subjectK83'];
const captures = ['61247953', '61247953', '00061247953', 'captureJ84', 'captureJ85'];
const bytes = [1, 1, 2, 3, 4].map(n => Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10, n));
const hashes = bytes.map(b => createHash('sha256').update(b).digest('hex'));

function csv(columns, fields, reverse = false) {
  const lines = names.map((name, i) => ['"' + name.replaceAll('"', '""') + '"', ...fields(i)].join(','));
  return ['Image Name,' + columns, ...(reverse ? lines.reverse() : lines)].join('\r\n');
}

const plain = csv('Patient', i => [ids[i]]);
const labeled = csv('Patient,Label', i => [ids[i], i === 2 ? 'GON-' : 'GON+']);
const reference = csv('Subject,Capture', i => [subjects[i], captures[i]], true);
const before = csv('Split', i => [['train', 'test', 'val', 'train', 'excluded'][i]], true);
const after = csv('Split', i => [['train', 'train', 'val', 'test', 'excluded'][i]]);

function audit(labelsText, splitText = null) {
  const files = names.map((name, i) => ({
    name, size: bytes[i].length, read: async () => bytes[i].slice()
  })).reverse();
  return HQAudit.run({labelsText, files, splitText});
}

// Check JSON keys as well as values, including escaped quotes inside filenames.
// Match only the actual fixture values and derived digests, never counts or field names.
function assertAbsent(surface, value, tokens) {
  assert.ok(value && typeof value === 'object', surface + ' is missing');
  const json = JSON.stringify(value).toLowerCase();
  for (const token of new Set(tokens)) {
    const encoded = JSON.stringify(token).slice(1, -1).toLowerCase();
    assert.ok(!json.includes(encoded), surface + ' leaked a private fixture value');
  }
}

test('two-column metadata preserves exact opaque keys without fabricating labels', () => {
  assert.deepEqual(HQCSV.records('\uFEFF' + plain + '\r\n'), [
    ['Image Name', 'Patient'], ...names.map((name, i) => [name, ids[i]])
  ]);
  assert.deepEqual(HQCSV.labels(plain), names.map((name, i) => ({
    name, id: ids[i], label: null, quality: null
  })));
  assert.equal(HQCSV.splits(before).get(names[0]), 'train');
  assert.equal(HQCSV.splits(before).get(names[2]), 'validation');
  assert.throws(() => HQCSV.labels('Image Name,Patient,Label\nx.png,opaqueP81,'), {message: 'CSV_LABEL'});
  assert.throws(() => HQCSV.labels(plain + ',GON+'), {message: 'CSV_BAD'});
  assert.throws(() => HQCSV.labels('Image Name,Patient\nx.png,'), {message: 'CSV_ID'});
});

test('inventory alone cannot assert absence of cross-partition overlap', async () => {
  for (const labelsText of [plain, labeled]) {
    const {report, details} = await audit(labelsText);
    assert.equal(report.status, 'NO_SPLIT');
    assert.equal(report.labelsProvided, labelsText === labeled);
    assert.equal(report.summary.ids, 4);
    assert.equal(report.summary.split, null);
    assert.equal(report.connectivity, null);
    assert.equal(report.scopeAnalysis, null);
    assert.equal(details.length, names.length);
    for (const row of details) {
      for (const key of ['split', 'crossSplit', 'hashAcross', 'idAcross']) assert.equal(row[key], null, key);
    }
    assertAbsent('inventory report', report, [...names, ...ids, ...hashes]);
  }
});

for (const labelsText of [plain, labeled]) {
  test('aggregate JSON stays private ' + (labelsText === plain ? 'without labels' : 'with labels'), async () => {
    const first = await audit(labelsText, before);
    const second = first.compare(after);
    const checks = [first.provenance(reference), second.provenance(reference)];
    const folds = HQFolds.check([first, second]);
    const changes = HQChanges.compare(first.details, second.details);
    const digests = await Promise.all([first, second].map(r => HQChanges.fingerprint(r.details)));
    assert.notEqual(digests[0], digests[1]);

    // Exercise populated paths, local flags and anomalies so a misplaced detail list is observable.
    assert.equal(first.report.status, 'BLOCK');
    assert.equal(first.report.summary.split.crossIds, 0);
    assert.equal(first.report.summary.split.crossHashes, 1);
    assert.equal(first.report.connectivity.pairs.find(p => p.a === 'train' && p.b === 'test').groups, 1);
    assert.equal(first.report.scopeAnalysis.tiers[0].files, 1);
    assert.equal(checks[0].summary.status, 'OVERLAP');
    assert.equal(checks[1].summary.status, 'NO_OVERLAP_FOUND');
    assert.equal(changes.summary.changed, 2);
    assert.ok(folds.details.some(row => row.name));
    assert.deepEqual(first.details.map(row => row.name).sort(), [...names].sort());

    const codes = first.details.flatMap(row => [row.group, row.duplicateClass]).filter(Boolean);
    const confidential = [...ids, ...hashes, ...subjects, ...captures, ...digests];
    const privateValues = [...confidential, ...names, ...codes];
    for (const [i, result] of [first, second].entries()) {
      assert.equal(result.report.labelsProvided, labelsText === labeled);
      assertAbsent('audit ' + i, result.report, privateValues);
      assertAbsent('connectivity ' + i, result.report.connectivity, privateValues);
      assertAbsent('scope ' + i, result.report.scopeAnalysis, privateValues);
      assertAbsent('reference ' + i, checks[i].summary, privateValues);
      assertAbsent('local audit details ' + i, result.details, confidential);
      assertAbsent('local reference details ' + i, checks[i].details, confidential);
    }
    assertAbsent('folds', folds.summary, privateValues);
    assertAbsent('changes', changes.summary, privateValues);
    assertAbsent('local fold details', folds.details, confidential);
    assertAbsent('local change details', changes.details, confidential);
  });
}
