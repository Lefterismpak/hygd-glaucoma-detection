'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { spawnSync } = require('node:child_process');

const cli = path.resolve(__dirname, '../cli.cjs');
const tiny = path.resolve(__dirname, '../examples/tiny');
const grouped = path.join(tiny, '03-grouped.csv');
const blocked = path.join(tiny, '02-excluded.csv');
const root = ['--root', tiny];
const proposed = [...root, '--split', grouped];
const decisions = 'Case,Reference,Usual,Direct,Full\n' +
  'ProbeCase1,reject,accept,reject,reject\nProbeCase2,accept,reject,reject,accept\n';
const timing = 'Case,Usual,Direct,Full\nProbeCase2,6,,7\nProbeCase1,3,4,5\n';

function run(expected, ...args) {
  const cmd = spawnSync(process.execPath, [cli, ...args], {encoding: 'utf8', timeout: 15000});
  assert.ifError(cmd.error);
  assert.equal(cmd.signal, null);
  assert.doesNotMatch(cmd.stdout + cmd.stderr,
    /Probe(?:Case|ID|Subject|Capture|File)|\.png|[ΑΒΓ]|[a-f0-9]{64}|"details"|"paths"|G\d{6}|splitqc-probe-/i);
  assert.equal(cmd.status, expected, args.join(' ') + '\n' + cmd.stderr);
  if (expected === 2) {
    assert.equal(cmd.stdout, '');
    assert.match(cmd.stderr, /\b[A-Z][A-Z_0-9]{2,}\b/);
    assert.doesNotMatch(cmd.stderr, /\.csv|[\\/]|\n\s+at /);
    return;
  }
  assert.equal(cmd.stderr, '');
  return args.includes('--help') ? cmd.stdout : JSON.parse(cmd.stdout);
}

function fixture(t) {
  const dir = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), 'splitqc-probe-'));
  t.after(() => fs.rmSync(dir, {recursive: true, force: true}));
  function write(name, text) {
    const file = path.join(dir, name);
    fs.writeFileSync(file, text, {flag: 'wx', mode: 0o600});
    return file;
  }
  const split = (name, a, b, c, d) => write(name + '.csv',
    'Image Name,Split\n' + [a, b, c, d].map((s, i) => 'abcd'[i] + '.png,' + s + '\n').join(''));
  const reference = (name, last) => write(name + '.csv', 'Image Name,Subject,Capture\n' +
    'a.png,ProbeSubject1,ProbeCapture1\nb.png,ProbeSubject1,ProbeCapture1\n' +
    'c.png,ProbeSubject3,ProbeCapture2\nd.png,' + last + '\n');
  return {dir, write, split, reference};
}

test('CLI help lists all supplemental inputs', () => {
  const help = run(0, '--help');
  for (const flag of ['--baseline', '--reference', '--fold', '--paired', '--times']) {
    assert.ok(help.includes(flag), flag);
  }
});

test('CLI compares baseline to proposal, preserving the ordinary audit and both held-out sets', t => {
  const {split, reference} = fixture(t);
  const old = split('old', 'train', 'excluded', 'excluded', 'test');
  const complete = reference('complete', 'ProbeSubject2,ProbeCapture3');
  const out = run(0, ...proposed, '--baseline', old, '--reference', complete);
  assert.deepEqual(Object.keys(out).sort(), ['audit', 'baselineVerified', 'changes', 'reasons', 'reference', 'status']);
  assert.deepEqual(out.audit, run(0, ...proposed));
  assert.equal(out.reference.status, 'NO_OVERLAP_FOUND');
  assert.equal(out.reference.activeRows, 3);
  assert.equal(out.changes.changed, 1);
  assert.equal(out.changes.restored, 1);
  assert.equal(out.changes.testLocked, true);
  assert.equal(out.changes.validationLocked, true);
  assert.deepEqual(out.changes.transitions, [{from: 'excluded', to: 'train', count: 1}]);
});

test('CLI blocks test changes even when both individual audits are clear', t => {
  const old = fixture(t).split('old', 'test', 'excluded', 'test', 'train');
  const out = run(1, ...proposed, '--baseline', old);
  assert.equal(out.audit.status, 'CLEAR');
  assert.equal(out.status, 'BLOCK');
  assert.ok(out.reasons.includes('TEST_CHANGED'));
  assert.equal(out.reference, null);
  assert.equal(out.changes.testLocked, false);
  assert.equal(out.changes.testAdded, 1);
  assert.equal(out.changes.testRemoved, 2);
});

test('CLI blocks validation changes independently of test changes or structural overlap', t => {
  // Give c its own ID so it can be held out without sharing a group with a.
  const {dir, write, split} = fixture(t);
  fs.mkdirSync(path.join(dir, 'Images'));
  for (const name of ['a.png', 'b.png', 'c.png', 'd.png']) {
    fs.copyFileSync(path.join(tiny, 'Images', name), path.join(dir, 'Images', name));
  }
  write('Labels.csv', 'Image Name,Patient,Label\na.png,ProbeID1,GON+\nb.png,ProbeID2,GON+\n' +
    'c.png,ProbeID3,GON+\nd.png,ProbeID4,GON-\n');
  const old = split('old', 'train', 'excluded', 'validation', 'test');
  assert.equal(run(0, '--root', dir, '--split', old).status, 'CLEAR');
  const out = run(1, '--root', dir, '--baseline', old, '--split', grouped);
  assert.equal(out.audit.status, 'CLEAR');
  assert.equal(out.changes.testLocked, true);
  assert.equal(out.changes.validationLocked, false);
  assert.equal(out.changes.validationRemoved, 1);
});

test('CLI reference can block or request review, and cannot downgrade a structural block', t => {
  const {reference} = fixture(t);
  const overlap = reference('shared', 'ProbeSubject1,ProbeCapture3');
  const missing = reference('missing', ',');
  const out = run(1, ...proposed, '--reference', overlap);
  assert.equal(out.audit.status, 'CLEAR');
  assert.equal(out.changes, null);
  assert.equal(out.status, 'BLOCK');
  assert.equal(out.reference.status, 'OVERLAP');
  assert.equal(out.reference.observedOverlapOutsideGroups, true);
  assert.equal(run(4, ...proposed, '--reference', missing).reference.status, 'INDETERMINATE');
  const strong = run(1, ...root, '--split', blocked, '--reference', missing);
  assert.equal(strong.audit.status, 'BLOCK');
  assert.equal(strong.reference.status, 'INDETERMINATE');
  assert.equal(strong.audit.connectivity.viaExcludedGroups, 1);
});

test('CLI repeated --fold checks coverage across individually clear splits and propagates review', t => {
  const {split} = fixture(t);
  const reverse = split('reverse', 'test', 'excluded', 'test', 'train');
  const repeat = split('repeat', 'train', 'excluded', 'train', 'test');
  const out = run(0, ...root, '--fold', grouped, '--fold', reverse);
  assert.deepEqual(Object.keys(out), ['folds']);
  assert.equal(out.folds.status, 'CLEAR');
  assert.equal(out.folds.activeGroups, 2);
  assert.equal(out.folds.folds, 2);
  const bad = run(1, ...root, '--fold', grouped, '--fold', repeat).folds;
  assert.equal(bad.status, 'BLOCK');
  assert.equal(bad.neverTestedGroups, 1);
  assert.equal(bad.repeatedGroups, 1);
  const copies = split('copies', 'train', 'train', 'train', 'test');
  const swapped = split('swapped', 'test', 'test', 'test', 'train');
  assert.equal(run(4, ...root, '--fold', copies, '--fold', swapped).folds.status, 'REVIEW');
});

test('CLI paired evaluation is standalone with optional out-of-order timings and blank seconds', t => {
  const {write} = fixture(t);
  const input = write('decisions.csv', decisions);
  const times = write('timing.csv', timing);
  const out = run(0, '--paired', input);
  assert.deepEqual(Object.keys(out), ['paired']);
  assert.equal(out.paired.cases, 2);
  assert.equal(out.paired.fullVsDirect.delta, 0.5);
  assert.equal(out.paired.fullVsUsual.delta, 1);
  assert.equal(out.paired.methods.full.medianSeconds, null);
  const timed = run(0, '--times', times, '--paired', input).paired;
  assert.equal(timed.methods.usual.medianSeconds, 4.5);
  assert.equal(timed.methods.direct.timed, 1);
  assert.equal(timed.methods.direct.medianSeconds, 4);
  assert.equal(timed.methods.full.medianSeconds, 6);
});

test('CLI rejects incompatible or repeated options and invalid fold counts without a verdict', t => {
  const {write, reference} = fixture(t);
  const paired = ['--paired', write('decisions.csv', decisions)];
  const ref = reference('complete', 'ProbeSubject2,ProbeCapture3');
  const folds = ['--fold', grouped, '--fold', blocked];
  for (const args of [
    [...root, '--baseline', grouped], [...root, '--reference', ref],
    [...proposed, '--baseline', grouped, '--baseline', grouped],
    [...proposed, '--reference', ref, '--reference', ref],
    [...root, '--fold', grouped], [...root, ...Array(21).fill(['--fold', grouped]).flat()],
    [...proposed, ...folds], [...root, ...folds, '--reference', ref],
    [...root, ...folds, '--replay'], [...root, '--times', write('times.csv', timing)],
    [...paired, ...root], [...paired, '--require-hygd'], [...paired, '--replay'],
    [...paired, ...paired], [...proposed, '--reference']
  ]) run(2, ...args);
});

test('CLI lock is opt-in and silently switching the prior CSV cannot pass',t=>{
  const {write}=fixture(t);
  const cmd=spawnSync(process.execPath,[cli,...proposed,'--make-lock'],{encoding:'utf8'});
  assert.equal(cmd.status,0);
  assert.equal(cmd.stderr,'');
  const lock=JSON.parse(cmd.stdout);
  assert.deepEqual(Object.keys(lock).sort(),['assignments','inventory','schema','version']);
  assert.match(lock.inventory,/^[a-f0-9]{64}$/);
  assert.match(lock.assignments,/^[a-f0-9]{64}$/);
  const file=write('private-lock.json',cmd.stdout);
  assert.equal(run(0,...proposed,'--baseline',grouped,'--lock',file).baselineVerified,true);
  run(2,...proposed,'--baseline',blocked,'--lock',file);
  run(2,...proposed,'--lock',file);
  run(2,...proposed,'--baseline',grouped,'--make-lock');
  run(2,...root,'--make-lock');
  run(2,...root,'--fold',grouped,'--fold',blocked,'--make-lock');
  run(2,'--paired',grouped,'--make-lock');
});

test('CLI rejects malformed supplemental data and unsafe paths without echoing input or partial JSON', t => {
  const {dir, write} = fixture(t);
  const paired = write('ProbeFile.csv', decisions);
  const wrong = write('times.csv', timing.replace('ProbeCase1', 'ProbeCase9'));
  const partial = write('partial.csv', 'Image Name,Split\na.png,train\nd.png,test\n');
  const unknown = write('unknown.csv', 'Image Name,Subject,Capture\na.png,ProbeSubject1,ProbeCapture1\n');
  const invalid = write('encoding.csv', Buffer.from([0xff, 0x80]));
  const oversized = write('large.csv', Buffer.alloc(4 * 1024 * 1024 + 1, 0x61));
  const parentSegment = [dir, '..', path.basename(dir), 'ProbeFile.csv'].join(path.sep);
  for (const args of [
    [...proposed, '--baseline', partial], [...proposed, '--reference', unknown],
    [...root, '--fold', grouped, '--fold', partial], ['--paired', paired, '--times', wrong],
    ['--paired', grouped], ['--paired', invalid], ['--paired', oversized],
    ['--paired', parentSegment], ['--paired', path.join(dir, 'ProbeFileMissing.csv')]
  ]) run(2, ...args);
});
