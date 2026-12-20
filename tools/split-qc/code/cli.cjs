#!/usr/bin/env node
'use strict';

const fs = require('node:fs/promises');
const { constants } = require('node:fs');
const path = require('node:path');

const HELP = [
  'HYGD Split QC 2.0.0 | Offline audit | Node.js 22',
  'Usage: node cli.cjs --root DATASET [--split PROPOSED.csv] [--require-hygd]',
  '       node cli.cjs --root DATASET --split PROPOSED.csv [--baseline PRIOR.csv]',
  '                    [--reference CODES.csv] [--require-hygd]',
  '       node cli.cjs --root DATASET --fold A.csv --fold B.csv [--fold ...] [--require-hygd]',
  '       node cli.cjs --root DATASET --replay',
  '       node cli.cjs --root DATASET --split PRIOR.csv --make-lock',
  '       node cli.cjs --root DATASET --split PROPOSED.csv --baseline PRIOR.csv --lock LOCK.json',
  '       node cli.cjs --paired DECISIONS.csv [--times SECONDS.csv]',
  '       node cli.cjs --help',
  '',
  'DATASET must contain Labels.csv and a flat Images directory.',
  'Use local paths without symlinks or parent (..) segments. Keep inputs unchanged.',
  'Only .DS_Store and Thumbs.db are ignored in Images. CSVs must be UTF-8, max 4 MiB each.',
  '--require-hygd rejects any release mismatch. Inspect the dataset field otherwise.',
  '--replay verifies HYGD v1.1.0 and reconstructs examples. It does not audit your split.',
  '',
  'Each split, baseline or fold must cover every filename once. Header: Image Name,Split',
  'Values: train, validation (or val), test, excluded. Both train and test must be present.',
  '--baseline compares PRIOR to PROPOSED, locking test and validation membership.',
  '--reference checks PROPOSED against independent codes for all files.',
  'Header: Image Name,Subject,Capture. Blank means unknown. Use pseudonyms only.',
  '--fold checks 2 to 20 folds jointly, with fixed exclusions and one test per active group.',
  '',
  '--paired is standalone. Header: Case,Reference,Usual,Direct,Full',
  'Reference: accept, reject, unknown. Decisions: accept, reject, pending.',
  '--times header: Case,Usual,Direct,Full. Use nonnegative seconds or blank for unknown.',
  '',
  'Treat --paired output as private. Small aggregates can reveal individual decisions.',
  'Only --make-lock returns a private baseline fingerprint pair. Store securely.',
  '--lock verifies the same inventory and baseline. A mismatch stops comparison.',
  'Other modes print aggregate JSON only. Errors go to stderr. No files are modified.',
  'With supplements, status is the joint result. audit describes PROPOSED alone.',
  'Exit codes: 0 CLEAR, 1 BLOCK, 2 invalid input or error, 3 NO_SPLIT, 4 REVIEW.',
  'A changed lock or reference OVERLAP exits 1. INDETERMINATE exits 4 unless blocked.',
  'Successful replay, lock generation and paired calculations exit 0 regardless of findings.',
  'CLEAR covers only the checks performed on the supplied data.',
  ''
].join('\n');

const EXIT = new Map([['CLEAR', 0], ['BLOCK', 1], ['NO_SPLIT', 3], ['REVIEW', 4]]);
const SAFE_CODES = new Set([
  'USAGE', 'UNSAFE_PATH', 'INPUT_CHANGED', 'UTF8_INVALID',
  'CSV_BAD', 'CSV_HEADER', 'CSV_EMPTY', 'CSV_NAME', 'CSV_DUPLICATE',
  'CSV_ID', 'CSV_LABEL', 'CSV_QUALITY', 'CSV_SPLIT', 'CSV_LIMIT',
  'FILE_COUNT', 'FILE_DUPLICATE', 'FILE_SELECTION', 'FILE_SIZE', 'FILE_READ',
  'SPLIT_COVERAGE', 'SPLIT_PARTITIONS', 'SPLIT_REQUIRED',
  'CHANGES_INPUT', 'CHANGES_INVENTORY', 'FOLD_COUNT', 'FOLD_AUDIT', 'FOLD_INVENTORY', 'FOLD_PARTITIONS',
  'REFERENCE_INPUT', 'REFERENCE_HEADER', 'REFERENCE_COVERAGE', 'REFERENCE_BAD',
  'REFERENCE_CODE', 'REFERENCE_DUPLICATE', 'PAIRED_CASE', 'PAIRED_ALIGNMENT',
  'PAIRED_DECISION', 'PAIRED_REFERENCE', 'PAIRED_TIME',
  'LOCK_INVALID','LOCK_INVENTORY','LOCK_ASSIGNMENTS','CRYPTO_FAILED',
  'CRYPTO_MISSING', 'AUDIT_FAILURE', 'REPLAY_DATA', 'REPLAY_MISMATCH', 'RELEASE_MISMATCH'
]);
const CSV_LIMIT = 4 * 1024 * 1024;
const IMAGE_LIMIT = 64 * 1024 * 1024;
const STAT = { bigint: true };

function parse(args) {
  const values = new Map(), folds = [];
  const paths = ['--root', '--split', '--baseline', '--reference', '--fold', '--paired', '--times','--lock'];
  for (let i = 0; i < args.length; i++) {
    const key = args[i];
    if (values.has(key)) throw new Error('USAGE');
    if (key === '--require-hygd' || key === '--replay' || key === '--make-lock') {
      values.set(key, true);
      continue;
    }
    const value = args[++i];
    if (!paths.includes(key) || !value || value.startsWith('-')) throw new Error('USAGE');
    if (key === '--fold') folds.push(value);
    else values.set(key, value);
  }

  const paired = values.get('--paired'), times = values.get('--times');
  if (paired) {
    if (folds.length || values.size !== (times ? 2 : 1)) throw new Error('USAGE');
    return {paired, times};
  }
  const root = values.get('--root'), split = values.get('--split');
  const baseline = values.get('--baseline'), reference = values.get('--reference');
  const replay = values.has('--replay'), requireHYGD = values.has('--require-hygd');
  const makeLock=values.has('--make-lock'),lock=values.get('--lock');
  if ((lock&&!baseline) || (makeLock&&(!split||baseline||reference||lock))) throw new Error('USAGE');
  if (!root || times || ((baseline || reference) && !split) || (replay && split) ||
      (folds.length && (folds.length < 2 || folds.length > 20 || split || replay))) {
    throw new Error('USAGE');
  }
  return {root, split, baseline, reference, folds, requireHYGD, replay, makeLock, lock};
}

// Validate caller-selected paths before joining any fixed dataset entries.
async function physicalPath(value) {
  if (value.split(/[\\/]/).includes('..') || value.includes('\uFFFD')) {
    throw new Error('UNSAFE_PATH');
  }
  let absolute = path.resolve(value);
  // macOS exposes its standard temporary directories through these aliases.
  if (process.platform === 'darwin' && /^\/(tmp|var)\//.test(absolute)) {
    const alias = absolute.slice(0, absolute.indexOf('/', 1));
    if (await fs.realpath(alias) === '/private' + alias) absolute = '/private' + absolute;
  }
  let current = path.parse(absolute).root;
  const segments = absolute.slice(current.length).split(path.sep).filter(Boolean);
  for (const segment of segments) {
    current = path.join(current, segment);
    if ((await fs.lstat(current, STAT)).isSymbolicLink()) throw new Error('UNSAFE_PATH');
  }
  return absolute;
}

async function inspect(file, directory = false) {
  const info = await fs.lstat(file, STAT);
  if (info.isSymbolicLink() || !(directory ? info.isDirectory() : info.isFile())) {
    throw new Error('UNSAFE_PATH');
  }
  return info;
}

function unchanged(expected, actual) {
  if (actual.dev !== expected.dev || actual.ino !== expected.ino ||
      actual.size !== expected.size || actual.mtimeNs !== expected.mtimeNs ||
      actual.ctimeNs !== expected.ctimeNs) throw new Error('INPUT_CHANGED');
}

// Bound allocation by the inspected size and check the open descriptor, even
// on platforms without O_NOFOLLOW. The audit never opens a CSV-supplied path.
async function readBytes(file, info) {
  const flags = constants.O_RDONLY | (constants.O_NOFOLLOW || 0) | (constants.O_NONBLOCK || 0);
  const handle = await fs.open(file, flags);
  try {
    unchanged(info, await handle.stat(STAT));
    const data = new Uint8Array(Number(info.size));
    let offset = 0;
    while (offset < data.length) {
      const { bytesRead } = await handle.read(data, offset, data.length - offset, offset);
      if (!bytesRead) throw new Error('INPUT_CHANGED');
      offset += bytesRead;
    }
    unchanged(info, await handle.stat(STAT));
    unchanged(info, await inspect(file));
    return data;
  } finally {
    await handle.close();
  }
}

// Reusing a path (e.g. comparing a split to itself) must not replace its initial snapshot.
function track(inputs, file, info) {
  if (inputs.has(file)) unchanged(inputs.get(file), info);
  else inputs.set(file, info);
}

async function readCsv(value, inputs) {
  const file = await physicalPath(value);
  const info = await inspect(file);
  if (info.size > CSV_LIMIT) throw new Error('CSV_LIMIT');
  track(inputs, file, info);
  const bytes = await readBytes(file, info);
  try {
    return new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(bytes);
  } catch {
    throw new Error('UTF8_INVALID');
  }
}

async function imageFiles(folder, inputs) {
  const files = [];
  for await (const entry of await fs.opendir(folder)) {
    if (entry.isFile() && ['.DS_Store','Thumbs.db'].includes(entry.name)) continue;
    if (files.length >= 10000) throw new Error('FILE_COUNT');
    const name = entry.name;
    if (!entry.isFile() || !name || name === '.' || name === '..' || /[\\/\uFFFD]/.test(name)) {
      throw new Error('UNSAFE_PATH');
    }
    const file = path.join(folder, name);
    const info = await inspect(file);
    if (info.size > IMAGE_LIMIT) throw new Error('FILE_SIZE');
    track(inputs, file, info);
    files.push({ name, size: Number(info.size), read: () => readBytes(file, info) });
  }
  return files.sort((a, b) => a.name < b.name ? -1 : a.name > b.name ? 1 : 0);
}

function exitFor(status) {
  if (!EXIT.has(status)) throw new Error('AUDIT_FAILURE');
  return EXIT.get(status);
}

async function supplemental(audit, baselineText, referenceText, lock) {
  const result = HQAudit.supplement(audit,baselineText,referenceText);
  const output = result.summary;
  output.baselineVerified = lock===null ? null : await HQChanges.verifyLock(result.before,lock);
  return {output,exit:exitFor(output.status)};
}

async function evaluate(options, inputs) {
  const csv = value => readCsv(value, inputs);
  if (options.paired) {
    const decisions = await csv(options.paired);
    const paired = options.times ? HQPaired.evaluate(decisions, await csv(options.times))
      : HQPaired.evaluate(decisions);
    return {output: {paired}, exit: 0};
  }

  const root = await physicalPath(options.root);
  const rootInfo = await inspect(root, true);
  const folder = path.join(root, 'Images');
  const folderInfo = await inspect(folder, true);
  const labelsText = await csv(path.join(root, 'Labels.csv'));
  const primary = options.split || options.folds[0];
  const splitText = primary ? await csv(primary) : null;
  const baselineText = options.baseline ? await csv(options.baseline) : null;
  const referenceText = options.reference ? await csv(options.reference) : null;
  const files = await imageFiles(folder, inputs);
  track(inputs, folder, folderInfo);
  track(inputs, root, rootInfo);
  const audit = await HQAudit.run({labelsText, splitText, files});
  const {report} = audit;
  if ((options.requireHYGD || options.replay) && report.dataset !== 'HYGD-1.1.0') {
    throw new Error('RELEASE_MISMATCH');
  }
  if (options.replay) return {output: await HQReplay.replay(audit, labelsText), exit: 0};
  if (options.folds.length) {
    // All folds share one hashed inventory. Retain only the fields needed for joint checks.
    const results = [{report, details: audit.details}];
    for (const value of options.folds.slice(1)) {
      const next = audit.compare(await csv(value));
      results.push({report: next.report, details: next.details});
    }
    const folds = HQFolds.check(results).summary;
    return {output: {folds}, exit: exitFor(folds.status)};
  }
  if (options.makeLock) return {output:await HQChanges.makeLock(audit),exit:0};
  if (options.baseline || options.reference) return supplemental(audit, baselineText, referenceText,
    options.lock ? await csv(options.lock) : null);
  return {output: report, exit: exitFor(report.status)};
}

async function main(args) {
  if (args.length === 1 && (args[0] === '--help' || args[0] === '-h')) {
    process.stdout.write(HELP);
    return;
  }
  const options = parse(args);
  require('./csv.js');
  require('./graph.js');
  require('./paths.js');
  require('./scope.js');
  require('./paircheck.js');
  require('./provenance.js');
  require('./changes.js');
  require('./folds.js');
  require('./paired.js');
  require('./audit.js');
  require('./replay.js');

  const inputs = new Map();
  const {output, exit} = await evaluate(options, inputs);
  for (const [file, info] of inputs) unchanged(info, await inspect(file, info.isDirectory()));
  process.exitCode = exit;
  process.stdout.write(JSON.stringify(output, null, 2) + '\n');
}

process.stdout.on('error', () => { process.exitCode = 2; });
process.stderr.on('error', () => { process.exitCode = 2; });
main(process.argv.slice(2)).catch(error => {
  process.exitCode = 2;
  const code = SAFE_CODES.has(error?.message) ? error.message : 'INPUT_OR_RUNTIME_ERROR';
  process.stderr.write('HYGD Split QC: ' + code + '. Run with --help for usage.\n');
});
