'use strict';

// Synthetic fixtures only. No filesystem reads beyond importing the parser.
const test = require('node:test');
const assert = require('node:assert/strict');
require('../csv.js');
const {labels, splits} = globalThis.HQCSV;

const BASIC = 'Image Name,Patient,Label';
const SCORED = BASIC + ',Quality Score';
const LEGACY = SCORED + ',';
const SPLIT = 'Image Name,Split';

function rejects(parse, text, code) {
  assert.throws(() => parse(text), (err) => {
    assert.equal(err.constructor, Error);
    assert.equal(err.message, code); // Never echo a row, filename or supplied ID.
    return true;
  });
}

test('HYGD layout accepts a single trailing empty field, BOM and CRLF', () => {
  const csv = '\uFEFF' + LEGACY + '\r\n' +
    'demo-a.jpg,001,GON+,5.25,\r\ndemo-b.jpg,1,GON-,1,\r\ndemo-c.jpg,001,GON+,10,\r\n';
  assert.deepEqual(labels(csv), [
    {name: 'demo-a.jpg', id: '001', label: 'GON+', quality: 5.25},
    {name: 'demo-b.jpg', id: '1', label: 'GON-', quality: 1},
    {name: 'demo-c.jpg', id: '001', label: 'GON+', quality: 10}
  ]);
});

test('an absent score column is distinct from a missing score value', () => {
  assert.deepEqual(labels(BASIC + '\nsynthetic.jpg,demo,GON-'), [
    {name: 'synthetic.jpg', id: 'demo', label: 'GON-', quality: null}
  ]);
  assert.equal(labels(SCORED + '\nsynthetic.jpg,demo,GON-,6.5\n')[0].quality, 6.5);
  rejects(labels, SCORED + '\nsynthetic.jpg,demo,GON-,', 'CSV_QUALITY');
});

test('quoted headers, commas and doubled quotes survive parsing without changing join keys', () => {
  const csv = '"Image Name","Patient","Label","Quality Score",""\n' +
    '"demo, A.jpg","group ""Q"",3","GON+","4.75",""';
  const [row] = labels(csv);
  assert.deepEqual(row, {name: 'demo, A.jpg', id: 'group "Q",3', label: 'GON+', quality: 4.75});
  assert.equal(splits('\uFEFF"Image Name","Split"\r\n"demo, A.jpg","val"\r\n').get(row.name), 'validation');
});

test('supplied IDs are opaque and exact, even when numeric-looking, repeated or case-sensitive', () => {
  const ids = ['0', '00', '1e3', '1000', '9007199254740993', 'Ab', 'ab', 'Δ', 'NA', 'Ab'];
  const rows = ids.map((id, i) => 'unrelated-' + i + '.jpg,' + id + ',GON-');
  assert.deepEqual(labels([BASIC, ...rows].join('\n')).map(r => r.id), ids);
});

test('split map preserves original names, supports exclusion and maps val to validation', () => {
  const csv = SPLIT + '\nZ.jpg,train\nb.jpg,val\nc.jpg,validation\nd.jpg,test\ne.jpg,excluded\n';
  assert.deepEqual(splits(csv), new Map([
    ['Z.jpg', 'train'], ['b.jpg', 'validation'], ['c.jpg', 'validation'],
    ['d.jpg', 'test'], ['e.jpg', 'excluded']
  ]));
  assert.deepEqual(splits(SPLIT + '\nx.jpg,train\ny.jpg,test'), new Map([
    ['x.jpg', 'train'], ['y.jpg', 'test']
  ]));
});

test('empty inputs and header-only files cannot masquerade as zero findings', () => {
  for (const [parse, header] of [[labels, LEGACY], [splits, SPLIT]]) {
    for (const text of ['', '\uFEFF', header, header + '\r\n']) rejects(parse, text, 'CSV_EMPTY');
    rejects(parse, null, 'CSV_BAD');
  }
});

test('unknown, missing, duplicate and reordered columns are rejected', () => {
  for (const bad of ['Patient,Image Name,Label', 'Image Name,Label', BASIC + ',Label',
    BASIC + ',Other', SCORED + ',,', 'image name,Patient,Label']) {
    rejects(labels, bad + '\na.jpg,p,GON+', 'CSV_HEADER');
  }
  for (const bad of ['Image Name,Set', 'Split,Image Name', SPLIT + ',Other', SPLIT + ',,']) {
    rejects(splits, bad + '\na.jpg,test', 'CSV_HEADER');
  }
});

test('legacy empty column cannot conceal content or inconsistent row widths', () => {
  for (const bad of ['a.jpg,p,GON+,2,hidden', 'a.jpg,p,GON+,2', 'a.jpg,p,GON+,2,,']) {
    rejects(labels, LEGACY + '\n' + bad, 'CSV_BAD');
  }
  rejects(labels, BASIC + '\na.jpg,p,GON+,', 'CSV_BAD');
  rejects(splits, SPLIT + '\na.jpg,test,extra', 'CSV_BAD');
  rejects(splits, SPLIT + ',\na.jpg,test,hidden', 'CSV_BAD');
});

test('broken quoting, blank records and incomplete rows fail instead of being skipped', () => {
  for (const bad of ['"a.jpg,p,GON+', 'a".jpg,p,GON+', '"a.jpg"x,p,GON+', 'a.jpg,p',
    'a.jpg,p,GON+\n\nb.jpg,q,GON-', 'a.jpg,p,GON+\r']) {
    rejects(labels, BASIC + '\n' + bad, 'CSV_BAD');
  }
  rejects(splits, SPLIT + '\na.jpg,train\n\nb.jpg,test', 'CSV_BAD');
  rejects(splits, SPLIT + '\na.jpg,"train', 'CSV_BAD');
});

test('both parsers reject empty, ambiguous, path-like and control-bearing names', () => {
  for (const name of ['', '.', '..', ' a.jpg', 'a.jpg ', '../a.jpg', '/a.jpg', 'folder/a.jpg',
    'folder\\a.jpg', 'C:a.jpg', 'zero\u0000.jpg', 'hidden\u200B.jpg', '"line\nbreak.jpg"']) {
    rejects(labels, BASIC + '\n' + name + ',p,GON+', 'CSV_NAME');
    rejects(splits, SPLIT + '\n' + name + ',train', 'CSV_NAME');
  }
});

test('duplicate filenames and case or Unicode collisions cannot overwrite assignments', () => {
  for (const [a, b] of [['a.jpg', 'a.jpg'], ['demo.jpg', 'DEMO.JPG'], ['caf\u00E9.jpg', 'cafe\u0301.jpg']]) {
    rejects(labels, BASIC + '\n' + a + ',p,GON+\n' + b + ',q,GON-', 'CSV_DUPLICATE');
    rejects(splits, SPLIT + '\n' + a + ',train\n' + b + ',test', 'CSV_DUPLICATE');
  }
  rejects(splits, SPLIT + '\na.jpg,test\na.jpg,test', 'CSV_DUPLICATE');
});

test('blank or malformed IDs and noncanonical class values are never silently coerced', () => {
  for (const id of ['', '""', ' ', ' padded', 'tail ', 'x\tq', '"multi\nline"']) {
    rejects(labels, BASIC + '\na.jpg,' + id + ',GON+', 'CSV_ID');
  }
  for (const label of ['', 'gon+', 'GON', 'GON+ ', '0', '1', 'unknown']) {
    rejects(labels, BASIC + '\na.jpg,p,' + label, 'CSV_LABEL');
  }
});

test('score must be a finite decimal from one through ten', () => {
  for (const score of ['0', '0.999999999999999999', '0.5', '-0.01', '10.001', 'NaN', 'Infinity', '1e999', '0x8', ' ', '5/10', '"5,2"']) {
    rejects(labels, SCORED + '\na.jpg,p,GON+,' + score, 'CSV_QUALITY');
  }
});

test('unknown or blank split names never default to excluded', () => {
  for (const value of ['', ' ', 'Test', 'dev', 'train ', 'exclude', 'validation/test']) {
    rejects(splits, SPLIT + '\na.jpg,' + value, 'CSV_SPLIT');
  }
});

test('the 10,000-record cap excludes the header and never truncates an extra row', () => {
  const csv = SPLIT + '\n' + Array.from({length: 10000}, (_, i) => 'synthetic-' + i + '.jpg,train').join('\n');
  assert.equal(splits(csv).size, 10000);
  rejects(splits, csv + '\nextra.jpg,test', 'CSV_LIMIT');
});

test('the 4 MiB limit applies to UTF-8 bytes even when character count is smaller', () => {
  const text = BASIC + '\na.jpg,' + 'α'.repeat(2 * 1024 * 1024) + ',GON-';
  assert.ok(text.length < 4 * 1024 * 1024);
  rejects(labels, text, 'CSV_LIMIT');
});
