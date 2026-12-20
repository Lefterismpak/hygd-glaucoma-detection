;(function () {
  'use strict';

  const MAX_BYTES = 4 * 1024 * 1024;
  const MAX_ROWS = 10000;
  const CONTROL = /[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/u;
  // Compare the accepted decimal spelling itself so rounding cannot admit
  // a number below 1 or above 10. Scientific notation is not a HYGD field.
  const DECIMAL = /^(?:0*[1-9](?:\.[0-9]*)?|0*10(?:\.0*)?)$/;
  const SPLITS = new Set(['train', 'validation', 'test', 'excluded']);

  function fail(code) {
    throw new Error(code);
  }

  function records(text) {
    if (typeof text !== 'string') fail('CSV_BAD');
    if (text.length > MAX_BYTES || new TextEncoder().encode(text).length > MAX_BYTES) {
      fail('CSV_LIMIT');
    }
    const rows = [];
    let i = text.startsWith('\uFEFF') ? 1 : 0;
    if (i === text.length) fail('CSV_EMPTY');

    // Keep an actual empty final field. A single terminal newline ends a row.
    while (i < text.length) {
      if (rows.length > MAX_ROWS) fail('CSV_LIMIT');
      const row = [];
      for (;;) {
        if (row.length === 5) fail(rows.length ? 'CSV_BAD' : 'CSV_HEADER');
        if (text[i] === '"') {
          const start = ++i;
          for (;;) {
            i = text.indexOf('"', i);
            if (i < 0) fail('CSV_BAD');
            if (text[i + 1] !== '"') break;
            i += 2;
          }
          row.push(text.slice(start, i).replace(/""/g, '"'));
          i++;
        } else {
          const start = i;
          while (i < text.length && text[i] !== ',' && text[i] !== '\r' && text[i] !== '\n') {
            if (text[i] === '"') fail('CSV_BAD');
            i++;
          }
          row.push(text.slice(start, i));
        }
        if (i === text.length) break;
        const delimiter = text[i++];
        if (delimiter === ',') continue;
        if (delimiter === '\r' && text[i++] === '\n') break;
        if (delimiter === '\n') break;
        fail('CSV_BAD');
      }
      rows.push(row);
    }
    return rows;
  }

  function token(value) {
    return value !== '' && value === value.trim() && !CONTROL.test(value);
  }

  function parse(text, assignments) {
    const rows = records(text);
    const header = rows[0];
    const trailing = header[header.length - 1] === '';
    const fields = header.length - Number(trailing);
    const expected = assignments ? ['Image Name', 'Split'] : ['Image Name', 'Patient', 'Label'];
    // A two-column inventory is intentional. Empty diagnostic labels within
    // a labelled inventory are still rejected.
    const unlabelled = !assignments && fields === 2;
    if (unlabelled) expected.pop();
    if (!assignments && fields === 4) expected.push('Quality Score');
    if (fields !== expected.length || expected.some((s, j) => s !== header[j])) {
      fail('CSV_HEADER');
    }
    if (rows.length === 1) fail('CSV_EMPTY');

    const seen = new Set();
    const result = assignments ? new Map() : [];
    for (let i = 1; i < rows.length; i++) {
      const row = rows[i];
      if (row.length !== header.length || (trailing && row[fields] !== '')) fail('CSV_BAD');
      const name = row[0];
      if (!token(name) || /[\\/:]/.test(name) || name.endsWith('.')) fail('CSV_NAME');
      // Reject ambiguous filenames on case-insensitive or normalising volumes.
      // Keep the original spelling for joins. Supplied IDs are never folded.
      const key = name.normalize('NFC').toLowerCase().toUpperCase().normalize('NFC');
      if (seen.has(key)) fail('CSV_DUPLICATE');
      seen.add(key);

      if (assignments) {
        const split = row[1] === 'val' ? 'validation' : row[1];
        if (!SPLITS.has(split)) fail('CSV_SPLIT');
        result.set(name, split);
      } else {
        const id = row[1], label = unlabelled ? null : row[2];
        if (!token(id)) fail('CSV_ID');
        if (!unlabelled && label !== 'GON+' && label !== 'GON-') fail('CSV_LABEL');
        let quality = null;
        if (fields === 4) {
          if (row[3].length>64 || !DECIMAL.test(row[3])) fail('CSV_QUALITY');
          quality = Number(row[3]);
          if (!Number.isFinite(quality) || quality < 1 || quality > 10) fail('CSV_QUALITY');
        }
        result.push({name, id, label, quality});
      }
    }
    return result;
  }

  globalThis.HQCSV = {
    records,
    labels(text) { return parse(text, false); },
    splits(text) { return parse(text, true); }
  };
})();
