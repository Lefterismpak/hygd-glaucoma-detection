;(function () {
  'use strict';

  // Each Case represents one independently adjudicated split, shared by all
  // methods. The caller must ensure independence and use nonidentifying codes.
  const METHODS = ['usual', 'direct', 'full'];
  const CODE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/;
  const SECONDS = /^[0-9]+(?:\.[0-9]+)?$/;

  function read(text, header) {
    const [fields, ...rows] = globalThis.HQCSV.records(text);
    if (fields.length !== header.length || fields.some((s, i) => s !== header[i])) {
      throw new Error('CSV_HEADER');
    }
    if (!rows.length) throw new Error('CSV_EMPTY');

    const seen = new Set();
    for (const row of rows) {
      if (row.length !== header.length) throw new Error('CSV_BAD');
      if (!CODE.test(row[0])) throw new Error('PAIRED_CASE');
      if (seen.has(row[0])) throw new Error('CSV_DUPLICATE');
      seen.add(row[0]);
    }
    return rows;
  }

  function median(values) {
    if (!values.length) return null;
    values.sort((a, b) => a - b);
    const mid = Math.floor(values.length / 2);
    if (values.length % 2) return values[mid];
    const a = values[mid - 1], b = values[mid];
    return Number.isFinite(a + b) ? (a + b) / 2 : a / 2 + b / 2;
  }

  // Timing describes all recorded observations per method, including pending
  // decisions and unknown references. Missing cells are never imputed as zero.
  function addTimes(methods, cases, text) {
    const rows = read(text, ['Case', 'Usual', 'Direct', 'Full']);
    const expected = new Set(cases.map(row => row[0]));
    if (rows.length !== expected.size) throw new Error('PAIRED_ALIGNMENT');
    const samples = METHODS.map(() => []);
    const lag = [[],[]];
    for (const row of rows) {
      if (!expected.has(row[0])) throw new Error('PAIRED_ALIGNMENT');
      for (let j = 0; j < METHODS.length; j++) {
        const cell = row[j + 1];
        if (cell === '') continue;
        if (!SECONDS.test(cell)) throw new Error('PAIRED_TIME');
        const n = Number(cell);
        if (!Number.isFinite(n) || (n === 0 && /[1-9]/.test(cell))) {
          throw new Error('PAIRED_TIME');
        }
        samples[j].push(n);
      }
      if (row[3] !== '') for (const j of [0,1]) {
        if (row[j+1] !== '') lag[j].push(Number(row[3])-Number(row[j+1]));
      }
    }
    METHODS.forEach((name, j) => {
      methods[name].timed = samples[j].length;
      methods[name].medianSeconds = median(samples[j]);
    });
    return lag;
  }

  // Correct = 1. Wrong or pending = 0. For an unknown reference, evaluate
  // BOTH decisions against the SAME possible truth. Each case can independently
  // attain its minimum or maximum. These are sharp bounds on the all-case
  // difference for this comparison, not sampling confidence intervals.
  function compare(rows, known, column) {
    let gains = 0, losses = 0, worst = 0, best = 0;
    for (const row of rows) {
      const ref = row[1], full = row[4], other = row[column];
      if (ref === 'unknown') {
        const accept = Number(full === 'accept') - Number(other === 'accept');
        const reject = Number(full === 'reject') - Number(other === 'reject');
        worst += Math.min(accept, reject);
        best += Math.max(accept, reject);
      } else {
        if (full === ref && other !== ref) gains++;
        if (full !== ref && other === ref) losses++;
      }
    }
    const net = gains - losses;
    return {
      gains, losses, delta: known ? net / known : null,
      lower: (net + worst) / rows.length, upper: (net + best) / rows.length
    };
  }

  function evaluate(csvText, timeText) {
    const rows = read(csvText, ['Case', 'Reference', 'Usual', 'Direct', 'Full']);
    const methods = {};
    for (const name of METHODS) {
      methods[name] = {
        correct: 0, falseAccept: 0, falseReject: 0, pending: 0,
        medianSeconds: null, timed: 0
      };
    }

    let known = 0;
    for (const row of rows) {
      const ref = row[1];
      if (ref !== 'accept' && ref !== 'reject' && ref !== 'unknown') {
        throw new Error('PAIRED_REFERENCE');
      }
      if (ref !== 'unknown') known++;
      METHODS.forEach((name, j) => {
        const decision = row[j + 2], method = methods[name];
        if (decision !== 'accept' && decision !== 'reject' && decision !== 'pending') {
          throw new Error('PAIRED_DECISION');
        }
        // Pending is observable on every case. Correct and error counts
        // require a known reference, and pending is neither type of error.
        if (decision === 'pending') method.pending++;
        else if (ref === 'unknown') return;
        else if (decision === ref) method.correct++;
        else if (decision === 'accept') method.falseAccept++;
        else method.falseReject++;
      });
    }
    const lag = timeText == null ? [[],[]] : addTimes(methods,rows,timeText);
    const accepted = rows.filter(r=>r[1]==='accept').length;
    const differences = (column,samples)=>({
      ...compare(rows,known,column), timedPairs:samples.length, medianSecondsDifference:median(samples)
    });
    return {
      cases: rows.length, known, unknown: rows.length - known, accepted, rejected:known-accepted, methods,
      fullVsDirect: differences(3,lag[1]),
      fullVsUsual: differences(2,lag[0])
    };
  }

  globalThis.HQPaired = Object.freeze({evaluate});
})();
