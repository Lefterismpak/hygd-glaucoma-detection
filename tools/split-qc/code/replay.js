;(function () {
  'use strict';
  // Optional replay. Never used for a lab's own split.
  // Reference digests contain no names or individual assignments.
  const reference = [
    '4c8c726d3802e6008d1c278a77afc8fb02097d829fca6257148b6ad64391a905',
    '74d3f265761217d8b968a29ad946e8e4357537dbf6a5575673e555c3129ad3c9',
    'fd06870645fb77adbfb1e895b638400e3798de5ccea16f533da48447a6d5030d',
    '503312623e087f89569ed588951a8fcd13762885fd331391b7ed8d35793a3037',
    'd9d20f805e2de541798bf54acccba1767c49b1b08d909c422933acdf510af43a',
    '1b86fccfbaafd09337475acc58f48b752b40b508d9ef12481cc50ff43c908f11',
    'b6ebc1f4f51020fd38783b7c819b3550d79c32e8fe7b42fa547ba26ab3677c13'
  ];
  const check = truth => {if (!truth) throw new Error('REPLAY_MISMATCH');};

  // Deterministic simulation only. This implements the standard 32-bit MT19937
  // recurrence, then bounded sampling for a legacy RandomState-style shuffle.
  function shuffler(seed) {
    const state = new Uint32Array(624);
    state[0] = seed;
    let at = state.length;
    for (let i=1;i<state.length;i++) {
      const n = state[i-1];
      state[i] = Math.imul(n ^ (n >>> 30),1812433253) + i;
    }
    function draw() {
      if (at === 624) {
        for (let i=0;i<624;i++) {
          const word = (state[i]&0x80000000) | (state[(i+1)%624]&0x7fffffff);
          state[i] = state[(i+397)%624] ^ (word>>>1) ^ ((word&1)?0x9908b0df:0);
        }
        at = 0;
      }
      let v = state[at++];
      v ^= v>>>11;
      v ^= (v<<7)&0x9d2c5680;
      v ^= (v<<15)&0xefc60000;
      return (v ^ (v>>>18)) >>> 0;
    }
    return function shuffle(a) {
      for (let i=a.length-1;i>0;i--) {
        const mask = (1 << (32-Math.clz32(i))) - 1;
        let j;
        do {j=draw()&mask;} while (j>i);
        [a[i],a[j]]=[a[j],a[i]];
      }
      return a;
    };
  }

  function historical(rows) {
    // Two independent seed-42 splits over sorted *string* IDs.
    const all = [...new Set(rows.map(r => r.id))].sort();
    const test = new Set(shuffler(42)(all.slice()).slice(0,Math.ceil(all.length*0.15)));
    const remaining = all.filter(s => !test.has(s));
    const val = new Set(shuffler(42)(remaining).slice(0,Math.ceil(remaining.length*0.15/0.85)));
    return rows.map(r => test.has(r.id) ? 'test' : val.has(r.id) ? 'validation' : 'train');
  }

  function outerFolds(rows) {
    const members=new Map();
    for (const r of rows) {
      if (!members.has(r.group)) members.set(r.group,{group:r.group, ids:new Set(), label:r.label});
      const g = members.get(r.group);
      check(g.label===r.label);
      g.ids.add(r.id);
    }
    const gs=[...members.values()];
    for (const g of gs) g.key='P'+[...g.ids].sort((a,b)=>Number(a)-Number(b)).join('+');
    gs.sort((a,b)=>a.key<b.key?-1:a.key>b.key?1:0);
    // Stratified allocation in order of first-seen class, with a single
    // continuous shuffle stream across classes. Only the outer boundary.
    const shuffle=shuffler(20260711), folds=new Map();
    let offset=0;
    for (const label of new Set(gs.map(g=>g.label))) {
      const subset=gs.filter(g=>g.label===label);
      const allocation=subset.map((_,j)=>(offset+j)%5).sort((a,b)=>a-b);
      shuffle(allocation);
      subset.forEach((g,j)=>folds.set(g.group,allocation[j]));
      offset+=subset.length;
    }
    return Array.from({length:5},(_,k)=>rows.map(r=>!r.representative?'excluded':folds.get(r.group)===k?'test':'train'));
  }

  function sensitivity(rows, hist) {
    // All singletons stay. Every choice keeps exactly one of each byte pair
    // under its original ID and partition. No content is reassigned.
    const pairs = new Map(), fixedGroups = new Map(), fixedIds = new Set();
    const bits = {train: 1, validation: 2, test: 4};
    const crosses = mask => (mask & 5) === 5;
    function add(groups, ids, i) {
      const row = rows[i];
      groups.set(row.group, (groups.get(row.group) || 0) | bits[hist[i]]);
      ids.add(row.id);
    }
    let fixedTest = 0;
    rows.forEach((row, i) => {
      if (!row.duplicate) {
        check(row.duplicateClass === null && row.representative);
        add(fixedGroups, fixedIds, i);
        if (hist[i] === 'test') fixedTest++;
      } else {
        check(typeof row.duplicateClass === 'string' && row.duplicateClass.length);
        if (!pairs.has(row.duplicateClass)) pairs.set(row.duplicateClass, []);
        pairs.get(row.duplicateClass).push(i);
      }
    });
    const blocks = [...pairs.values()];
    check(blocks.length === 10 && blocks.every(pair => pair.length === 2));
    // Keep every original ID edge. A direct signal needs both endpoints
    // active in opposite partitions, even if a copy of the edge was dropped.
    const edges = [];
    let idMask = 0, contentMask = 0;
    blocks.forEach((pair, j) => {
      if (rows[pair[1]].name < rows[pair[0]].name) pair.reverse();
      const [a, b] = pair;
      check(rows[a].representative && !rows[b].representative && rows[a].group === rows[b].group);
      if (rows[a].id !== rows[b].id) {
        edges.push([a, b]);
        idMask |= 1 << j;
      }
      if (hist[a] !== hist[b]) {
        check(crosses(bits[hist[a]] | bits[hist[b]]) && rows[a].id !== rows[b].id);
        contentMask |= 1 << j;
      }
    });
    check(edges.length === 6 && new Set(edges.flat().map(i => rows[i].id)).size === 8);
    const persistent = new Set();
    for (const [group, mask] of fixedGroups) if (crosses(mask)) persistent.add(group);
    check(persistent.size === 2 && fixedTest === 97);

    const cases = 2 ** blocks.length, testSize = {};
    const contentChoices = new Map(), idChoices = new Set();
    let withTwo = 0, min = Infinity, max = -1;
    let bothDirect = 0, oneDirect = 0, changedGate = 0;
    for (let code = 0; code < cases; code++) {
      const groups = new Map(fixedGroups), activeIds = new Set(fixedIds);
      let test = fixedTest;
      blocks.forEach((pair, j) => {
        const i = pair[(code >> j) & 1];
        add(groups, activeIds, i);
        if (hist[i] === 'test') test++;
      });
      // Project filename choices onto the varying coordinates of the
      // partition-per-content and ID-per-content vectors, respectively.
      const key = code & contentMask;
      contentChoices.set(key, (contentChoices.get(key) || 0) + 1);
      idChoices.add(code & idMask);
      testSize[test] = (testSize[test] || 0) + 1;

      const full = new Set(), direct = new Set();
      for (const [group, mask] of groups) if (crosses(mask)) full.add(group);
      for (const [a, b] of edges) {
        if (activeIds.has(rows[a].id) && activeIds.has(rows[b].id) &&
            crosses(bits[hist[a]] | bits[hist[b]])) direct.add(rows[a].group);
      }
      check(full.size === persistent.size && [...persistent].every(g => full.has(g)));
      check([...direct].every(g => full.has(g)));
      if (code === 0) check(direct.size === 2); // Lexical selection
      if (direct.size === 2) bothDirect++;
      if (direct.size === 1) oneDirect++;
      if (Boolean(direct.size) !== Boolean(full.size)) changedGate++;
      if (full.size === 2) withTwo++;
      min = Math.min(min, full.size);
      max = Math.max(max, full.size);
    }
    const contentAllocations = contentChoices.size, idAllocations = idChoices.size;
    check(cases === 1024 && withTwo === cases && min === 2 && max === 2);
    check(contentAllocations === 4 && [...contentChoices.values()].every(n => n === 256));
    check(idAllocations === 64 && bothDirect === 896 && oneDirect === 128 && changedGate === 0);
    check(testSize[97] === 256 && testSize[98] === 512 && testSize[99] === 256);
    return {cases, withTwo, min, max, testSize, contentAllocations, idAllocations,
      bothDirect, oneDirect, changedGate};
  }

  function verifyScope(scope) {
    const expected = [
      ['file', 2, 2, 525, 0, 2],
      ['direct', 5, 2, 524, 1, 1],
      ['full', 14, 4, 516, 9, 0]
    ];
    check(scope?.tiers?.length === expected.length && expected.every((values, i) => {
      const t = scope.tiers[i];
      return t && [t.rule, t.files, t.ids, t.distinctTrainLeft, t.lostContents, t.groupsLeft]
        .every((x, j) => x === values[j]);
    }));
    check(scope.extraRows === 9 && scope.extraContents === 8 && scope.extraGroups === 1);
    check(scope.directFlaggedGroups === 2 && scope.fullFlaggedGroups === 2);
  }

  function verifySplits(summaries, joint) {
    const testFiles = [99, 98, 134, 160, 162, 135, 146];
    check(summaries.length === testFiles.length);
    summaries.forEach(({status, split}, i) => {
      const expectedGroups = i < 2 ? 2 : 0;
      const expectedHashes = i === 0 ? 2 : 0;
      const c = split?.counts;
      check(status === (i < 2 ? 'BLOCK' : 'CLEAR'));
      check(c?.test === testFiles[i] && c.validation === (i < 2 ? 113 : 0) &&
        c.excluded === (i === 0 ? 0 : 10) && c.train === 747 - c.excluded - c.test - c.validation);
      check(split.crossIds === 0 && split.crossGroups === expectedGroups &&
        split.crossHashes === expectedHashes && split.testFilesSeenInTrain === expectedHashes);
      const expectedPairs = i < 2 ? [['train', 'validation'], ['train', 'test'], ['validation', 'test']]
        : [['train', 'test']];
      check(Array.isArray(split.pairs) && split.pairs.length === expectedPairs.length &&
        expectedPairs.every(([a, b]) => {
          const pair = split.pairs.find(p => p?.a === a && p.b === b);
          const boundary = a === 'train' && b === 'test';
          return pair?.ids === 0 && pair.groups === (boundary ? expectedGroups : 0) &&
            pair.hashes === (boundary ? expectedHashes : 0) && pair.bSharedFiles === pair.hashes;
        }));
      check(split.withinCopies?.train === (i === 0 ? 8 : 0) &&
        split.withinCopies.validation === 0 && split.withinCopies.test === 0);
    });
    check(joint?.status === 'CLEAR' && joint.folds === 5 && joint.activeGroups === 283 &&
      joint.neverTestedGroups === 0 && joint.repeatedGroups === 0 && joint.neverTestedFiles === 0 &&
      joint.repeatedFiles === 0 && joint.unstableExclusions === 0 && joint.reasons?.length === 0);
    check(Array.isArray(joint.perFold) && joint.perFold.length === 5 &&
      joint.perFold.every((f, i) => f?.index === i + 1 && f.status === 'CLEAR' && f.testFiles === testFiles[i + 2] &&
        f.testGroups === (i < 3 ? 57 : 56)));
  }

  async function digest(text) {
    if (!globalThis.crypto?.subtle?.digest) throw new Error('CRYPTO_MISSING');
    const hash = await globalThis.crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
    return Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('');
  }

  async function replay(inventory, labelsText) {
    if (inventory?.report?.dataset !== 'HYGD-1.1.0' || inventory.report.summary?.split !== null) {
      throw new Error('REPLAY_DATA');
    }
    const s = inventory.report.summary;
    check(s.files === 747 && s.ids === 288 && s.uniqueHashes === 737 && s.duplicateSets === 10 &&
      s.extraCopies === 10 && s.crossIdSets === 6 && s.groups === 283 && s.linkedGroups === 3);
    check(s.conflictHashes === 0 && s.conflictIds === 0 && s.conflictGroups === 0 &&
      s.formats?.JPEG === 736 && s.formats.PNG === 11 && s.formats.OTHER === 0 && s.extensionMismatches === 11);
    check(Array.isArray(inventory.details) && inventory.details.length === s.files &&
      typeof inventory.compare === 'function');
    // Bind the separately supplied CSV to the same exact release as the audit.
    const labels = HQCSV.labels(labelsText);
    check(labels.length === s.files && await digest(labelsText) ===
      'c2f4e6e756f6f5f9d9d900f613cf329116da9897877e480cc9782bc042d4c0f5');
    const byName = new Map(inventory.details.map(d => [d?.name, d]));
    const rows = labels.map(r => {
      const d = byName.get(r.name);
      check(d?.split === null && typeof d.group === 'string' && /^[0-9]+_[0-9]+\.jpg$/.test(r.name));
      return {...r, group: d.group, duplicate: d.duplicate, duplicateClass: d.duplicateClass,
        representative: d.representative};
    });

    const hist = historical(rows);
    const simple = hist.map((part, i) => rows[i].representative ? part : 'excluded');
    const results = [];
    for (const [k, part] of [hist, simple, ...outerFolds(rows)].entries()) {
      const names = rows.map((r, i) => [r.name, part[i]]).sort((a, b) => a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0);
      const encoded = names.map(([n, x]) => n + '\t' + x + '\n').join('');
      check(await digest(encoded) === reference[k]);
      const csv = 'Image Name,Split\n' + names.map(x => x.join(',')).join('\n') + '\n';
      const result = inventory.compare(csv);
      check(result?.report?.dataset === 'HYGD-1.1.0' && Array.isArray(result.details) &&
        result.details.length === s.files);
      results.push(result);
    }
    const summaries = results.map(({report: r}) => ({
      status: r.status, reasons: r.reasons, split: r.summary?.split
    }));
    const scopeAnalysis = results[0].report.scopeAnalysis;
    verifyScope(scopeAnalysis);
    const jointFolds = HQFolds.check(results.slice(2)).summary;
    verifySplits(summaries, jointFolds);
    return {
      version: HQAudit.VERSION, source: 'local-replay', dataset: 'HYGD-1.1.0',
      reconstruction: summaries[0], retainOne: summaries[1], sensitivity: sensitivity(rows, hist),
      v6Outer: summaries.slice(2), inventory: s, scopeAnalysis, jointFolds,
      scope: 'Student project only. Reconstructed seed-42 split. Lexical file selection holds that split fixed. All 1024 selections are conditional scenarios. v6 is a separate five-fold design: train denotes the full complement of the held-out fold, including inner validation. No performance effect estimated.',
      attribution: HQAudit.citation
    };
  }
  globalThis.HQReplay = Object.freeze({replay});
})();
