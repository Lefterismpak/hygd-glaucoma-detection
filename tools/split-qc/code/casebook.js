;(function () {
  'use strict';

  // Mount once. The host calls reset on tab exit and pagehide. saveJSON is
  // synchronous and appends the extension. No audit or reference is an input.
  function mount(container, saveJSON) {
    function add(parent, tag, text = '', className = '', id = '') {
      const node = document.createElement(tag);
      if (text) node.textContent = text;
      if (className) node.className = className;
      if (id) node.id = 'hqlog-' + id;
      parent.append(node);
      return node;
    }
    function field(parent, id, label, options) {
      const wrapper = add(parent, 'label', label, 'hqlog-field');
      const control = add(wrapper, options ? 'select' : 'input', '', '', id);
      wrapper.htmlFor = control.id;
      control.autocomplete = 'off';
      if (options) {
        add(control, 'option', 'Επιλέξτε…').value = '';
        for (const [value, name] of Object.entries(options)) add(control, 'option', name).value = value;
      } else {
        control.type = 'text';
        control.spellcheck = false;
        control.autocapitalize = 'off';
      }
      return control;
    }
    function button(parent, id, label, primary) {
      const control = add(parent, 'button', label, primary ? 'primary' : 'secondary', id);
      control.type = 'button';
      return control;
    }
    const arms = {usual:'Συνήθης έλεγχος', direct:'Άμεσες συνδέσεις', full:'Πλήρεις ομάδες'};
    const decisions = {accept:'Αποδοχή', reject:'Απόρριψη', pending:'Σε εκκρεμότητα'};
    const reasons = {
      no_issue:'Δεν εντόπισα πρόβλημα', shared_id:'Κοινός κωδικός', same_file:'Ταυτόσημο αρχείο',
      linked_group:'Κοινή ομάδα', unresolved_source:'Ανεξακρίβωτη προέλευση',
      label_conflict:'Ασυμφωνία ετικετών', other:'Άλλος λόγος'
    };

    const form = add(container, 'form', '', 'panel hidePrint', 'form');
    form.autocomplete = 'off';
    form.setAttribute('aria-labelledby', 'hqlog-title');
    form.onsubmit = event => event.preventDefault();
    add(form, 'h2', 'Απόφαση για έναν διαχωρισμό', '', 'title');
    add(form, 'p', 'Εξετάστε μόνο το υλικό της μεθόδου που σας ανατέθηκε. Χρησιμοποιήστε τυχαίους κωδικούς της δοκιμής. Αποφύγετε ονόματα και πραγματικά αναγνωριστικά.', 'intro');
    add(form, 'p', 'Η αλλαγή ενότητας στην εφαρμογή ή η εκκαθάριση διαγράφει την καταχώριση. Για παράλληλη εξέταση του υλικού, χρησιμοποιήστε ξεχωριστό παράθυρο. Τυχόν ληφθέντα αρχεία παραμένουν στη συσκευή.', 'under');
    const setup = add(form, 'div', '', 'hqlog-grid');
    const item = field(setup, 'case', 'Κωδικός διαχωρισμού (C και 4–8 ψηφία)');
    const reviewer = field(setup, 'reviewer', 'Κωδικός αξιολογητή (R και 4–8 ψηφία)');
    const arm = field(setup, 'arm', 'Μέθοδος', arms);
    const actions = add(form, 'div', '', 'actions');
    const start = button(actions, 'start', 'Έναρξη', true);
    const timer = add(actions, 'strong', '', '', 'timer');
    timer.setAttribute('role', 'timer');
    timer.setAttribute('aria-live', 'off');
    const decision = field(actions, 'decision', 'Απόφαση', decisions);
    const stop = button(actions, 'stop', 'Καταγραφή απόφασης και χρόνου', false);
    const clear = button(actions, 'reset', 'Εκκαθάριση όλων', false);
    const status = add(form, 'p', '', 'msg', 'status');
    status.setAttribute('role', 'status');

    const details = add(form, 'div', '', '', 'details');
    add(details, 'p', 'Μετρήστε κάθε εικόνα μία φορά. Αφήστε κενά τα άγνωστα πλήθη. Το μηδέν δηλώνει γνωστό πλήθος.', 'under');
    const row = add(details, 'div', '', 'hqlog-grid');
    const reason = field(row, 'reason', 'Κύριος λόγος', reasons);
    const reviewed = field(row, 'reviewed', 'Εικόνες που εξετάσατε (προαιρετικό)');
    const unnecessary = field(row, 'unnecessary', 'Πόσες από αυτές κρίνατε περιττές (προαιρετικό)');
    reviewed.inputMode = unnecessary.inputMode = 'numeric';
    const label = add(details, 'label', '', 'check');
    const ack = add(label, 'input', '', '', 'ack');
    ack.type = 'checkbox';
    ack.autocomplete = 'off';
    add(label, 'span', 'Επιβεβαιώνω ότι οι κωδικοί είναι τυχαίοι και θα αποθηκεύσω το αρχείο μόνο τοπικά σε ιδιωτικό φάκελο.');
    const download = button(add(details, 'div', '', 'actions'), 'download', 'Λήψη ιδιωτικού JSON', true);

    let entry, started, interval, locked;
    function reset() {
      clearInterval(interval);
      interval = started = entry = null;
      locked = false;
      for (const field of [item, reviewer, arm, decision, reason, reviewed, unnecessary]) field.value = '';
      item.disabled = reviewer.disabled = arm.disabled = start.disabled = false;
      reason.disabled = reviewed.disabled = unnecessary.disabled = ack.checked = false;
      details.hidden = decision.disabled = stop.disabled = download.disabled = ack.disabled = true;
      timer.textContent = '0,0 δευτ.';
      status.textContent = 'Πατήστε «Έναρξη» μόλις είστε έτοιμοι να εξετάσετε τον διαχωρισμό.';
    }
    clear.onclick = () => { reset(); item.focus(); };
    form.onreset = event => { event.preventDefault(); reset(); };
    function elapsed() {
      return Math.round(performance.now() - started) / 1000;
    }
    function showTime(seconds, digits) {
      timer.textContent = seconds.toFixed(digits).replace('.', ',') + ' δευτ.';
    }
    start.onclick = () => {
      if (entry) return;
      if (!/^C[0-9]{4,8}$/.test(item.value) || !/^R[0-9]{4,8}$/.test(reviewer.value) || !Object.hasOwn(arms, arm.value)) {
        status.textContent = 'Ελέγξτε τους κωδικούς (π.χ. C0001 και R0001) και επιλέξτε μέθοδο.';
        return;
      }
      entry = {schema:'split-qc-review-v1',version:HQAudit.VERSION,
        startedAt:new Date().toISOString(),caseCode:item.value,reviewerCode:reviewer.value,arm:arm.value};
      item.disabled = reviewer.disabled = arm.disabled = start.disabled = true;
      decision.disabled = false;
      status.textContent = 'Μετράμε όλο τον χρόνο μέχρι την απόφαση, μαζί με τυχόν διακοπές. Η συμπλήρωση των επόμενων πεδίων δεν προσμετράται.';
      started = performance.now();
      interval = setInterval(() => showTime(elapsed(), 1), 100);
      decision.focus();
    };
    decision.onchange = () => { stop.disabled = started === null || !Object.hasOwn(decisions, decision.value); };
    stop.onclick = () => {
      if (started === null || !Object.hasOwn(decisions, decision.value)) return;
      entry.elapsedSeconds = elapsed();
      entry.decidedAt = new Date().toISOString();
      entry.decision = decision.value;
      clearInterval(interval);
      started = interval = null;
      showTime(entry.elapsedSeconds, 3);
      decision.disabled = stop.disabled = true;
      details.hidden = false;
      validate();
      reason.focus();
    };

    function count(value) {
      if (value === '') return null;
      return /^[0-9]+$/.test(value) && Number(value)<=10000 ? Number(value) : NaN;
    }
    function validate() {
      if (locked || !entry || !entry.decision) return null;
      const reviewedImages = count(reviewed.value), unnecessaryImages = count(unnecessary.value);
      let error = '';
      if (!Object.hasOwn(reasons, reason.value)) error = 'Επιλέξτε τον κύριο λόγο της απόφασης.';
      else if (Number.isNaN(reviewedImages) || Number.isNaN(unnecessaryImages)) error = 'Δώστε ακέραια πλήθη από 0 έως 10.000 ή αφήστε τα κενά.';
      else if (unnecessaryImages !== null && (reviewedImages === null || unnecessaryImages > reviewedImages)) {
        error = 'Οι περιττές εικόνες χρειάζονται γνωστό σύνολο και δεν μπορούν να το υπερβαίνουν.';
      }
      status.textContent = error || 'Η απόφαση κλειδώθηκε. Ελέγξτε την καταχώριση πριν από τη λήψη.';
      ack.disabled = Boolean(error);
      download.disabled = ack.disabled || !ack.checked;
      return download.disabled ? null : {...entry, reason:reason.value, reviewedImages, unnecessaryImages};
    }
    for (const field of [reason, reviewed, unnecessary]) {
      field.oninput = field.onchange = () => { ack.checked = false; validate(); };
    }
    ack.onchange = validate;
    download.onclick = () => {
      const record = validate();
      if (!record) return;
      locked = download.disabled = true;
      try {
        // Random filename avoids exposing codes and reusing a fixed destination.
        const suffix = Array.from(crypto.getRandomValues(new Uint8Array(8)), n => n.toString(16).padStart(2, '0')).join('');
        saveJSON(record, 'PRIVATE-review-' + suffix);
        reason.disabled = reviewed.disabled = unnecessary.disabled = ack.disabled = true;
        status.textContent = 'Ζητήθηκε η λήψη. Ελέγξτε το αρχείο και επιλέξτε «Εκκαθάριση όλων» πριν από νέα αξιολόγηση.';
      } catch {
        locked = ack.checked = false;
        status.textContent = 'Η λήψη απέτυχε. Ελέγξτε τις ρυθμίσεις λήψεων και επιβεβαιώστε ξανά.';
      }
    };
    reset();
    return reset;
  }

  globalThis.HQCasebook = Object.freeze({mount});
})();
