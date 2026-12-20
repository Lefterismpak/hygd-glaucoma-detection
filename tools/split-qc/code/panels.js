;(function () {
  'use strict';
  // This layer formats only internal enums, constants and aggregate numbers.
  // Local filenames are confined to the separate, opt-in text-only viewer.
  const part={train:'Εκπαίδευση',validation:'Επικύρωση',test:'Τεστ',excluded:'Εξαιρέσεις'};
  const names={usual:'Συνήθης διαδικασία',direct:'Άμεσες συνδέσεις',full:'Πλήρεις ομάδες',file:'Ίδια αρχεία'};
  const statusText={CLEAR:'Οι έλεγχοι που εκτελέστηκαν πέρασαν',REVIEW:'Χρειάζεται επανέλεγχος',
    BLOCK:'Σταματήστε για διερεύνηση',NO_SPLIT:'Μόνο απογραφή'};
  const refText={INDETERMINATE:'Ανεπαρκή ή αντιφατικά στοιχεία',OVERLAP:'Βρέθηκε επικάλυψη',
    NO_OVERLAP_FOUND:'Δεν εντοπίστηκε επικάλυψη στην καταγραφή'};
  const n=v=>v==null?'—':Number(v).toLocaleString('el-GR',{maximumFractionDigits:3});
  const comparison=r=>part[r.a]+' / '+part[r.b];
  const heading=(title,body)=>'<div class="panel"><h2>'+title+'</h2>'+body+'</div>';
  const note=text=>'<p class="under">'+text+'</p>';
  const marker=(ok,s)=>'<strong class="'+(ok?'ok':'caution')+'">'+s+'</strong>';
  const count=(x,label)=>'<div class="stat"><div>'+n(x)+'</div>'+label+'</div>';
  const cells=items=>'<div class="metrics">'+items.map(([v,label])=>count(v,label)).join('')+'</div>';
  const badge=(status,title)=>'<div class="joint '+status.toLowerCase()+'"><span>'+status+'</span><b>'+title+'</b></div>';

  function scope(s,table,example=false) {
    if (!s) return '';
    const tableView=table(['Κανόνας','Αρχεία προς έλεγχο','Κωδικοί','Διακριτές εικόνες που μένουν στην εκπαίδευση','Κοινές ομάδες που μένουν'],
      s.tiers.map(t=>[names[t.rule],t.files,t.ids,t.distinctTrainLeft,t.groupsLeft]),'Εναλλακτικοί κανόνες για την εκπαίδευση');
    const intro=note('Με σταθερό τεστ και επικύρωση, εξετάζουμε μόνο τις εγγραφές εκπαίδευσης που συνδέονται με το τεστ. Οι τρεις επιλογές δεν αθροίζονται.');
    const method='Το πρώτο επίπεδο βρίσκει ακριβή αντίγραφα του τεστ. Το δεύτερο καλύπτει και κοινούς κωδικούς ή κωδικούς που μοιράστηκαν ίδιο αρχείο μία φορά, ακόμη και μέσω εξαίρεσης. Το τρίτο ακολουθεί ολόκληρη την αλυσίδα. Σε όλες τις σειρές, η τελευταία στήλη μετρά τις πλήρεις αρχικές ομάδες μετά την υποθετική εξαίρεση. Διακριτή εικόνα εδώ σημαίνει διαφορετικό περιεχόμενο αρχείου.';
    if (!example) return heading('Ποια αρχεία θα χρειάζονταν έλεγχο;',intro+tableView+
      note('Σύγκριση πλήρους και άμεσου κανόνα. Πρόσθετα αρχεία <b>'+s.extraRows+'</b> σε <b>'+s.extraGroups+'</b> ομάδες, με <b>'+s.extraContents+'</b> επιπλέον διακριτά περιεχόμενα εκπαίδευσης.')+
      '<details><summary>Πώς ορίζονται οι τρεις κανόνες;</summary><p>'+method+'</p><p>Δεν προτείνεται αυτόματη εξαίρεση. Αν εξαιρεθούν όλα τα αρχεία εκπαίδευσης, δεν υπάρχει χρησιμοποιήσιμος διαχωρισμός.</p></details>');
    return '<div class="panel highlight"><div class="rowLine"><h2>Πόσα αρχεία εκπαίδευσης θα εξετάζαμε;</h2>'+
      '<span class="small">535 εκπαίδευση &nbsp; / &nbsp; 113 επικύρωση &nbsp; / &nbsp; 99 τεστ</span></div>'+
      '<div class="tierGrid" role="group" aria-label="Βάθος ελέγχου">'+s.tiers.map((t,i)=>
        '<button type="button" class="tier" data-tier="'+i+'" aria-pressed="'+(i===2)+'"><b>'+t.files+'</b><span><small>αρχεία</small>'+['Μόνο αντίγραφα','Άμεσα συνδεδεμένοι κωδικοί','Όλες οι συνδέσεις'][i]+'</span></button>').join('')+'</div>'+
      '<div class="tierText" aria-live="polite"></div>'+
      '<details><summary>Δείτε τους τρεις υπολογισμούς</summary>'+intro+tableView+'<p>'+method+'</p></details></div>';
  }

  function wireScope(container,s) {
    const buttons=[...container.querySelectorAll('[data-tier]')];
    const text=container.querySelector('.tierText');
    if (!text) return;
    function select(i) {
      buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
      const t=s.tiers[i];
      const sentences=[
        'Οι δύο εικόνες τεστ έχουν από ένα ακριβές αντίγραφο στην εκπαίδευση. Αν εξαιρέσουμε μόνο αυτά, παραμένουν δύο ομάδες με άλλες εικόνες στις δύο πλευρές.',
        'Οι δύο κωδικοί εκπαίδευσης με κοινή φωτογραφία έχουν συνολικά πέντε αρχεία. Αν εξαιρέσουμε και τα πέντε, μία ομάδα εξακολουθεί να συνδέει εκπαίδευση και τεστ.',
        'Σε σχέση με τον άμεσο έλεγχο, η πλήρης ομαδοποίηση προσθέτει '+s.extraRows+' αρχεία μίας ομάδας. Αν τα αποκλείαμε, θα χάναμε άλλες '+s.extraContents+' διακριτές εικόνες εκπαίδευσης. Για να κρίνουμε αν η εξαίρεση είναι σωστή, χρειαζόμαστε το αρχείο λήψεων.'
      ];
      text.innerHTML='<p>'+sentences[i]+'</p><p class="small"><strong>'+t.distinctTrainLeft+'</strong> διακριτές εικόνες θα έμεναν στην εκπαίδευση. Κοινές ομάδες που θα απέμεναν <strong>'+t.groupsLeft+'</strong>. Το τεστ μένει σταθερό.</p>';
    }
    buttons.forEach((b,i)=>b.onclick=()=>select(i)); select(2);
  }

  function connectivity(r,table) {
    if (!r.connectivity) return '';
    const rows=r.connectivity.pairs.map((p,i)=>{
      const x=r.boundaryReview[i];
      return [comparison(p),p.activeOnly,p.viaExcluded,x.directRows,x.fullRows];
    });
    return heading('Ποιες συνδέσεις απαιτούν εξαιρεμένη εγγραφή;',
      table(['Όριο','Ομάδες με ενεργή διαδρομή','Ομάδες μόνο μέσω εξαίρεσης','Εγγραφές με άμεσο κανόνα','Εγγραφές με πλήρη κανόνα'],rows,'Διαδρομές και ενεργά άκρα ανά όριο')+
      note('Κάθε ομάδα μετριέται μία φορά σε κάθε όριο. Μία ενεργή διαδρομή μπορεί να περνά από τρίτο ενεργό σύνολο. Οι δύο τελευταίες στήλες μετρούν εγγραφές και στις δύο πλευρές. Οι αναλυτικές διαδρομές βρίσκονται στον ιδιωτικό έλεγχο.'));
  }
  function changes(c,table) {
    const line=c.transitions.length?table(['Από','Προς','Αρχεία'],c.transitions.map(x=>[part[x.from],part[x.to],x.count]),'Μεταβολές σύνθεσης'):'';
    return heading('Σύγκριση με την αρχική κατανομή',
      '<p class="msg">'+marker(c.testLocked,c.testLocked?'Τεστ αμετάβλητο':'Άλλαξε το τεστ')+' &nbsp; / &nbsp; '+
      marker(c.validationLocked,c.validationLocked?'Επικύρωση αμετάβλητη':'Άλλαξε η επικύρωση')+'</p>'+
      cells([[c.changed,'αρχεία άλλαξαν χρήση'],[c.testAdded,'προστέθηκαν στο τεστ'],[c.testRemoved,'έφυγαν από το τεστ']])+
      line+note('Στην επικύρωση προστέθηκαν '+c.validationAdded+' και αφαιρέθηκαν '+c.validationRemoved+'. Νέες εξαιρέσεις '+c.newlyExcluded+'. Επαναφορές '+c.restored+'. Η ισότητα των αναθέσεων ελέγχεται στην ίδια απογραφή. Δεν βεβαιώνει το ιστορικό χρήσης του τεστ.'));
  }

  function reference(s,table) {
    const t=s.trainingReview;
    return heading('Αντιπαραβολή με την ανεξάρτητη καταγραφή',
      '<p class="msg">'+marker(s.status==='NO_OVERLAP_FOUND',refText[s.status])+'</p>'+
      cells([[s.confirmedGroups,'ομάδες με επιβεβαιωμένη σύνδεση'],[s.unconfirmedGroups,'ομάδες χωρίς επιβεβαίωση'],[s.indeterminateGroups,'ομάδες με αβεβαιότητα']])+
      '<p>Ομάδες που συνδέονται με άλλη ομάδα μέσω του μητρώου <b>'+s.missedGroups+'</b>. Μετριούνται και τα δύο άκρα. Μια ομάδα μπορεί να έχει και εσωτερική επιβεβαίωση.</p>'+
      table(['Όριο','Κοινά πρόσωπα','Κοινές λήψεις','Ελλείψεις προσώπου / λήψης','Ένδειξη'],s.pairs.map(p=>[comparison(p),p.sharedSubjects,p.sharedCaptures,p.missingSubjects+' / '+p.missingCaptures,refText[p.status]]),'Έλεγχος μητρώου ανά όριο')+
      note('Από τις '+s.activeRows+' ενεργές εγγραφές, λείπει το πρόσωπο σε '+s.missingSubjects+' και η λήψη σε '+s.missingCaptures+'. Στις εξαιρέσεις λείπουν αντίστοιχα '+s.excludedMissingSubjects+' και '+s.excludedMissingCaptures+'. Λήψεις με αντικρουόμενα πρόσωπα στην πλήρη καταγραφή <b>'+s.conflictingCaptures+'</b>. Οι κοινές λήψεις με αντίφαση μετρώνται μόνο περιγραφικά.')+
      '<h3>Ακριβή ζεύγη μεταξύ των συνόλων</h3>'+
      s.pairReview.map(bound=>'<p class="under"><b>'+comparison(bound)+'</b> · Πιθανά ζεύγη '+n(bound.possiblePairs)+', επιβεβαιωμένα '+n(bound.confirmedPairs)+', αδιευκρίνιστα '+n(bound.unresolvedPairs)+'.</p>'+
        table(['Κανόνας','Ενδείξεις','Επιβεβαιωμένα','Επιβεβαιωμένα που διέφυγαν','Χωρίς αντιστοιχία','Αδιευκρίνιστα με ένδειξη'],
        bound.tiers.map(row=>[names[row.rule],n(row.flaggedPairs),n(row.matchedPairs),n(row.missedPairs),n(row.unsupportedPairs),n(row.uncertainPairs)]),'Έλεγχος ζευγών • '+comparison(bound))).join('')+
      note('Ένα ζεύγος επιβεβαιώνεται όταν συνδέεται με το ίδιο πρόσωπο ή την ίδια μη αντικρουόμενη λήψη στην καταγραφή. Τα ζεύγη μπορεί να αφορούν επανειλημμένα τις ίδιες εικόνες. Δεν είναι ανεξάρτητες παρατηρήσεις.')+
      '<h3>Εγγραφές εκπαίδευσης που συνδέονται με το τεστ</h3>'+
      table(['Έλεγχος εκπαίδευσης','Με αντιστοιχία','Χωρίς αντιστοιχία','Αδιευκρίνιστες','Γνωστές που διέφυγαν','Λήψεις που θα χάνονταν'],t.tiers.map(m=>[names[m.rule],m.supported,m.withoutMatch,m.unresolved,m.observedMisses,n(m.capturesLost)]),'Αξιολόγηση ενδείξεων εκπαίδευσης')+
      note('Πρόσθετες εγγραφές της πλήρους ομαδοποίησης με αντιστοιχία <b>'+t.extra.supported+'</b>, χωρίς αντιστοιχία <b>'+t.extra.withoutMatch+'</b>, με ανεπαρκή στοιχεία <b>'+t.extra.unresolved+'</b>. Εδώ μετράμε αν μια επισημασμένη εγγραφή έχει οποιαδήποτε αντιστοιχία στο τεστ, ακόμη και με άλλη εικόνα από εκείνη που υπέδειξε ο κανόνας. Η αντιστοίχιση του σωστού ζεύγους ελέγχεται χωριστά παραπάνω. Η παύλα δηλώνει ανεπαρκή τεκμηρίωση λήψεων. Δεν αλλάζει κανένα αρχείο.')+
      note('Η ένδειξη βασίζεται στους κωδικούς που δόθηκαν. Η ποιότητα και η ανεξαρτησία της πηγής χρειάζονται έλεγχο από την ομάδα. Η απουσία αντιστοιχίας δεν αίρει αυτόματα μια δομική προειδοποίηση.'));
  }
  function joint(s,table) {
    return badge(s.status,statusText[s.status])+
      (s.changes?note(s.baselineVerified?'Επαληθεύτηκε η συμφωνία της αρχικής κατανομής και της απογραφής με τα αποθηκευμένα αποτυπώματα.':'Χωρίς αποθηκευμένο αποτύπωμα. Συγκρίνουμε τα CSV στο παρόν υλικό χωρίς επαλήθευση προηγούμενου στιγμιοτύπου.')+changes(s.changes,table):'')+
      (s.reference?reference(s.reference,table):'');
  }
  function folds(s,table) {
    return badge(s.status,statusText[s.status])+
      heading('Έλεγχος του συνολικού σχεδίου',
        note((s.dataset==='HYGD-1.1.0'?'Πλήρης αντιστοιχία HYGD 1.1.0.':'Άλλη ή μερική συλλογή.')+
          (s.labelsProvided?' Ελέγχθηκαν οι ετικέτες.':' Δεν δόθηκαν διαγνωστικές ετικέτες.'))+
        cells([[s.activeGroups,'ενεργές ομάδες'],[s.neverTestedGroups,'ομάδες χωρίς τεστ'],[s.repeatedGroups,'ομάδες σε πολλά τεστ']])+
        '<p>Αρχεία που δεν εξετάστηκαν <b>'+s.neverTestedFiles+'</b>. Αρχεία που εξετάστηκαν επανειλημμένα <b>'+s.repeatedFiles+'</b>. Αρχεία με μεταβαλλόμενη εξαίρεση <b>'+s.unstableExclusions+'</b>.</p>'+
        table(['Σειρά CSV','Αρχεία τεστ','Ομάδες τεστ','Ένδειξη'],s.perFold.map(f=>['Τμήμα '+f.index,f.testFiles,f.testGroups,marker(f.status==='CLEAR',f.status)]),'Διαμερίσεις του σχεδίου')+
        note('Ο σχεδιασμός απαιτεί κάθε ενεργή ομάδα και κάθε ενεργό αρχείο ακριβώς μία φορά στο τεστ. Δεν ενδείκνυται για επαναλαμβανόμενη τυχαία δειγματοληψία. Για τα ευρήματα μιας διαμέρισης ελέγξτε το αντίστοιχο CSV μόνο του.'));
  }
  const pct=v=>v===null?'—':(100*v).toLocaleString('el-GR',{maximumFractionDigits:2});
  const timed=v=>v===null?'—':n(v);
  function paired(p,table,synthetic) {
    const methods=Object.entries(p.methods), comparisons=[['Άμεσες συνδέσεις',p.fullVsDirect],['Συνήθης διαδικασία',p.fullVsUsual]];
    return heading(synthetic?'Συνθετικές αποφάσεις για εξάσκηση':'Υπολογισμός από τις καταγραφές σας',
      note(synthetic?'Επινοημένα περιστατικά και χρόνοι. Δεν μετρήθηκε η αποτελεσματικότητα του εργαλείου.':'Η εφαρμογή δεν επιβεβαιώνει την ανεξαρτησία των διαχωρισμών ή την τυφλή κρίση των χειριστών.')+
      cells([[p.cases,'διαχωρισμοί'],[p.known,'με γνωστή κρίση αναφοράς'],[p.unknown,'χωρίς οριστική κρίση']])+
      table(['Μέθοδος','Ορθές','Λάθος αποδοχές','Λάθος απορρίψεις','Εκκρεμείς','Διάμεσος χρόνος σε δευτ.','Χρονομετρήσεις'],
        methods.map(([k,m])=>[names[k],m.correct,m.falseAccept,m.falseReject,m.pending,timed(m.medianSeconds),m.timed]),'Αποφάσεις ανά μέθοδο')+
      note('Κρίσεις αναφοράς υπέρ της αποδοχής <b>'+p.accepted+'</b>. Υπέρ της απόρριψης <b>'+p.rejected+'</b>. Οι εκκρεμότητες μετριούνται σε όλες τις περιπτώσεις και δεν παίρνουν μονάδα ορθότητας. Κενός χρόνος σημαίνει άγνωστο χρόνο.')+
      '<h3>Πλήρεις ομάδες σε σύγκριση με τις άλλες μεθόδους</h3>'+
      table(['Συγκριτής','Μόνο η πλήρης σωστή','Μόνο ο συγκριτής σωστός','Διαφορά σε ποσοστιαίες μονάδες','Όρια σε ποσοστιαίες μονάδες','Διαφορά χρόνου σε δευτ. (ζεύγη)'],
        comparisons.map(([label,m])=>[label,m.gains,m.losses,pct(m.delta),pct(m.lower)+' έως '+pct(m.upper),timed(m.medianSecondsDifference)+' ('+m.timedPairs+')']),'Ζευγαρωτή σύγκριση αποφάσεων')+
      note('Η διαφορά είναι οι πρόσθετες σωστές αποφάσεις μείον όσες χάθηκαν, ως ποσοστό όλων των γνωστών περιπτώσεων. Χωρίς γνωστή κρίση εμφανίζεται παύλα. Τα όρια εξετάζουν τις δύο δυνατές κρίσεις για κάθε άγνωστη περίπτωση και δεν είναι διαστήματα εμπιστοσύνης. Ο χρόνος είναι η διάμεσος των διαφορών ανά πλήρες ζεύγος, πλήρης μέθοδος μείον συγκριτής.')+
      (p.burden?'<h3>Φόρτος κατά δήλωση χειριστή</h3>'+table(['Μέθοδος','Εικόνες υπό εξέταση','Περιπτώσεις με μέτρηση','Περιττές κατά δήλωση','Περιπτώσεις με εκτίμηση'],Object.entries(p.burden).map(([k,b])=>[names[k],b.reviewedCases?b.reviewedImages:'—',b.reviewedCases,b.unnecessaryCases?b.unnecessaryImages:'—',b.unnecessaryCases]),'Φόρτος χειριστών')+note('Οι εκτιμήσεις του χειριστή δεν αποτελούν ανεξάρτητη κρίση για την αναγκαιότητα αποκλεισμού.'):''));
  }
  globalThis.HQPanels=Object.freeze({scope,wireScope,reference,connectivity,changes,folds,joint,paired,refText});
})();
