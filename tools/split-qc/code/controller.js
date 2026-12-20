;(function () {
  'use strict';
  const saved = __EVIDENCE__;
  const by = id => document.getElementById(id);
  const all = selector => [...document.querySelectorAll(selector)];
  const elNames = {train:'Εκπαίδευση',validation:'Επικύρωση',test:'Τεστ',excluded:'Εξαιρέσεις'};
  const integer = n => String(n).replace(/\B(?=(\d{3})+(?!\d))/g,'.');
  const mistakes = {
    LOCK_INVALID:'Απαιτείται το μικρό αρχείο αποτυπώματος που δημιουργήθηκε με αυτή την έκδοση.',
    LOCK_INVENTORY:'Η απογραφή διαφέρει από το αποθηκευμένο αποτύπωμα. Ελέγξτε εικόνες και αρχικό πίνακα.',
    LOCK_ASSIGNMENTS:'Η αρχική κατανομή διαφέρει από το αποθηκευμένο αποτύπωμα. Η σύγκριση διακόπηκε.',
    FOLD_COUNT:'Χρειάζονται μαζί 2 έως 20 αρχεία διαμερίσεων.',
    FOLD_INVENTORY:'Οι αναθέσεις πρέπει να αφορούν την ίδια αρχική απογραφή.',
    SPLIT_REQUIRED:'Προσθέστε την κατανομή πριν από τα προαιρετικά αρχεία.',
    REFERENCE_HEADER:'Η πρώτη γραμμή πρέπει να είναι Image Name,Subject,Capture.',
    REFERENCE_COVERAGE:'Το αρχείο προέλευσης πρέπει να καλύπτει όλα τα αρχικά ονόματα ακριβώς μία φορά.',
    REFERENCE_DUPLICATE:'Επαναλαμβάνεται όνομα στο αρχείο προέλευσης.',
    REFERENCE_CODE:'Οι κωδικοί προσώπου και λήψης αρχίζουν με λατινικό γράμμα ή ψηφίο και δέχονται επίσης τελεία, παύλα ή κάτω παύλα. Μέγιστο μήκος 128. Αφήστε κενά τα άγνωστα.',
    REFERENCE_BAD:'Κάθε εγγραφή προέλευσης χρειάζεται ακριβώς τρία πεδία.',
    PAIRED_ALIGNMENT:'Ελέγξτε ότι ο πίνακας χρόνων περιέχει τις ίδιες ακριβώς περιπτώσεις.',
    PAIRED_CASE:'Χρησιμοποιήστε σύντομους, μοναδικούς κωδικούς περιπτώσεων με λατινικά γράμματα ή ψηφία.',
    PAIRED_REFERENCE:'Η κρίση αναφοράς δέχεται μόνο accept, reject ή unknown.',
    PAIRED_DECISION:'Κάθε απόφαση πρέπει να είναι accept, reject ή pending.',
    PAIRED_TIME:'Χρειάζεται μη αρνητικός χρόνος με δεκαδική τελεία ή κενό πεδίο.',
    LOG_TIME:'Οι χρόνοι δεν συμφωνούν με τις χρονοσφραγίδες. Ελέγξτε την καταγραφή ή πιθανή αλλαγή του ρολογιού.',
    LOG_INVALID:'Ελέγξτε τα ιδιωτικά αρχεία αυτής της έκδοσης και τις αντίστοιχες κρίσεις Case,Reference.',
    LOG_REPEAT:'Κάθε διαχωρισμός απαιτεί τρεις διαφορετικές μεθόδους και τρεις διαφορετικούς αξιολογητές.',
    LOG_INCOMPLETE:'Κάθε περίπτωση χρειάζεται μία καταγραφή ανά μέθοδο και μία κρίση αναφοράς.',
    CSV_BAD:'Ελέγξτε τα εισαγωγικά, το πλήθος στηλών και τις κενές γραμμές στο CSV.',
    CSV_HEADER:'Ελέγξτε την πρώτη γραμμή, τη σειρά στηλών και το κόμμα ως διαχωριστικό.',
    CSV_EMPTY:'Ο πίνακας πρέπει να έχει επικεφαλίδα και τουλάχιστον μία γραμμή δεδομένων.',
    CSV_NAME:'Χρειάζεται απλό όνομα αρχείου, χωρίς διαδρομή ή κενά στα άκρα.',
    CSV_DUPLICATE:'Ένα όνομα αρχείου επαναλαμβάνεται ή διαφέρει μόνο σε πεζά και κεφαλαία ή στην κωδικοποίηση χαρακτήρων.',
    CSV_ID:'Υπάρχει κενός ή ασαφής κωδικός ασθενούς. Ελέγξτε και τα κενά στα άκρα.',
    CSV_LABEL:'Οι ετικέτες πρέπει να είναι GON+ ή GON-.',
    CSV_QUALITY:'Το Quality Score του HYGD χρειάζεται αριθμό από 1 έως 10, με τελεία για τα δεκαδικά.',
    CSV_SPLIT:'Στη στήλη Split επιτρέπονται train, validation, val, test και excluded.',
    CSV_LIMIT:'Ο πίνακας υπερβαίνει τα 4 MiB ή τις 10.000 εγγραφές.',
    FILE_SELECTION:'Επιλέξτε τον φάκελο που περιέχει το Labels.csv και τον υποφάκελο Images με όλα τα αρχικά αρχεία. Ελέγξτε ότι τα ονόματα ταιριάζουν ακριβώς.',
    FILE_COUNT:'Το πλήθος των αρχείων εικόνας διαφέρει από τις εγγραφές του Labels.csv.',
    FILE_DUPLICATE:'Διπλό όνομα αρχείου εικόνας. Επιλέξτε έναν ενιαίο φάκελο Images.',
    FILE_SIZE:'Κενό αρχείο ή υπέρβαση του ορίου 64 MiB ανά εικόνα ή 8 GiB στο σύνολο.',
    FILE_READ:'Αδυναμία ανάγνωσης. Ελέγξτε ότι τα αρχεία είναι διαθέσιμα τοπικά και επιλέξτε ξανά τον φάκελο.',
    SPLIT_COVERAGE:'Κάθε εικόνα του Labels.csv πρέπει να υπάρχει και στον πίνακα Split ακριβώς μία φορά. Για εξαιρέσεις χρησιμοποιήστε excluded.',
    SPLIT_PARTITIONS:'Χρειάζεται τουλάχιστον μία εικόνα εκπαίδευσης (train) και μία εικόνα ελέγχου (test).',
    CRYPTO_MISSING:'Ο browser δεν διαθέτει την απαιτούμενη τοπική λειτουργία SHA-256. Ανοίξτε το αρχείο σε πρόσφατο Chrome ή χρησιμοποιήστε την έκδοση γραμμής εντολών.',
    UTF8_INVALID:'Αποθηκεύστε τους πίνακες σε UTF-8 με κόμμα ως διαχωριστικό.',
    RELEASE_MISMATCH:'Τα αρχεία δεν ταυτίζονται με την έκδοση 1.1.0 του HYGD. Ελέγξτε ότι περιλαμβάνονται όλες οι εικόνες και το αρχικό Labels.csv. Για άλλη συλλογή απενεργοποιήστε συνειδητά την απαίτηση πλήρους αντιστοιχίας.',
    NESTED:'Ο υποφάκελος Images περιέχει βαθύτερο φάκελο. Χρησιμοποιήστε ένα ενιαίο επίπεδο αρχείων.',
    REPLAY_DATA:'Η αναπαραγωγή απαιτεί το αρχικό, πλήρες HYGD 1.1.0.',
    REPLAY_MISMATCH:'Ο έλεγχος συμφωνίας με τις αναθέσεις αναφοράς απέτυχε. Το παράδειγμα δεν μπορεί να αναπαραχθεί.',
    TEMPLATE_NAMES:'Ορισμένα ονόματα δεν είναι κατάλληλα για ασφαλές πρότυπο CSV. Χρησιμοποιήστε την εσωτερική αναφορά JSON.',
    AUDIT_FAILURE:'Ο έλεγχος δεν ολοκληρώθηκε. Ελέγξτε τις εισόδους και χρησιμοποιήστε πρόσφατο browser.'
  };
  const errorText = err => Object.hasOwn(mistakes,err?.message) ? mistakes[err.message] : mistakes.AUDIT_FAILURE;
  const fail = code => {throw new Error(code);};
  function save(blob,name) {
    const url=URL.createObjectURL(blob);
    const a=document.createElement('a');
    a.href=url;
    a.download=name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),20000);
  }
  function json(data,name) {
    save(new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}),name+'.json');
  }
  function csv(data,name) {
    save(new Blob([data],{type:'text/csv;charset=utf-8'}),name+'.csv');
  }
  // HTML fragments below contain only fixed labels, numeric counts, and
  // whitelisted enum values. No paths, user text, IDs, CSV rows or hashes.
  function table(titles,rows,label,compact=true) {
    return '<div class="wide'+(compact?' compact':'')+'"><table aria-label="'+label+'"><thead><tr>'+
      titles.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+
      rows.map(row=>'<tr><th scope="row">'+row[0]+'</th>'+row.slice(1).map((v,i)=>'<td data-label="'+titles[i+1]+'">'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
  }
  const value = n => '<span class="count '+(n?'caution':'ok')+'">'+n+'</span>';
  function story(x) {
    const first=x.reconstruction.split;
    const second=x.retainOne.split;
    const group1=first.pairs.find(p=>p.a==='train'&&p.b==='test');
    const group2=second.pairs.find(p=>p.a==='train'&&p.b==='test');
    const outer=x.v6Outer.map(r=>r.split);
    const sum=x.inventory, t=x.sensitivity;
    const same = k => {
      const vs=outer.map(f=>f.pairs[0][k]);
      return Math.max(...vs)===Math.min(...vs) ? value(vs[0]) : Math.min(...vs)+'–'+Math.max(...vs);
    };
    return '<div class="panel"><div class="rowLine"><h2>Τι αλλάζει όταν αφαιρούμε τα αντίγραφα;</h2>'+
      '<span class="small">'+sum.files+' αρχεία &nbsp; / &nbsp; '+sum.ids+' κωδικοί &nbsp; / &nbsp; '+sum.groups+' ομάδες</span></div>'+
      table(['Σύγκριση','Κοινοί κωδικοί','Κοινά περιεχόμενα','Κοινές ομάδες'],[
        ['Αρχικός διαχωρισμός ανά κωδικό',value(group1.ids),value(group1.hashes),value(group1.groups)],
        ['Ίδιος διαχωρισμός, ένα αρχείο ανά ζεύγος',value(group2.ids),value(group2.hashes),value(group2.groups)],
        ['Ανά ομάδα, σε καθένα από τα 5 τμήματα του v6',same('ids'),same('hashes'),same('groups')]
      ],'Επικαλύψεις μεταξύ συνόλων')+
      '<p class="under">Οι δύο πρώτες γραμμές συγκρίνουν εκπαίδευση και τεστ. Στο v6 συγκρίνουμε κάθε τμήμα ελέγχου με όλες τις υπόλοιπες εικόνες, μαζί με την εσωτερική επικύρωση.</p>'+
      '<div class="insight"><b>'+integer(t.changedGate)+' / '+integer(t.cases)+'</b>'+
      '<p>Σε πόσες επιλογές ενός αρχείου ανά ζεύγος άλλαξε η απόφαση για παύση; <strong>Σε καμία.</strong> Ο έλεγχος άμεσων συνδέσεων έδινε πάντα τουλάχιστον ένα σήμα. Η πλήρης ομαδοποίηση έδειξε και δεύτερη ομάδα σε '+t.oneDirect+' επιλογές όπου ο άμεσος κανόνας έδειξε μόνο μία.</p></div>'+
      '<p class="under">Μόνο '+t.contentAllocations+' διαφορετικές κατανομές περιεχομένου. Όλες οι παραλλαγές προέρχονται από τον ίδιο αρχικό διαχωρισμό. Στη v6 οι '+x.jointFolds.activeGroups+' ομάδες και τα '+sum.uniqueHashes+' ενεργά αρχεία εξετάστηκαν από μία φορά στα πέντε εξωτερικά τμήματα.</p>'+
      '<details class="info" style="border-top:0;padding:16px 0 0"><summary>Πώς προκύπτουν οι αριθμοί;</summary>'+
      '<p>Ο άμεσος έλεγχος συνδέει δύο κωδικούς αν μοιράστηκαν ίδιο αρχείο στον αρχικό κατάλογο και έχουν ακόμη ενεργές εγγραφές σε διαφορετικά σύνολα. Στις '+t.bothDirect+' επιλογές έδωσε σήμα και στις δύο ομάδες. Στις '+t.withTwo+' επιλογές η πλήρης μέθοδος έβρισκε και τις δύο.</p>'+
      '<p>Βρήκαμε '+sum.duplicateSets+' ζεύγη πανομοιότυπων αρχείων στο HYGD. Σε '+sum.crossIdSets+' ζεύγη οι κωδικοί διέφεραν. Από κάθε ζεύγος κρατάμε ένα αρχείο, άρα υπάρχουν 2 στην 10η δύναμη, δηλαδή '+integer(t.cases)+' επιλογές. Όλες αφήνουν '+sum.uniqueHashes+' διαφορετικά περιεχόμενα. Εξετάζουμε δυνατές επιλογές στο ίδιο υλικό, χωρίς νέα εκπαίδευση μοντέλου.</p>'+
      '<p>Στις δύο κοινές ομάδες υπάρχουν και άλλες εικόνες που έχουν μοναδικό περιεχόμενο σε κάθε πλευρά. Η αφαίρεση του δεύτερου αντιγράφου δεν αρκεί για να τις μετακινήσει. Ο κανόνας αφορά τις συνδέσεις του αρχικού αρχείου και δεν ταυτοποιεί πρόσωπα.</p>'+
      '<p>Με κριτήριο το πρώτο όνομα αρχείου σε λεξικογραφική σειρά, το τεστ περιλαμβάνει '+second.counts.test+' εικόνες. Δύο ζεύγη βρίσκονται εκατέρωθεν εκπαίδευσης και τεστ. Τα υπόλοιπα οκτώ είναι εσωτερικά της εκπαίδευσης. Από τις επιλογές ονόματος προκύπτουν '+t.idAllocations+' αντιστοιχίσεις περιεχομένου σε κωδικούς και μόλις '+t.contentAllocations+' κατανομές περιεχομένου στα σύνολα. Στις '+integer(t.cases)+' επιλογές το τεστ έχει 97 εικόνες σε 256 περιπτώσεις, 98 σε 512 και 99 σε 256.</p>'+
      table(['Σχέδιο','Εκπαίδευση','Επικύρωση','Τεστ','Εξαιρέσεις'],[
         ['Αρχικό',first.counts.train,first.counts.validation,first.counts.test,first.counts.excluded],
         ['Μία ανά ζεύγος',second.counts.train,second.counts.validation,second.counts.test,second.counts.excluded]
      ],'Ανακατασκευή διαχωρισμού 42')+
      '<p>Ο χωριστός σχεδιασμός v6 διατήρησε ενωμένες τις ομάδες και μοίρασε τις 737 εικόνες σε πέντε τμήματα. Το μηδέν αφορά τις συγκεκριμένες επικαλύψεις.</p>'+
      table(['Τμήμα v6','Λοιπές εικόνες','Τεστ','Εξαιρέσεις','Κοινές ομάδες'],outer.map((f,i)=>['Τμήμα '+(i+1),f.counts.train,f.counts.test,f.counts.excluded,f.crossGroups]),'Πέντε διαμερίσεις v6')+
      '</details></div>';
  }
  by('story').innerHTML=story(saved);
  by('scopeStory').innerHTML=HQPanels.scope(saved.scopeAnalysis,table,true);
  HQPanels.wireScope(by('scopeStory'),saved.scopeAnalysis);
  by('hit').textContent=saved.reconstruction.split.testFilesSeenInTrain;
  by('denom').textContent=saved.reconstruction.split.counts.test;
  by('saveEvidence').onclick=()=>json(saved,'HYGD-saved-student-reconstruction');

  // 1-pixel synthetic PNG controls; the two X files have identical bytes.
  const sourcePng=["iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg4GIFAAAdABAbOYUYAAAAAElFTkSuQmCC","iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOw4WIFAADRAEw5/LZEAAAAAElFTkSuQmCC","iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGOo4GIFAAGFAIitTrETAAAAAElFTkSuQmCC"];
  const demoNames=['a.png','b.png','c.png','d.png'];
  const codes=['Α','Β','Β','Γ'],letters=['Χ','Χ','Υ','Ζ'];
  const demoSplit = [
    ['train','test','test','test'],
    ['train','excluded','test','test'],
    ['train','excluded','train','test']
  ];
  function demoInput(step) {
    const labelsText='Image Name,Patient,Label\n'+demoNames.map((name,i)=>name+','+codes[i]+','+(i===3?'GON-':'GON+')).join('\n');
    const splitText='Image Name,Split\n'+demoNames.map((name,i)=>name+','+demoSplit[step][i]).join('\n');
    const files=demoNames.map((name,i)=>{
      const b=Uint8Array.from(atob(sourcePng[[0,0,1,2][i]]),c=>c.charCodeAt(0));
      return {name,size:b.length,read:async()=>b.slice()};
    });
    return {labelsText,splitText,files};
  }
  let demoStep=0,demoToken=0;
  async function renderDemo(step) {
    const stamp=++demoToken;
    demoStep=step;
    by('demoSources').hidden=true;
    by('cases').replaceChildren();by('caseResult').replaceChildren();
    by('controlOutput').replaceChildren();by('safetyDemo').open=false;
    by('reExport').open=false;by('limitResult').replaceChildren();
    all('[data-demo]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.demo)===step)));
    const region=by('demoOutput');
    region.textContent='Υπολογισμός…';
    by('nextDemo').textContent=['Εξαίρεση του δεύτερου Χ','Υποθετική αλλαγή της κατανομής','Επανάληψη'][step];
    try {
      const result=await HQAudit.run(demoInput(step));
      if (stamp!==demoToken) return;
      const p=result.report.summary.split;
      const v=[p.crossIds,p.crossHashes,p.crossGroups];
      if (v.join()!==['0,1,1','0,0,1','0,0,0'][step] || result.report.status!==['BLOCK','BLOCK','CLEAR'][step]) fail('AUDIT_FAILURE');
      const message=[
        ['Το ίδιο αρχείο και στα δύο σύνολα','Το Χ εμφανίζεται στην εκπαίδευση με κωδικό Α και στο τεστ με κωδικό Β. Η απλή σύγκριση των κωδικών δεν το εντοπίζει.'],
        ['Οι Α και Β παραμένουν συνδεδεμένοι','Το δεύτερο Χ δεν μετρά στο τεστ. Συνδέει όμως τους Α και Β στον αρχικό πίνακα. Η εικόνα Υ του Β είναι ακόμη στο τεστ, ενώ το Χ του Α στην εκπαίδευση.'],
        ['Η ομάδα έμεινε μαζί. Τι άλλαξε;','Το Χ και η Υ ανήκουν τώρα στην εκπαίδευση. Η Ζ μένει στο τεστ. Το τεστ άλλαξε. Αν ήταν προκαθορισμένο, αυτή η πρόταση θα απορριπτόταν.']
      ][step];
      const fields=['Κοινοί κωδικοί','Κοινά περιεχόμενα','Κοινές ομάδες'];
      region.innerHTML='<div class="panel demoGrid"><div><div class="wide"><table aria-label="Συνθετικές εικόνες"><thead><tr><th>Αρχείο</th><th>Κωδικός</th><th>Περιεχόμενο</th><th>Χρήση</th></tr></thead><tbody>'+
        result.details.map((d,i)=>'<tr class="'+(i<2?'same ':'')+(d.split==='excluded'?'muted':'')+'"><th scope="row">'+demoNames[i]+'</th><td>'+codes[i]+'</td><td>'+letters[i]+'</td><td>'+(d.split==='excluded'?'Εξαίρεση':elNames[d.split])+'</td></tr>').join('')+
        '</tbody></table></div><p class="under">Ίδιο γράμμα στη στήλη «Περιεχόμενο» σημαίνει απολύτως ίδια αρχεία. Οι εικόνες a, b και c συνδέονται από την αρχή.</p></div>'+
        '<div class="answer '+(step===2?'clear':'')+'"><div class="source '+(step===2?'ok':'caution')+'">'+(step===2?'Χωρίς ανιχνεύσιμη επικάλυψη':'Παύση για έλεγχο προέλευσης')+'</div><h2>'+message[0]+'</h2>'+
        '<div class="metrics">'+v.map((n,i)=>'<div class="stat"><div class="'+(n?'caution':'ok')+'">'+n+'</div>'+fields[i]+'</div>').join('')+'</div><p>'+message[1]+'</p></div></div>'+
        '<p class="msg"><strong>Όριο του παραδείγματος.</strong> Η σύνδεση δεν ταυτοποιεί πρόσωπα. Η μετακίνηση της Υ είναι υποθετική και προηγείται της εκπαίδευσης. Δεν αλλάζουμε το τεστ εκ των υστέρων.</p>';
      if(step===1) renderSources(result);
      if(step===2) {
        const joint=HQAudit.supplement(result,demoInput(1).splitText).summary;
        if(joint.status!=='BLOCK'||joint.changes.testRemoved!==1)fail('AUDIT_FAILURE');
        region.insertAdjacentHTML('beforeend',HQPanels.joint(joint,table));
      }
    } catch (e) {if (stamp===demoToken) region.textContent=errorText(e);}
  }
  function renderSources(result) {
    const pick=by('cases'), out=by('caseResult');
    const items=HQScenarios.list();
    const view=i=>{
      const item=items[i], reference=result.provenance(item.referenceText).summary;
      if(reference.status!==item.expected)fail('AUDIT_FAILURE');
      [...pick.children].forEach((b,j)=>b.setAttribute('aria-pressed',String(i===j)));
      out.replaceChildren();
      for(const [tag,text] of [['h3',item.question],['p',item.answer],['p',
        'Ένδειξη από τη δομή των αρχείων • BLOCK. Ανεξάρτητη καταγραφή • '+HQPanels.refText[reference.status]+'.']]){
        const line=document.createElement(tag);line.textContent=text;out.append(line);
      }
    };
    items.forEach((s,i)=>{
      const b=document.createElement('button');b.textContent=s.title;
      b.className='secondary';b.onclick=()=>view(i);pick.append(b);
    });
    by('demoSources').hidden=false;
    view(0);
  }
  by('controlDemo').onclick=async()=>{
    const token=demoToken, region=by('controlOutput');
    region.textContent='Έλεγχος…';
    try {
      const first=await HQAudit.run(demoInput(2));
      if(token!==demoToken)return;
      const second=first.compare('Image Name,Split\na.png,test\nb.png,excluded\nc.png,test\nd.png,train');
      const repeat=HQFolds.check([first,first]).summary;
      const plan=HQFolds.check([first,second]).summary;
      const lock=HQAudit.supplement(second,demoInput(2).splitText).summary;
      if(plan.status!=='CLEAR'||repeat.status!=='BLOCK'||lock.status!=='BLOCK')fail('AUDIT_FAILURE');
      region.innerHTML='<p>Οι κατανομές Α και Β εναλλάσσουν την εκπαίδευση με το τεστ. Και οι δύο παίρνουν CLEAR χωριστά. Ως αντικατάσταση του Α, το Β απορρίπτεται. Ως δεύτερο τμήμα του ίδιου προσχεδιασμένου ελέγχου, συμπληρώνει το Α.</p>'+
        table(['Ερώτηση','Αποτέλεσμα'],[
          ['Αντικατάσταση του Α με το Β με σταθερό τεστ',lock.status],
          ['Ίδιο τμήμα δύο φορές (Α και Α)',repeat.status],
          ['Συμπληρωματικά τμήματα (Α και Β)',plan.status]
        ],'Δοκιμή διαφορετικών πρωτοκόλλων')+
        '<p>Με την επανάληψη του Α, μία ομάδα λείπει από το τεστ και η άλλη εξετάζεται δύο φορές.</p>';
    }catch(e){if(token===demoToken)region.textContent=errorText(e);}
  };
  // Counterexample, same decoded RGB values, an additional PNG tEXt chunk.
  // Source image index 0 is 69 bytes. The modified file is 90 bytes.
  by('metadataDemo').onclick=async()=>{
    const token=demoToken;
    const region=by('limitResult');
    region.textContent='Έλεγχος…';
    try {
      const inp=demoInput(0);
      const old=await HQAudit.run(inp);
      const bytes=Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg4GIFAAAdABAbOYUYAAAACXRFWHROb3RlAERlbW/olyYiAAAAAElFTkSuQmCC'),c=>c.charCodeAt(0));
      inp.files[1]={name:'b.png',size:bytes.length,read:async()=>bytes.slice()};
      const now=await HQAudit.run(inp);
      if(token!==demoToken)return;
      const before=old.report.summary.split, after=now.report.summary.split;
      if(before.crossHashes!==1 || after.crossHashes!==0 || after.crossGroups!==0)fail('AUDIT_FAILURE');
      region.innerHTML='<p class="caution"><strong>Η κοινή εικόνα διέφυγε.</strong> Το αρχείο των 69 bytes έγινε 90 bytes. Η σύγκριση με το πρωτότυπο έδωσε '+after.crossHashes+' κοινά αποτυπώματα, ενώ πριν έδινε '+before.crossHashes+'. Η τιμή του εικονοστοιχείου έμεινε ίδια.</p><p>Πρόκειται για ελεγχόμενο συνθετικό παράδειγμα. Το εργαλείο διαβάζει τα bytes και δεν συγκρίνει τις αποκωδικοποιημένες εικόνες.</p>';
    }catch(e){if(token===demoToken)region.textContent=errorText(e);}
  };
  all('[data-demo]').forEach(b=>b.onclick=()=>renderDemo(Number(b.dataset.demo)));
  by('nextDemo').onclick=()=>renderDemo((demoStep+1)%3);
  by('sampleSplit').onclick=()=>csv(demoInput(1).splitText+'\r\n','synthetic-split-template');

  function renderReport(report) {
    const s=report.summary, p=s.split;
    const descriptions={
      BLOCK:'Ελέγξτε το εύρημα πριν προχωρήσετε',
      REVIEW:'Χρειάζεται ανθρώπινος έλεγχος',
      CLEAR:'Δεν βρέθηκε δομική επικάλυψη',
      NO_SPLIT:'Ολοκληρώθηκε μόνο η απογραφή'
    };
    const exact=report.dataset==='HYGD-1.1.0';
    const source=exact?'Πλήρης αντιστοιχία με το HYGD 1.1.0':'Άλλη ή μερική συλλογή. Ο έλεγχος περιορίζεται στα αρχεία που δόθηκαν.';
    const items=[];
    if(p?.crossGroups) items.push('Ομάδες που μοιράστηκαν σε περισσότερα ενεργά σύνολα ('+p.crossGroups+'). Ελέγξτε τις αρχικές συνδέσεις πριν επαναλάβετε τον διαχωρισμό.');
    if(p?.crossHashes) items.push('Υπάρχουν ταυτόσημα αρχεία σε διαφορετικά σύνολα. Εξετάστε την προέλευση κάθε αντιγράφου.');
    if(p?.crossIds) items.push('Κοινοί κωδικοί ανάμεσα σε ενεργά σύνολα, '+p.crossIds+'.');
    if(s.conflictHashes) items.push('Πανομοιότυπα αρχεία με αντίθετες ετικέτες σε '+s.conflictHashes+' περιπτώσεις. Ελέγξτε τις αρχικές καταγραφές.');
    if(s.conflictGroups) items.push('Ομάδες με διαφορετικές ετικέτες, '+s.conflictGroups+'. Ελέγξτε αν αφορούν διαφορετικά μάτια ή επισκέψεις.');
    if(s.formats.OTHER) items.push('Αρχεία χωρίς αναγνωρίσιμη κεφαλίδα JPEG ή PNG, '+s.formats.OTHER+'. Ελέγξτε τα πρωτότυπα.');
    if(!report.labelsProvided) items.push('Δεν δόθηκαν διαγνωστικές ετικέτες. Η συμφωνία τους δεν ελέγχθηκε.');
    if(!p) items.push('Δεν δόθηκε αρχείο διαχωρισμού. Η επικάλυψη παραμένει άγνωστη.');
    if(p && Object.values(p.withinCopies).some(Boolean)) items.push('Επιπλέον αντίγραφα μέσα στο ίδιο σύνολο. Ελέγξτε αν μετρούν περισσότερες από μία φορές.');
    if(s.extensionMismatches) items.push('Αρχεία με διαφορετική κατάληξη από την ένδειξη της κεφαλίδας, '+s.extensionMismatches+'. Η διαφορά αυτή δεν συνιστά από μόνη της σφάλμα ετικέτας.');
    return '<div class="outcome '+report.status.toLowerCase()+'"><div class="source '+(exact?'ok':'caution')+'">Τοπικός έλεγχος &nbsp; / &nbsp; '+source+'</div><h2>'+descriptions[report.status]+'</h2>'+
      '<div class="summaryLine"><span><strong>'+s.files+'</strong> αρχεία</span><span><strong>'+s.ids+'</strong> κωδικοί</span><span><strong>'+s.uniqueHashes+'</strong> διαφορετικά περιεχόμενα</span><span><strong>'+s.groups+'</strong> ομάδες διαχωρισμού</span></div>'+
      (p?table(['Ζεύγος συνόλων','Κοινοί κωδικοί','Κοινά περιεχόμενα','Κοινές ομάδες'],p.pairs.map(r=>[elNames[r.a]+' / '+elNames[r.b],value(r.ids),value(r.hashes),value(r.groups)]),'Επικαλύψεις')+
        '<p><b>'+p.testFilesSeenInTrain+' από '+p.counts.test+'</b> αρχεία του τεστ με ίδιο περιεχόμενο στην εκπαίδευση.</p>':'')+
      '<p>Σύνολα πανομοιότυπων αρχείων <b>'+s.duplicateSets+'</b>. Από αυτά, <b>'+s.crossIdSets+'</b> αφορούν διαφορετικούς κωδικούς. Οι αρχικές συνδέσεις περιλαμβάνουν και τις εξαιρέσεις.</p>'+
      (items.length?'<ul>'+items.map(x=>'<li>'+x+'</li>').join('')+'</ul>':'')+
      (p?'<p class="small">'+Object.keys(elNames).map(k=>elNames[k]+' '+p.counts[k]).join(' &nbsp; / &nbsp; ')+'</p>':'')+
      '<p class="small">Το αποτέλεσμα αφορά τους δηλωμένους κωδικούς και το ακριβές περιεχόμενο των αρχείων. Δεν αποδεικνύει ανεξαρτησία προσώπων ή απουσία επανεξαγωγών.</p>'+
      '<details><summary>Αναλυτικές καταμετρήσεις</summary>'+
      '<p>Ομάδες που συνδέουν διαφορετικούς κωδικούς '+s.linkedGroups+'. Επιπλέον αντίγραφα στο αρχικό υλικό '+s.extraCopies+'. Κωδικοί με διαφορετικές ετικέτες '+(s.conflictIds??'—')+'.</p>'+
      '<p>Κεφαλίδες JPEG '+s.formats.JPEG+', PNG '+s.formats.PNG+', άγνωστες '+s.formats.OTHER+'. Ο έλεγχος μορφής δεν περιλαμβάνει αποκωδικοποίηση εικόνων.</p>'+
      (p?'<p>Επιπλέον αντίγραφα μέσα στην εκπαίδευση '+p.withinCopies.train+', στην επικύρωση '+p.withinCopies.validation+', στο τεστ '+p.withinCopies.test+'.</p>':'')+'</details></div>';
  }

  let seq=0,localResult=null,labelsText=null,active=false;
  let mode='single',aggregate=null,supplement=null,plan=null;
  const dir=by('dataDir'), split=by('splitFile'), baseline=by('baseline'), reference=by('reference'), folds=by('folds');
  const personal=['emptySplit','savePrivate','emptyReference'];
  const clearPrivate=()=>{
    by('confirmLocal').checked=false;
    personal.forEach(k=>by(k).disabled=true);
    by('privateBlock').hidden=true;
    by('localPaths').replaceChildren();
  };
  function notice(msg,error=false) {
    by('notice').className=error?'error':'';
    by('notice').textContent=msg;
  }
  function invalidate() {
    seq++;localResult=null;labelsText=null;active=false;
    aggregate=null;supplement=null;plan=null;
    const isPlan=mode==='folds';
    const filesReady=Boolean(dir.files.length);
    by('progress').hidden=true;
    by('run').disabled=!filesReady || (isPlan && folds.files.length<2);
    split.disabled=!filesReady||isPlan;
    folds.disabled=!filesReady||!isPlan;
    by('lock').disabled=!baseline.files.length||split.disabled||!split.files.length;
    baseline.disabled=reference.disabled=split.disabled||!split.files.length;
    by('oneFile').hidden=isPlan;by('foldFile').hidden=!isPlan;by('extras').hidden=isPlan;
    by('sampleSplit').hidden=isPlan;
    by('extraStatus').textContent=isPlan?
      (folds.files.length?'Επιλεγμένες διαμερίσεις • '+folds.files.length:'Επιλέξτε όλες τις διαμερίσεις του σχεδίου μαζί.'):
      (baseline.files.length?'Έλεγχος αρχικής κατανομής. ':'')+
      (reference.files.length?'Αντιπαραβολή με ανεξάρτητη καταγραφή. ':'');
    if(by('lock').files.length)by('extraStatus').textContent+='Έλεγχος αποτυπώματος.';
    by('exports').hidden=by('private').hidden=true;
    by('verify').disabled=false;
    by('computed').replaceChildren();by('verified').replaceChildren();
    by('removeSplit').hidden=!split.files.length;
    by('private').open=false;
    clearPrivate();notice('');
  }
  function clearSupplemental() {baseline.value='';reference.value='';by('lock').value='';}
  function clearSelections() {
    split.value='';folds.value='';clearSupplemental();by('extras').open=false;
  }
  function switchMode(next) {
    mode=next;
    all('[data-mode]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.mode===mode)));
    clearSelections();invalidate();
  }
  function reset() {
    dir.value='';by('strict').checked=true;
    by('selection').textContent='';by('how').open=false;
    switchMode('single');
  }
  all('[data-mode]').forEach(b=>b.onclick=()=>{if(mode!==b.dataset.mode)switchMode(b.dataset.mode);});
  function folder() {
    let labels;
    const files=[];
    const roots=new Set();
    for(const entry of dir.files) {
      const parts=entry.webkitRelativePath.split('/');
      roots.add(parts[0]);
      if(parts.length===2 && parts[1]==='Labels.csv') {
        if (labels) fail('FILE_SELECTION');
        labels=entry;
      } else if (parts[1]==='Images') {
        if(parts.length!==3) fail('NESTED');
        if(['.DS_Store','Thumbs.db'].includes(entry.name)) continue;
        files.push({name:entry.name,size:entry.size,read:async()=>new Uint8Array(await entry.arrayBuffer())});
      }
    }
    if(!labels || !files.length || roots.size!==1) fail('FILE_SELECTION');
    return {labels,files};
  }
  async function readCSV(f) {
    if(f.size>4194304)fail('CSV_LIMIT');
    let bytes;
    try{bytes=await f.arrayBuffer();}catch {fail('FILE_READ');}
    try{return new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes);}catch{fail('UTF8_INVALID');}
  }
  dir.onchange=()=>{
    const discarded=Boolean(split.files.length||folds.files.length);
    clearSelections(); invalidate();by('selection').textContent='';
    if(!dir.files.length)return;
    if(discarded)notice('Ο φάκελος άλλαξε. Επιλέξτε ξανά τις κατανομές για τη νέα απογραφή.');
    try {
      const f=folder();
      by('selection').textContent=f.files.length+' αρχεία στον φάκελο Images και ένας πίνακας Labels.csv.';
    }catch(e){by('run').disabled=true;notice(errorText(e),true);}
  };
  split.onchange=()=>{
    const discarded=baseline.files.length||reference.files.length;
    clearSupplemental();invalidate();
    if(discarded)notice('Η νέα κατανομή άλλαξε. Επιλέξτε ξανά τα κατάλληλα προαιρετικά αρχεία.');
  };
  baseline.onchange=()=>{by('lock').value='';invalidate();};
  for (const f of [by('lock'),reference,folds,by('strict')]) f.onchange=invalidate;
  by('clearExtras').onclick=()=>{clearSupplemental();invalidate();};
  by('removeSplit').onclick=()=>{split.value='';clearSupplemental();invalidate();};
  by('reset').onclick=reset;
  by('run').onclick=async()=>{
    if(active)return;
    invalidate();
    const epoch=seq;
    active=true;
    by('run').disabled=true;by('progress').hidden=false;by('progress').value=0;
    notice('Έλεγχος αντιστοίχισης αρχείων…');
    try{
      const data=folder(), isPlan=mode==='folds', strict=by('strict').checked;
      const sets=isPlan?[...folds.files]:[...split.files];
      if(isPlan && (sets.length<2 || sets.length>20))fail('FOLD_COUNT');
      const prior=baseline.files[0], records=reference.files[0], lock=by('lock').files[0];
      const csvText=await readCSV(data.labels);
      const splitText=sets[0]?await readCSV(sets[0]):null;
      const baseText=prior?await readCSV(prior):null, refText=records?await readCSV(records):null;
      if(epoch!==seq)return;
      const result=await HQAudit.run({labelsText:csvText,splitText,files:data.files,onProgress(n,total){
        if(epoch!==seq)fail('AUDIT_FAILURE');
        if(n===total||n===1||n%20===0){
          by('progress').value=n/total;notice('Ανάγνωση '+n+' από '+total+' αρχεία…');
        }
      }});
      if(epoch!==seq)return;
      const r=result.report;
      if(strict && r.dataset!=='HYGD-1.1.0')fail('RELEASE_MISMATCH');
      let rendered='',sub=null,joint=null,publicData=r;
      if(isPlan) {
        const audits=[{details:result.details,report:r}];
        for(const f of sets.slice(1)) {
          const assignment=await readCSV(f);
          if(epoch!==seq)return;
          const item=result.compare(assignment);
          audits.push({report:item.report,details:item.details});
        }
        const checked=HQFolds.check(audits);
        joint={...checked,audits};
        rendered=HQPanels.folds(checked.summary,table);
        publicData={folds:checked.summary};
      } else {
        if(prior||records) {
          sub=HQAudit.supplement(result,baseText,refText);
          publicData=sub.summary;
          publicData.baselineVerified=lock?await HQChanges.verifyLock(sub.before,await readCSV(lock)):null;
          rendered+=HQPanels.joint(publicData,table)+'<h2 class="struct">Δομικός έλεγχος της νέας κατανομής</h2>';
        }
        rendered+=renderReport(r)+HQPanels.connectivity(r,table)+HQPanels.scope(r.scopeAnalysis,table);
      }
      if(epoch!==seq)return;
      by('computed').innerHTML=rendered;
      localResult=result;labelsText=csvText;aggregate=publicData;
      supplement=sub;plan=joint;
      by('exports').hidden=by('private').hidden=false;
      by('verify').hidden=r.dataset!=='HYGD-1.1.0'||Boolean(r.summary.split);
      by('armButtons').hidden=isPlan||!r.summary.split;
      notice('');by('computed').scrollIntoView({block:'start'});
    }catch(e){if(epoch===seq) notice(errorText(e),true);}
    finally{if(epoch===seq){active=false;by('run').disabled=!dir.files.length;by('progress').hidden=true;}}
  };
  by('verify').onclick=async()=>{
    if(!localResult || active)return;
    const epoch=seq;
    by('verify').disabled=true;
    try {
      const replay=await HQReplay.replay(localResult,labelsText);
      if (epoch!==seq) return;
      by('verified').innerHTML='<div class="outcome"><div class="source">Νέος υπολογισμός από τα τοπικά αρχεία</div><h2>Αναπαραγωγή του φοιτητικού παραδείγματος</h2><p>Τα αποτυπώματα και των επτά κατανομών συμφωνούν με τα στοιχεία αναφοράς. Η αναπαραγωγή αφορά μόνο τις συγκεκριμένες κατανομές του φοιτητικού έργου.</p></div>'+HQPanels.scope(replay.scopeAnalysis,table)+story(replay)+'<div class="actions hidePrint"><button class="secondary" id="saveReplay">Λήψη νέας αναπαραγωγής JSON</button></div>';
      by('saveReplay').onclick=()=>json(replay,'HYGD-local-student-replay');
      by('verified').scrollIntoView({block:'start'});
    }catch(e){if(epoch===seq){notice(errorText(e),true);by('verify').disabled=false;}}
  };
  by('print').onclick=()=>{if(localResult)window.print();};
  by('saveLocal').onclick=()=>{if(aggregate)json(aggregate,'Split-QC-local-'+(aggregate.status??aggregate.folds.status));};
  function showPaths() {
    const host=by('localPaths');
    host.replaceChildren();
    if(plan || !localResult?.paths?.length)return;
    const selector=document.createElement('select'), route=document.createElement('ol');
    const label=document.createElement('label');
    label.htmlFor=selector.id='pathChoice';label.textContent='Αρχική ομάδα και όριο';
    const options=localResult.paths;
    options.forEach((p,i)=>{
      const option=document.createElement('option');
      option.value=String(i);
      option.textContent=p.group+' · '+elNames[p.a]+' / '+elNames[p.b]+
        (p.viaExcluded?' · μέσω εξαίρεσης':' · ενεργή διαδρομή');
      selector.append(option);
    });
    selector.onchange=()=>{
      route.replaceChildren();
      for (const step of options[Number(selector.value)].steps) {
        const line=document.createElement('li');
        const via=step.via===null?'':step.via==='file'?'Ίδιο αρχείο → ':'Ίδιος κωδικός → ';
        line.textContent=via+step.name+' · '+elNames[step.split];
        if(step.split==='excluded')line.className='caution';
        route.append(line);
      }
    };
    host.append(label,selector,route);selector.onchange();
  }
  by('confirmLocal').onchange=()=>{
    if(!localResult || !by('confirmLocal').checked){clearPrivate();return;}
    personal.forEach(k=>by(k).disabled=false);
    by('privateBlock').hidden=false;
    showPaths();
  };
  by('private').ontoggle=()=>{if(!by('private').open)clearPrivate();};
  const permission=()=>localResult&&by('private').open&&by('confirmLocal').checked;
  by('savePrivate').onclick=async()=>{
    if(!permission())return;
    const epoch=seq, result=localResult, sub=supplement, joint=plan;
    by('savePrivate').disabled=true;
    try {
      const inventory=await result.inventoryFingerprint();
      const vector=async rows=>({assignments:rows[0].split===null?null:await HQChanges.fingerprint(rows),files:rows});
      const details=joint?
        {folds:await Promise.all(joint.audits.map(x=>vector(x.details))),anomalies:joint.details}:
        {...await vector(result.details),paths:result.paths,scopeRows:result.scopeDetails,
          baseline:sub?.before?await HQChanges.fingerprint(sub.before.details):null,
          changes:sub?.changes??null,sourceChecks:sub?.provenance??null};
      if(seq!==epoch||!permission())return;
      json({warning:'Private local record with filenames. Keep restricted. Review flags do not authorize deletion.',
        version:HQAudit.VERSION,createdAt:new Date().toISOString(),inventory,report:aggregate,...details},'PRIVATE-local-review');
    }catch(e){if(epoch===seq)notice(errorText(e),true);}
    finally{if(epoch===seq)by('savePrivate').disabled=!permission();}
  };
  for(const [id,arm] of [['directList','direct'],['fullList','full']]) {
    by(id).onclick=()=>{
      if(!permission()||plan||!localResult.report.summary.split)return;
      const packet=localResult.reviewPacket(arm);
      if(arm==='full')packet.paths=localResult.paths;
      json(packet,'PRIVATE-'+arm+'-findings');
    };
  }
  by('makeLock').onclick=async()=>{
    if(!permission()||plan||!localResult.report.summary.split)return;
    const token=seq;
    try {
      const pair=await HQChanges.makeLock(localResult);
      if(token===seq&&permission())json(pair,'PRIVATE-split-lock');
    }catch(e){if(token===seq)notice(errorText(e),true);}
  };
  function template(isReference) {
    if(!permission())return;
    if(localResult.details.some(d=>!/^[a-zA-Z0-9][a-zA-Z0-9_.-]*$/.test(d.name))) {
      notice(mistakes.TEMPLATE_NAMES,true);
      by('notice').scrollIntoView({block:'nearest'});return;
    }
    const header=isReference?'Image Name,Subject,Capture':'Image Name,Split';
    const lines=localResult.details.map(d=>d.name+(isReference?',,':','));
    csv([header,...lines,''].join('\r\n'),isReference?'PRIVATE-reference-template':'PRIVATE-split-template');
  }
  by('emptySplit').onclick=()=>template(false);
  by('emptyReference').onclick=()=>template(true);
  const resetLog=HQCasebook.mount(by('logHost'),json);
  let studySource='csv', studyRun=0, lastStudy=null;
  const decisionTemplate='Case,Reference,Usual,Direct,Full\r\nC0001,reject,accept,accept,reject\r\nC0002,accept,accept,accept,reject\r\nC0003,reject,pending,reject,reject\r\nC0004,unknown,accept,accept,pending\r\n';
  const timeTemplate='Case,Usual,Direct,Full\r\nC0001,30,42,70\r\nC0002,20,30,50\r\nC0003,,52,60\r\nC0004,25,,64\r\n';
  const truthTemplate='Case,Reference\r\nC0001,unknown\r\n';
  function studyInputs() {
    studyRun++;lastStudy=null;by('pairedOutput').replaceChildren();by('studyNotice').textContent='';
    by('times').disabled=!by('decisions').files.length;
    by('caseTruth').disabled=!by('reviews').files.length;
    by('runStudy').disabled=studySource==='csv'?!by('decisions').files.length:
      !by('reviews').files.length||!by('caseTruth').files.length;
    by('saveStudy').hidden=true;
  }
  function resetStudy(next='csv') {
    for(const id of ['decisions','times','reviews','caseTruth'])by(id).value='';
    studySource=next;
    all('[data-source]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.source===next)));
    by('csvStudy').hidden=next!=='csv';by('logStudy').hidden=next!=='logs';
    by('downloadTimes').hidden=next==='logs';
    by('downloadDecisions').textContent=next==='csv'?'Υπόδειγμα αποφάσεων':'Υπόδειγμα κρίσεων αναφοράς';
    studyInputs();
  }
  all('[data-source]').forEach(x=>x.onclick=()=>{if(studySource!==x.dataset.source)resetStudy(x.dataset.source);});
  by('decisions').onchange=()=>{by('times').value='';studyInputs();};
  by('reviews').onchange=()=>{by('caseTruth').value='';studyInputs();};
  for(const id of ['times','caseTruth'])by(id).onchange=studyInputs;
  by('studyClear').onclick=()=>resetStudy(studySource);
  by('downloadDecisions').onclick=()=>studySource==='csv'?csv(decisionTemplate,'synthetic-decisions'):csv(truthTemplate,'synthetic-judgment');
  by('downloadTimes').onclick=()=>csv(timeTemplate,'synthetic-times');
  async function study(synthetic) {
    if(synthetic)resetStudy();
    studyInputs();const token=studyRun;
    by('runStudy').disabled=true;
    by('studyNotice').textContent='Έλεγχος…';
    try {
      let paired;
      if(synthetic)paired=HQPaired.evaluate(decisionTemplate,timeTemplate);
      else if(studySource==='csv'){
        const source=by('decisions').files[0], timing=by('times').files[0];
        paired=HQPaired.evaluate(await readCSV(source),timing?await readCSV(timing):null);
      }else{
        const inputs=[...by('reviews').files], truth=by('caseTruth').files[0];
        if(inputs.length>3000||inputs.some(x=>x.size>4096))fail('LOG_INVALID');
        const logs=[];
        for(const f of inputs){
          if(token!==studyRun)return;
          logs.push(await readCSV(f));
        }
        paired=HQRecords.evaluate(logs,await readCSV(truth));
      }
      if(token!==studyRun)return;
      by('pairedOutput').innerHTML=HQPanels.paired(paired,table,synthetic);
      lastStudy={version:HQAudit.VERSION,source:synthetic?'synthetic':'local-'+studySource,
        warning:synthetic?'Synthetic exercise only.':'Private. Small counts can reveal decisions, timing or workload.',paired};
      by('studyNotice').textContent='';by('saveStudy').hidden=false;
      by('pairedOutput').scrollIntoView({block:'start'});
    }catch(e){if(token===studyRun)by('studyNotice').textContent=errorText(e);}
    finally{if(token===studyRun)by('runStudy').disabled=synthetic;}
  }
  by('runStudy').onclick=()=>study(false);
  by('tryStudy').onclick=()=>study(true);
  by('saveStudy').onclick=()=>{if(lastStudy)json(lastStudy,'PRIVATE-Split-QC-'+lastStudy.source+'-decisions');};
  function show(view) {
    const current=document.querySelector('[data-view]:not([hidden])')?.dataset.view;
    if(current==='local'&&current!==view)reset();
    if(current==='log'&&current!==view)resetLog();
    if(current==='study'&&current!==view)resetStudy();
    all('[data-view]').forEach(x=>x.hidden=x.dataset.view!==view);
    all('[data-go]').forEach(x=>x.setAttribute('aria-pressed',String(x.dataset.go===view)));
    if(view==='demo')renderDemo(0);
    if(view==='local' && !('webkitdirectory' in dir))notice('Ο browser δεν υποστηρίζει φακέλους. Χρησιμοποιήστε την έκδοση σε πρόσφατο Chrome σε υπολογιστή ή τη γραμμή εντολών.',true);
    window.scrollTo(0,0);
  }
  all('[data-go],[data-next]').forEach(b=>b.onclick=()=>show(b.dataset.go||b.dataset.next));
  window.addEventListener('pagehide',()=>{reset();resetStudy();resetLog();});
  reset();resetStudy();
})();
