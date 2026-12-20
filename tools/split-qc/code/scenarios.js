;(function () {
  'use strict';

  // Synthetic alternatives for examples/tiny/02-excluded.csv only.
  // a is in training, b is its excluded copy, c and d are in the test set.
  // The original graph always groups a, b and c together and leaves d apart.
  function reference(c, d) {
    return [
      'Image Name,Subject,Capture',
      'a.png,S1,C1',
      'b.png,S1,C1',
      'c.png,' + c,
      'd.png,' + d
    ].join('\r\n') + '\r\n';
  }

  function list() {
    return [
      {
        key: 'shared',
        title: 'Δύο λήψεις του ίδιου ατόμου',
        question: 'Αρκεί να εξαιρέσουμε το αντίγραφο b.png για να μείνει το ίδιο άτομο σε ένα μόνο σύνολο;',
        answer: 'Στο συνθετικό μητρώο το a.png της εκπαίδευσης και το c.png του τεστ είναι διαφορετικές λήψεις του ίδιου ατόμου. Η επικάλυψη παραμένει μετά την εξαίρεση.',
        referenceText: reference('S1,C2', 'S3,C3'),
        expected: 'OVERLAP'
      },
      {
        key: 'misfiled',
        title: 'Αντίγραφο με λάθος κωδικό',
        question: 'Τι αλλάζει αν το b.png καταχωρίστηκε κατά λάθος με τον κωδικό του c.png;',
        answer: 'Το b.png είναι αντίγραφο του a.png και έχει εξαιρεθεί. Στο συνθετικό μητρώο οι τρεις ενεργές εικόνες αφορούν διαφορετικά άτομα και διαφορετικές λήψεις. Η αρχική σύνδεση παραμένει, αλλά το μητρώο δεν δείχνει επικάλυψη.',
        referenceText: reference('S2,C2', 'S3,C3'),
        expected: 'NO_OVERLAP_FOUND'
      },
      {
        key: 'unknown',
        title: 'Άγνωστη προέλευση',
        question: 'Μπορούμε να αποκλείσουμε επικάλυψη αν λείπουν τα στοιχεία του c.png;',
        answer: 'Για το c.png λείπουν και ο κωδικός ατόμου και ο κωδικός λήψης. Τα κενά δηλώνουν άγνωστη προέλευση. Χρειάζεται έλεγχος στην αρχική πηγή πριν βγει συμπέρασμα.',
        referenceText: reference(',', 'S3,C3'),
        expected: 'INDETERMINATE'
      },
      {
        key: 'outside',
        title: 'Επικάλυψη ανάμεσα σε ομάδες',
        question: 'Τι θα μας ξέφευγε αν ελέγχαμε μόνο τα αρχεία της κοινής ομάδας;',
        answer: 'Το συνθετικό μητρώο συνδέει το a.png της εκπαίδευσης με το d.png του τεστ. Είναι λήψεις του ίδιου ατόμου σε διαφορετικές ομάδες. Οι αρχικοί κωδικοί και τα περιεχόμενα των δύο αρχείων διαφέρουν. Το c.png αφορά άλλο άτομο.',
        referenceText: reference('S2,C2', 'S1,C3'),
        expected: 'OVERLAP'
      }
    ];
  }

  globalThis.HQScenarios = Object.freeze({list});
})();
