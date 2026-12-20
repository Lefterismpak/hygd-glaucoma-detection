# Prospective feasibility pilot and operator sheet

Can the team recover the original split, verify every row independently and measure review time for a study of generalization to new people?

## Freeze the plan before opening results

Obtain local authorization. Select the most recent eligible split regardless of suspected errors. Record the screening dates, eligibility rules and every exclusion. Require a complete inventory before exclusions, authentic assignments including excluded files, exclusion reasons, prior decision and compatible input schema. Never invent labels. Predefine the decision deadline, evidence available to operators and resource limit.

Preserve a read-only original including file manifest, labels, assignments, test and validation membership. Verify local checksums before each run. Give each independent collection a random Case code. Use C followed by 4–8 digits for browser logs. Use R followed by 4–8 digits for the operator. Store only opaque trial codes in the software. Keep the linkage key separately with the custodian. Use a restricted, append-only log with timestamp, role code, protocol, data, tool and split versions, action, reason and prior entry reference. Retain original decisions and log corrections as new versions. Keep files, pseudonyms, fingerprints and detailed findings local.

## Obtain independent evidence

An authorized adjudicator blinded to all method outputs and decisions checks **every row**, including unflagged and excluded files, against the person registry and acquisition records. Distinguish repeated exports of one capture, separate captures of one person, recording errors and unresolved identities. Derive pseudonyms independently of supplied identifiers, file equality and graph membership.

Prepare `--reference` with header `Image Name,Subject,Capture`, one exact filename per original row. Leave unknown codes blank. Report missing subject and capture counts separately among active rows and document excluded gaps locally. Review every capture assigned to multiple subjects, including conflicts involving exclusions. Obtain a second blinded judgment on discrepancies. Lock the reconciled reference before comparison.

Examine each active pair among train, validation and test. Mark absent validation comparisons inapplicable. Excluded rows can connect records but cannot establish active overlap. Use `reject` for any verified shared person or capture, `accept` for complete, consistent evidence of separation and `unknown` when unresolved. Hold conflicting references as unknown pending resolution. The adjudicator sets this decision independently of software status.

## Compare three workflows

Randomly assign three separate operators per split. Balance roles across collections. Give each the same permitted investigative resources and deadline. Conceal other decisions and the adjudicated reference. Restrict each operator to their assigned evidence display.

- **Usual** applies the documented local procedure.
- **Direct** checks for a common supplied identifier or two identifiers linked by identical file bytes anywhere in the original inventory, including excluded copies. Allow one link between identifiers per pair.
- **Full** follows all chains of shared identifiers and identical bytes through the original inventory.

Apply each procedure across all observed partition pairs. The coordinator exports the private Direct and Full packets separately. A packet identifies endpoints on each side. Match equal units across that boundary. In Direct, also match two units in one common `sameFileSets` entry. Do not join entries into chains. Full also supplies one example path per crossing group. Usual uses only its own evidence.

Measure elapsed time from opening the assigned material through locking the decision, including interruptions. Record interruptions and subsequent documentation time separately. The browser clock stops before the rationale fields. It does not enforce blinding or verify who answered. Keep the original result, packet assignment and sealed operator rationale together in restricted storage. Use `pending` at the deadline without a decision.

## Operator sheet

Copy one sheet per method and case. A coordinator completes the last three rows after decisions are sealed.

| Record | Local entry |
|---|---|
| Case, versions, date, operator, method, deadline | ____ |
| Active files by partition, excluded files, missing inputs | ____ |
| Each boundary, flagged rows, evidence and review reason | ____ |
| Decision, rationale, seconds, delay, proposed changes | ____ |
| Reference version, decision, missing codes and conflicts | ____ |
| Verified misses, unnecessary exclusions, unique captures lost | ____ |
| Lock checks, fold checks, rerun agreement, deviations | ____ |

## Controls and harms

Run synthetic checks first. Swapping test membership at constant size must break the test lock. A duplicated fold must reveal repeated and missing coverage in a balanced two-fold example.

Use `--baseline` against any proposed `--split` on the same inventory. Require both `testLocked` and `validationLocked`. Record additions, removals, exclusions and restorations. Halt on any test or validation change. Keep proposals hypothetical. Optionally compare the baseline and inventory with a separately stored private lock using `--lock`. This checks agreement with that record without proving when it was made. For planned nonrepeated group cross-validation, check 2–20 assignments jointly with repeated `--fold`. Require stable exclusions, no partition crossings and exactly one test appearance per active file and group. Investigate every warning. Repeat audits on unchanged inputs and reconcile discrepancies.

With authorized HYGD 1.1.0 inputs, run `--replay` as a technical control against the project's v6 grouping procedure. Otherwise mark this control unavailable. Require exact agreement with saved outer assignments across five folds and check joint coverage. The outer complement includes inner validation. This control supplies no independent identity evidence.

Use `reference.pairReview` for exact-file, Direct and Full rules. Reconcile Usual separately. For each boundary count verified cross-partition row pairs absent from the method’s flagged pairs over all verified overlapping pairs. A flagged row may be linked to the wrong counterpart. Do not substitute row coverage for matched-pair counts. Mark a zero denominator inapplicable. Incomplete verification leaves total misses unknown. Count splits with any verified miss. For each proposed exclusion set, count distinct verified captures lost from all active partitions. Record Full’s confirmed, unconfirmed and indeterminate crossing groups. `missedGroups` counts distinct groups participating in observed independent overlaps across groups, including both ends even when also confirmed internally. Never sum boundary totals to count distinct groups.

## Paired analysis and stop rule

For any later consecutive series include one prespecified split per independent collection. Keep variants and folds together. Use `--paired` with header `Case,Reference,Usual,Direct,Full`. Enter unique alphanumeric case codes of 1–64 characters and lowercase reference values above. Operator decisions are `accept`, `reject` or `pending`. Optional `--times` uses `Case,Usual,Direct,Full` with identical cases and nonnegative decimal seconds. Leave missing times blank.

Compare Full with Direct first and Usual second. Score a correct decision one and wrong or pending zero. Among known references, divide gains minus losses by all known cases including ties. Gains mean only Full was correct within that pair. Losses mean only the comparator was correct. With none known the difference is undefined. Report unknown counts. To bound the all-case difference, try both shared truths per unknown. Add the individual minima or maxima to known net gains and divide by all cases. These bounds describe missingness.

Report false acceptances among rejected references, false rejections among accepted references, pending decisions among all cases and median recorded seconds with timed counts per method including unknown and pending cases. Report median within-case time differences on complete pairs. Keep even aggregate summaries private when small cells allow decisions or times to be inferred.

For the proposed feasibility stage, stop after one case or two weeks, whichever comes first. Document feasibility gaps and stop expansion if full verification, reproducibility or resources fail. If Usual already matches Full, continue only for material savings or better documentation with no additional decision errors. Prespecify minimum benefit, acceptable harms and precision. Size a future series using expected paired discordance across independent splits. One split can inform feasibility only.
