# HYGD Split QC 2.0.0

Check a proposed or recorded split of a retinal image collection. A repeated file under two different identifiers can connect other images even after the duplicate is excluded. The audit preserves the original inventory so that this link remains visible.

**Start with the [offline demonstration](HYGD-Split-QC.html).** Save the HTML file and open it locally in a recent desktop Chrome browser. The browser interface is in Greek. It needs no server, software installation or network connection for the audit. The first screen shows a saved aggregate calculation. The second runs a four-file synthetic example locally. The English command line is described below.

For research data quality only. This software makes no clinical predictions. It cannot verify patient identity, the accuracy of source records, or how a model was trained. Never use a structural alert alone to delete images or change an evaluated test set.

## What the real example establishes

In a reconstruction of this student project's early split, the training and test sets shared no supplied ID, yet **2 of the 99 test files had byte-identical copies in training**. With the test and validation sets held fixed, the numbers of training records flagged under three different rules were 2, 5 and 14. The last nine additional records belonged to one connected component. Excluding them would remove eight additional distinct contents from training. No files were removed. The justification for any exclusion needs independent evidence.

The earlier v6 implementation in this project already grouped records before excluding copies. The new tool audits an assignment, shows the paths and tests the coverage of the entire outer fold plan. Its practical benefit to researchers has not been measured. See [methods and prior work](METHODS.md), [saved aggregate output](code/evidence.json) and the [proposed feasibility study](PILOT.md).

## Three-minute local test

Run these commands from the `code` directory with Node.js 22.23.3 or a compatible later runtime. All example files are synthetic.

```sh
cd code
node --test tests/*.cjs
node cli.cjs --help
D=examples/tiny

# Two direct copies. Expected BLOCK, exit 1.
node cli.cjs --root "$D" --split "$D/01-direct.csv"

# The active copies no longer match. The original component still crosses.
node cli.cjs --root "$D" --split "$D/02-excluded.csv" --reference "$D/reference-misfiled.csv"

# Structurally clear, but membership in the original test set has changed.
node cli.cjs --root "$D" --baseline "$D/02-excluded.csv" --split "$D/03-grouped.csv"

# Complementary folds. Expected CLEAR, exit 0.
node cli.cjs --root "$D" --fold "$D/03-grouped.csv" --fold "$D/04-complement.csv"

# Repeating a valid fold fails joint coverage. Expected BLOCK, exit 1.
node cli.cjs --root "$D" --fold "$D/03-grouped.csv" --fold "$D/03-grouped.csv"

# A made-up decision and timing table. This is a calculation, not a study.
node cli.cjs --paired examples/study/decisions.csv --times examples/study/seconds.csv
```

Open [the input guide](GUIDE-EL.md) for a Greek walkthrough. To run locally with a compatible collection, choose the original root directory containing `Labels.csv` and a flat `Images/` folder. Choose the CSV containing the assignments separately. In the browser, matching to the original HYGD release is enabled by default. Turn it off deliberately for another collection or the synthetic example. For the CLI use `--require-hygd` for strict matching.

## Inputs

UTF-8 CSV with a comma delimiter, the exact column order below, one unique basename per original row, no implicit filtering. Preserve leading zeros in codes. For collections held by an institution use only authorized, locally prepared pseudonyms. Include all original files even when their role is `excluded`.

| Input | Header | Requirements |
| --- | --- | --- |
| Inventory | `Image Name,Patient` | Both fields required. No diagnostic labels needed. |
| Labelled inventory | `Image Name,Patient,Label` | Label is `GON+` or `GON-` for glaucomatous optic neuropathy. Optional fourth column `Quality Score` with decimal values from 1 to 10. |
| Split, prior or fold | `Image Name,Split` | `train`, `validation` or `val`, `test`, `excluded`. Both train and test must be present. |
| Independent registry | `Image Name,Subject,Capture` | Complete filename coverage. Blank code means unknown. Nonblank codes contain up to 128 ASCII letters, digits, dots, underscores or hyphens, starting with a letter or digit. |
| Decisions | `Case,Reference,Usual,Direct,Full` | One independent split per case. Reference is `accept`, `reject` or `unknown`. Decisions are `accept`, `reject` or `pending`. |
| Optional elapsed seconds | `Case,Usual,Direct,Full` | Same cases in any order. Nonnegative decimals. Blank means missing. |
| Reference for browser logs | `Case,Reference` | One row per case. Combine with three private operator logs from distinct coded reviewers. |

Limits are 10,000 rows and 4 MiB per CSV, 64 MiB per image, 8 GiB per collection. A terminal empty column is allowed in inventory and split files only if consistently empty. Header checks identify PNG and JPEG signatures without verifying a complete decode. Filename matching rejects ambiguous case or normalized Unicode collisions. Keep local inputs unchanged for each run. CLI inputs must have no symbolic links or parent path segments.

## Interpreting the output

| Exit | Status | Action |
| ---: | --- | --- |
| 0 | `CLEAR` | No blocking finding or review condition in the checks performed. Inspect scope, dataset identity and advisories. |
| 1 | `BLOCK` | Pause approval and investigate the origin of the finding. |
| 2 | Input or processing error | No result. Fix the input or check the runtime. |
| 3 | `NO_SPLIT` | Inventory only. Overlap is unknown. |
| 4 | `REVIEW` | Resolve warnings or insufficient evidence before proceeding. |

The default output is aggregate JSON. With `--baseline` or `--reference`, the top-level `status` combines all evidence. The nested `audit.status` describes only the proposed structural audit. A verified overlap remains blocking even if another capture is inconsistent. A missing reference file means the independent check was not done. An independent record cannot automatically dismiss a structural finding.

A successful `--replay`, `--make-lock` or `--paired` calculation returns zero irrespective of its findings. `--fold` takes 2–20 assignments for **one non-repeated grouped cross-validation plan**. Evaluate each active file and group once, with stable exclusions. All folds must share the same inventory.

## Preserving the original split

A baseline CSV alone lets you compare membership against a proposed CSV under the current inventory. To detect a change since a previous session, an authorized custodian can first store a small **private** lock file in a restricted directory outside the repository. Use a new destination. The example uses shell protection against overwrites.

```sh
# First define DATA, PRIOR, PROPOSED and PRIVATE as local absolute paths.
: "${DATA:?set DATA}" "${PRIOR:?set PRIOR}" "${PROPOSED:?set PROPOSED}" "${PRIVATE:?set PRIVATE}"
umask 077
set -C
node cli.cjs --root "$DATA" --split "$PRIOR" --make-lock > "$PRIVATE/new-lock.json"
node cli.cjs --root "$DATA" --split "$PROPOSED" --baseline "$PRIOR" --lock "$PRIVATE/new-lock.json"
```

The audit checks inventory bytes and original assignments against the saved record. A mismatch prevents comparison. Matching fingerprints cannot prove who created the lock or when. Preserve an independent read-only original and document the reason for each proposed change.

## Reproducibility

```sh
# Start from code/. The output path must not exist.
node build.cjs /path/to/new-offline-demo.html

# Optional. Requires your own authorized copy of the exact HYGD 1.1.0 release.
node cli.cjs --root "$DATA" --require-hygd --replay
```

The replay verifies the source inventory and seven assignment fingerprints. Compare its JSON to [evidence.json](code/evidence.json) after accounting for the value of `source`, which is `local-replay` during execution and `saved-replay` in the shipped example. The JavaScript application has no external runtime dependencies.

For a separate calculation run `python3 -B verify_replay.py /path/to/HYGD` from the directory containing this README. The optional [Python verifier](verify_replay.py) uses Python 3.10 or later, Pillow and scikit-learn. It recomputes all seven assignments, component membership, the three training-only scopes and the 1,024 selections locally with a different implementation. It also checks decoded RGB equality and prints aggregates only.

## Privacy and credit

Keep reports in approved private storage. Even aggregate results can identify decisions in small samples. The browser can optionally export names, paths, local unit codes and fingerprints for a restricted review. Its training example uses four one-pixel PNGs. The repository provides no real image, per-file HYGD assignment, patient or capture register in this tool. No telemetry or automatic upload. Explicit clicks on source links open external sites. Use a local HTML file, never an untrusted hosted copy, for a real audit.

Developed and tested with AI assistance as part of a student research project. Code is distributed under the [project license](LICENSE). No external clinical validation or institutional endorsement is claimed.

Contains information from the [Hillel Yaffe Glaucoma Dataset 1.1.0](https://physionet.org/content/hillel-yaffe-glaucoma-dataset/1.1.0/), available under the [ODC Attribution License 1.0](https://physionet.org/content/hillel-yaffe-glaucoma-dataset/view-license/1.1.0/). [Abramovich et al., HYGD](https://doi.org/10.13026/m92s-0z95) · [GONet](https://doi.org/10.1109/TBME.2025.3576688) · [Pollard et al., PhysioNet](https://doi.org/10.1038/s44360-026-00096-z).
