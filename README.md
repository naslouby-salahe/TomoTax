# TomoTax

TomoTax trains an IoT malware detector from sites that label their traffic differently. A site with a few detailed labels works out how the other sites' coarser labels map to its own, combines their predictions, and trains one compact model that runs locally. Raw traffic stays at each site.

## Status

The default detector uses one exchange of peer trees, a locally adapted prior and Cauchy-weighted fusion. Development runs use seeds 0, 1 and 2. Seeds 201 through 215 remain reserved for confirmation.

Two optional variants in the components study, `tomotax_specialists` and `tomotax_full_distribution`, had mixed development results, so the default leaves them out.

The [FedMT adaptation](https://arxiv.org/pdf/2210.02042) updates the recipient before broadcasting. Each peer estimates its label mapping and trains on rows strictly above the confidence threshold. A peer without qualifying rows sends no update. The recipient averages participating updates equally and retains its configured weight. The tabular version uses a supervised warm start, smoothed mapping counts and AdamW. It omits the paper's strong augmentation and mixup losses.

## Studies

The four dataset identifiers are `ton_iot`, `ciciot`, `edge_iiot` and `nbaiot`. After setup, use `make prepare DATASET=ton_iot`. Preview a selection with `make -n experiments EXP=detection DATASET=ton_iot LABELS=10`.

Choose one of `detection`, `components`, `label_shift`, `taxonomies`, `prevalence` or `robustness`. All accept DATASET. All except robustness accept LABELS (5, 10 or 20 per class). Seeds come from the configured group. Bare `make experiments` runs every study.

## Results

Run each complete study, then `make results`. It writes the tables and figures to `results/` and refuses to mix studies measured with different code, study settings or devices. Set `seed_group` in `configs/study.yaml` to choose between development and confirmation seeds.

For PDF and SVG figures, `make results` requires pdfLaTeX with the standalone class and PGFPlots 1.18, plus Poppler's `pdftocairo`. On Ubuntu install `texlive-latex-extra`, `texlive-pictures` and `poppler-utils`. Use `make results STUDY=detection` for one complete study. To generate only CSV and TeX, run `uv run --locked tomotax results --figures source`. This removes previously generated vector copies for the selected studies.

Each study writes `provenance.json` last. It records a digest of the generated CSV, TeX, PDF and SVG filenames and contents. Publishing a subset checks the other studies for missing or changed outputs. Regenerate affected studies from compatible records with `make results` after an interruption or when upgrading older publications without this digest. Keep personal notes outside the generated filenames.

Run and deployment CSVs include two SHA-256 fingerprints. `data_digest` identifies the source contents, paths, dataset settings and loader version. `partition_digest` identifies the ordered recipient, peer and test row assignments before simulated attacks. Results from the same dataset must share an input fingerprint. Matching layouts must also share a partition fingerprint. Older records without these fields require regeneration.

## Reading the results

The run CSV estimates payloads in KiB for one independent fit. `exchanged_kibibytes` counts model exchange. `scaling_kibibytes` counts peer training summaries and a copy of the fitted scaler returned to each peer, even for classifiers trained locally. `pooling_kibibytes` counts the scaled peer rows and fine labels uploaded only by the privileged centralized references. `total_payload_kibibytes` adds these three components. These estimates assume a shared feature vocabulary and exclude transport overhead, retries and compression. They do not measure network traffic.

Each stored run includes the ordered class names, benign and critical class indices, and a confusion matrix with true classes in rows and predictions in columns. Calibration evidence records the bin count and each occupied bin's index, flow count, correct count and summed confidence. Empty bins contribute zero. Loading a run recomputes all five detection metrics from these aggregates and rejects disagreement. Paired measurements must also agree on the number of test flows per class.

The setup report lists groups of classes with identical coarse labels across all peers in `codes.collisions`. The sites CSV stores the same groups as JSON in `identical_peer_codes`. Matching labels limit what the peer labels alone reveal. Local features and detailed labels can still distinguish these classes.

The sites CSV compares category selection under shared preprocessing with the selection the recipient would make alone. `locally_retained_category_cells` counts recipient training entries whose value the recipient would keep. `displaced_category_cells` counts the subset dropped after pooling frequency counts with peers. Each categorical column contributes separately, so a flow can count more than once. A zero denominator means the fraction is undefined. These counts exclude test rows and do not measure accuracy.

Detection and prevalence comparisons include `class_effects.csv` and `class_effects.tex`. Differences use the reference minus the alternative on matching seeds. Each class contributes its F1 difference divided by the class count. Omitting one term recomputes the mean over the remaining terms with all decisions fixed. A positive change in attacks called benign means more misses. Precision changes are blank if either method never predicts that class on any one paired seed. Per-class bootstrap intervals describe variation across seeds without adjustment for multiple comparisons.

The highest-probability class determines the decision. Macro F1 averages over all classes. The false alarm rate divides benign flows classified as attacks by all benign flows. Critical recall and the rate of critical flows classified as benign weight each configured critical class equally. Calibration error weights each confidence bin by its share of flows.

Each cell averages paired seeds for one dataset and label budget. The comparison CSV reports mean differences in the original units, counts of better and worse cells, and the range of means after dropping each dataset in turn. A blank range means only one dataset was available. This range measures sensitivity to dataset selection. Bootstrap intervals describe variation across seeds within a cell.

Sign-flip and signed-rank tests use one signed total per dataset, with Holm adjustment within each comparison family. Differences within the configured tie tolerance count as ties. Tied dataset totals contribute no independent sign. With four datasets, even unanimous gains have a minimum two-sided p-value of 0.125 before adjustment. Additional label budgets or seeds cannot increase this dataset count.

## Use

The package needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Put the raw datasets under `data/raw`; `configs/study.yaml` lists the expected locations.

```bash
make setup
make doctor
```

`make check` runs every test and code check.

## License

Cite the revision using [CITATION.cff](CITATION.cff). MIT, see [`LICENSE`](LICENSE).
