# Zero-shot prediction of cis-regulatory variant effects

Two benchmarks of whether models can predict what a single-nucleotide change does to a human regulatory element, used zero-shot (no training, fine-tuning or calibration on these variants):

| | Part I: direction of chromatin accessibility (G9) | Part II: magnitude of reporter effect (G12) |
|---|---|---|
| Question | Does the alternate allele open or close chromatin? | How large is the substitution's effect on regulatory activity? |
| Items | 600 caQTL SNVs, 300 increase / 300 decrease (GRCh37) | 600 SNVs in 23 regulatory elements: a concordant half (conservation agrees with the measurement) and an adversarial half (it disagrees) (GRCh38) |
| Ground truth | Allelic imbalance in pooled ATAC-seq of lymphoblastoid cell lines, 10 populations; each variant significant in ≥ 7 of 10 pools (Tehranchi et al., *eLife* 2019) | Saturation-mutagenesis MPRA score sets from MaveDB (Kircher et al. 2019; Patwardhan et al. 2012) |
| Metric | AUROC (also AUPRC, accuracy, partial AUROC at FPR ≤ 0.10) | Spearman ρ, with 95% CIs resampling variants and resampling whole elements |
| Extra sets | G9D: 500 strongly vs 500 weakly replicated caQTLs (a detection proxy) | G12U: 150 unselected variants from the same score sets |

Eight models were scored on each task:
- **supervised sequence models:** ChromBPNet, Borzoi and Enformer;
- **DNA language models:** Evo 2 (7B) and HyenaDNA, scored on magnitude only, because the sign of a likelihood difference doesn't specify a direction;
- **general-purpose text models:** Claude Sonnet 5, Opus 5 and Fable 5.1.

Each task also has controls: a JASPAR motif-disruption scan for Part I, and phyloP/phastCons conservation for Part II.

**Full write-ups (web):** [Part I: direction of chromatin accessibility](https://sayaneshome.github.io/genomics-variant-evals/part1_chromatin_direction.html) · [Part II: magnitude of reporter effect](https://sayaneshome.github.io/genomics-variant-evals/part2_reporter_magnitude.html) · [overview](https://sayaneshome.github.io/genomics-variant-evals/). Sources are in [`docs/`](docs/).

*Sayane Shome, independent project. With thanks to Vatsal Arya for contributions to the analyses, and to Daniel Nachun and Lei Xue (Stanford University) for reviewing the study design. Related: [github.com/sayaneshome/bio-rl-environments](https://github.com/sayaneshome/bio-rl-environments).*

## Headline results

### Part I: direction (n = 600, AUROC with 95% bootstrap CI; chance = 0.500)

| Predictor | AUROC | AUPRC | Accuracy |
|---|---|---|---|
| ChromBPNet (5 folds averaged) | **0.878** (0.849–0.904) | 0.897 | 0.777 |
| Borzoi (4 replicates averaged) | 0.852 (0.820–0.882) | 0.838 | 0.792 |
| Enformer | 0.819 (0.782–0.853) | 0.804 | 0.748 |
| Claude Fable 5.1 | 0.622 (0.577–0.665) | 0.620 | 0.585 |
| Claude Sonnet 5 | 0.580 (0.542–0.619) | 0.547 | 0.500 |
| Motif-disruption control | 0.535 (0.489–0.580) | 0.529 | 0.558 |
| Claude Opus 5 | 0.534 (0.505–0.564) | 0.525 | 0.520 |

- **Direction is largely predictable from sequence.** ChromBPNet and Borzoi are statistically tied: the paired difference is +0.026, 95% CI −0.003 to +0.054, p = 0.078. Both score higher than Enformer.
- **Ensembles help.** Single ChromBPNet folds score 0.814–0.874, and single Borzoi replicates score 0.827–0.842.
- **The matching cell type is worth about 0.10 AUROC within one model.** Enformer read through lymphoblastoid tracks scores 0.819, against 0.715 for brain and 0.713 for liver. The paired differences are +0.105 and +0.106 (p < 0.001), and they persist when every tissue gets equal track counts.
- **ChromBPNet stands apart at strict thresholds.** Its partial AUROC at FPR ≤ 0.10 is 0.582, against 0.328 for Borzoi and 0.289 for Enformer.
- **Detection proxy (G9D).** ChromBPNet's predicted effect size separates strongly from weakly replicated caQTLs at AUROC 0.622 (0.587–0.657); phyloP scores 0.511. Allele frequency and sequencing depth were not controlled.
- **Text models are near chance.** Sonnet 5 answered "decrease" for every variant.

### Part II: magnitude (Spearman ρ; CI from resampling 23 elements)

| Predictor | Concordant ρ (n = 300) | Adversarial ρ (n = 300) | Unselected ρ (n = 150) |
|---|---|---|---|
| phastCons (conservation) | **0.778** (0.740–0.811) | −0.765 | −0.034 |
| phyloP (conservation) | 0.749 (0.700–0.778) | −0.745 | −0.043 |
| Enformer | 0.470 (0.334–0.609) | 0.156 (−0.055 to 0.361) | 0.198 (0.004–0.348) |
| Borzoi (4 replicates averaged) | 0.441 (0.317–0.574) | 0.140 (−0.041 to 0.326) | 0.206 (0.007–0.359) |
| ChromBPNet | 0.369 (0.214–0.504) | 0.156 (−0.089 to 0.383) | 0.032 |
| Evo 2, 7B | 0.048 | −0.082 | 0.023 |
| HyenaDNA | −0.040 | −0.079 | not run |
| Claude Fable 5.1* | 0.185 | −0.125 | |
| Claude Opus 5 | 0.137 | 0.000 | |
| Claude Sonnet 5 | 0.008 | 0.075 | |

\*202 of Fable 5.1's 600 prompts were declined and answered by Claude Opus 5 through the API fallback, so this row mixes two models.

- **Conservation wins where it agrees with the measurement**, by design. Pooled over both halves it scores about 0 (phyloP +0.029).
- **Supervised models keep a small residual (about +0.15) on the adversarial half.** Every element-level interval includes zero, so with only 23 elements that signal is unestablished, not shown to be absent.
- **DNA language models and text models show no detectable signal on magnitude.**

## What is in this repository

```
items/      item inputs for G9, G9D, G12, G12U (ground truth removed; rows re-sorted by item_id)
code/       eval_harness.py (scoring, CIs, probes), common.py (item specs, genome windows), pwmrank.py (motif control),
            elicit_evals.py (text-model prompts, schemas, leak guard), llm_hosts.py, merge_neural_baselines.py, charts.py
code/runners/   Modal GPU runners: Borzoi, Enformer, ChromBPNet, Evo 2, HyenaDNA (modal_dnalm.py)
code/followup/  analyses behind the reports: paired tissue bootstrap, unselected set, training-split audits, detection proxy
results/    aggregate statistics only: follow-up outputs (followup/*.txt) and the original Sonnet 5 round summaries
docs/       the two full reports (HTML)
data/       ChromBPNet fold test chromosomes recovered from the training logs
```

## What is withheld, and why

Measured values are withheld so the benchmarks stay uncontaminated for future models. Per file, these columns were removed:

| File | Removed columns |
|---|---|
| `g9_items.csv` | `truth`, `open_allele`, `closed_allele`, `fishers_pval`, `n_pops_p005` |
| `g9d_items.csv` | `open`, `closed`, `label`, `npops` (the two alleles are given unordered as `allele_1`/`allele_2`) |
| `g12_items.csv` | `truth`, `effect_label`, `measured_score`, `abs_effect`, `measured_pval`, `quadrant`, `subset`, `cons_class`, `truth_units` |
| `g12u_items.csv` | `truth`, `measured_score`, `abs_effect`, `measured_pval`, `quadrant`, `subset` |

`phyloP` and `phastCons` are kept in G12 because they are public control inputs. Without the quadrant labels they do not reveal the effect. Per-variant model predictions are also withheld.

**To rebuild the ground truth** from the public sources:
- **G9:** Tehranchi et al. 2019, *eLife* 8:e39595, Supplementary file 2 (PMC6335058).
  - Filters: replicated in ≥ 7 of 10 populations (p < 0.005); single-base, distinct open and closed alleles; autosomes; thinned to ≥ 10 kb spacing.
  - Class-balanced to 300/300 from the natural 34.6% increase / 65.4% decrease split.
- **G12:** the 23 MaveDB score sets listed in Part II (urn:mavedb:00000006-a-1 to 00000034-b-1), scores and GRCh38 mapped variants from api.mavedb.org, with conservation from UCSC phyloP100way and phastCons100way.
  - Truth: within-score-set percentile rank of the absolute measured effect.
  - Quadrants:
    - conserved: phyloP ≥ 2.0;
    - unconserved: phyloP ≤ 0.0;
    - damaging: top decile of |effect| within the score set, with the set's own p < 0.01;
    - tolerated: bottom 40%, with p > 0.50.

The quadrant sampling seed and the per-variant predictions are available from the author on request.

## Running

1. `conda env create -f code/environment.yml`, then `modal setup`.
2. Put the item CSVs beside the runner scripts. Each runner mounts only the `g*_items.csv` files found in its own directory.
3. `modal run code/runners/modal_<model>.py`.
4. Score with `code/merge_neural_baselines.py`. Scoring needs the ground-truth columns, so point `--items-dir` at a folder holding the full item files.
5. Text models: `python code/elicit_evals.py --audit` checks every prompt against the allowlist offline. `--model <name> --evals G9,G12` runs a model.

The prompts in `elicit_evals.py` are reconstructions that match the original output schemas (see its docstring). Scores from a rerun are not directly comparable to the original Sonnet 5 round.

## Caveats
- **One study per task.** Part I covers one assay in lymphoblastoid cells, the cell type ChromBPNet was trained on. Part II covers 23 elements, so variants are clustered and element-level intervals are the honest ones.
- **Training-region overlap is only partly addressed.**
  - Per-fold held-out chromosome checks for ChromBPNet: about 0.005 AUROC difference between seen and unseen chromosomes.
  - Interval checks for Enformer and Borzoi; see the reports.
- **Contamination.** All items predate the text models' training. In Part II the prompts named the element, so the text models could have recognised the study.
- **Labels.** Part II labels are within-score-set percentiles, not calibrated effect sizes. The reporter-assay noise floor was not measured.
- **Borzoi correction.** Borzoi figures average 4 replicates. An earlier draft used replicate 0 only and said otherwise; this was corrected (`results/followup/07_borzoi_replicates.txt`).

## License and data terms
Code: [MIT](LICENSE). The data come from published sources; cite them when you use these benchmarks:
- Tehranchi et al., *eLife* 2019;8:e39595.
- Kircher et al., *Nat Commun* 2019;10:3583.
- Patwardhan et al., *Nat Biotechnol* 2012;30:265–270.
- MaveDB (Rubin et al., *Genome Biol* 2025).
- UCSC Genome Browser conservation tracks.

Model weights (ChromBPNet/ENCODE, Borzoi, Enformer, Evo 2, HyenaDNA) are subject to their own licences.
