# MVP Data

MVP prioritizes configuration tests for retrieval-augmented generation systems. This package contains the empirical study, the implementation and the evidence behind the paper's four research questions.

## Start here

See [Configuration testing oracles](MVP/oracles.md) for the five checks, their thresholds and worked examples from LightRAG and NaiveRAG.

Run the commands from this directory with Python 3.12. The first two commands use only the standard library.

```sh
python verify.py
python empirical_study/analysis.py
```

The checks cover the empirical counts, domain-prior coefficients, oracle decisions, option labels, table statistics and case-study counts. For a fresh ranking, install the pinned dependencies in a clean environment. The pins preserve the tie handling used in the paper.

```sh
python -m pip install -r requirements.txt
python MVP/main.py --source HtmlRAG --target LightRAG --run 4
```

The output gives the initial rank, repair decision, score components and final rank of each target option. No credentials or network requests are needed for replay.

## Reproduce the paper

| Question                          | Command                                | Published results                                                                                       |
| --------------------------------- | -------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Empirical study                   | `python empirical_study/analysis.py` | [Systems, configuration issues and options](empirical_study/README.md)                                   |
| RQ1 · Option efficiency          | `python experiments/RQ1_RQ2.py`      | [Table](results/RQ1/summary.csv) · [Curves](results/RQ1/curves.pdf)                                      |
| RQ2 · Wall-clock time efficiency | Same run as RQ1                        | [Table](results/RQ2/summary.csv) · [Curves](results/RQ2/curves.pdf)                                      |
| RQ3 · Ablation                   | `python experiments/RQ3.py`          | [Table](results/RQ3/summary.csv)                                                                         |
| RQ4 · Overhead                   | `python experiments/RQ4.py`          | [Means and standard deviations](results/RQ4/summary.csv) · [Measurements](results/RQ4/measurements.json) |
| Case study                        | `python experiments/case_study.py`   | [HtmlRAG to LightRAG](results/case_study/ranking.csv)                                                    |

Run `python experiments/plot.py` after RQ1 and RQ2 to draw the reconstructed trajectories. The plots show the mean and one population standard deviation across runs. The [published PDFs](results/RQ1/curves.pdf) retain the paper's layout and annotations. Scripts write computed files under `generated/`. The [420 trial records](results/trials.csv) store each method once per directed transfer and run. RQ3 shares the MVP records with RQ1 and RQ2.

## How the experiments work

- [Data](data/README.md) describe 50 options and 35,993 measured configuration pairs. [Oracle checks](MVP/oracle.py) reproduce 12,138 violating pairs from recorded changes and execution status. Several pairs can expose the same fault.
- [Domain prior](MVP/domain_prior.py) scores each option with [18 weighted descriptors](MVP/domain_prior.csv). [LLM ranking](MVP/llm_ranking.py) reads the archived decisions for each target and run. Both sources share those decisions. [Cross-system LTR](MVP/cross_system_ltr.py) trains on the source labels and predicts from the 60 target features. [Score fusion](MVP/score_fusion.py) reorders the positions marked for repair. Missing semantic priorities take the neutral value 3 during standardization.
- [Value perturbation](MVP/value_perturbation.py) visits observed pairs with both endpoints of the value range first, then one endpoint, then neither. Each tier uses a seeded permutation. [Random](baselines/random_order.py) shuffles both options and pairs. [CP-Detector](baselines/cp_detector.py) shuffles options and starts with comparisons against the minimum. [NDP](baselines/ndp.py) uses [recorded probabilities](baselines/ndp_probabilities.csv) and genetic search. Both baseline adaptations order remaining pairs by decreasing value difference.
- [Evaluation](experiments/evaluate.py) records the one-based option position and cumulative measurement time at each violation. Each trial reports their means over all violating pairs. Time includes preceding tests and is converted from seconds to days. The six directed transfers each use ten archived runs. Some [seeds](experiments/seeds.json) repeat. The overall rows summarize the six transfer means. Run `python experiments/scott_knott.py` to recompute the tables from unrounded trials. The [Python implementation](experiments/scott_knott.py) uses the parametric [Scott–Knott ESD partition rule](https://github.com/cran/ScottKnottESD/blob/master/R/partition.R). Smaller means rank first. A group stays together when its extreme means differ by less than 0.2 pooled sample standard deviations. Otherwise the split maximizes between-group variation. The Mean row groups the six transfer means per method. Average Scott–Knott rank averages the six per-transfer group numbers. Shared groups do not establish a statistically significant difference.
- RQ3 replaces the prior with randomized scores and separate judgments, removes LLM ranking by allowing LTR to reorder every option, or removes LTR by retaining only confidence-weighted LLM scores for repair.
- RQ4 summarizes a separate profiling pass. Local stages have 60 observations each in milliseconds. The 30 target-level LLM requests include service and network time in seconds. Offline replay does not measure inference latency.

## Use a new target

Create `data/MyTarget/options.json` and `data/MyTarget/features.csv` following the [data guide](data/README.md). Target labels and measured pairs are unnecessary for ranking. Supply the exported prompt and options to an LLM and save its JSON response using the schema in the [ranking prompt](prompts/ranking_prompt.txt). The export uses readable feature names and excludes target outcomes.

```sh
python MVP/main.py --source HtmlRAG --target MyTarget --prepare > request.json
python MVP/main.py --source HtmlRAG --target MyTarget --judgments response.json
```
