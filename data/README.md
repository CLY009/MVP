# Experimental data

| System | Options | Pairs | Violating pairs |
|---|---:|---:|---:|
| [HtmlRAG](HtmlRAG/) | 15 | 7,959 | 1,248 |
| [NaiveRAG](NaiveRAG/) | 12 | 5,923 | 866 |
| [LightRAG](LightRAG/) | 23 | 22,111 | 10,024 |

Each system has three files. The option name joins them within that system. Preserve the row order for replay.

- **options.json** gives the option description, sampled value schema and code excerpt. The sampled values illustrate the domain.
- **features.csv** contains the option name, 60 binary features and the source training label. The label divides the number of violating pairs for that option by its total measured pairs. For a new target use the same feature headers and omit Label.
- **configuration_pairs.csv** contains the focal option, its two observed values, measurement cost in seconds, value difference for baseline ordering, endpoint measurements, directional percentage changes, execution status and oracle decision. Blank decisions indicate no detected violation.

## Features

The [domain-prior dictionary](../MVP/domain_prior.csv) maps f1 through f18 to their meanings and coefficients. Six affected-stage indicators describe the operations directly controlled by the option. The 32 option-specific family indicators describe its functionality. Four mutually exclusive indicators encode Speedup, Quality, Token or Invariant. Success checks execution completion across all four types.

## Measurements and decisions

The replay uses the recorded **Measurement time (s)** for each comparison. Total time and tokens describe the individual configurations. LightRAG token totals combine insertion and query counts. Endpoint times can include different stages from the comparison cost. The three percentage columns retain the directional changes used for the oracle, including aggregation over metrics. Token change points toward the lower setting. Quality change for ranked models and retrieval modes points toward the higher rank. These columns cannot in general be recovered by subtracting the two endpoint totals.

Run `python MVP/oracle.py` from the package root to check each recorded decision. This tests the thresholds on the supplied measurements. It does not run the RAG systems or regenerate their answers.

## LLM judgments

[llm_judgments.csv](llm_judgments.csv) contains one row per target, run, judgment condition and option. Runs start at zero. Repair permits reordering and Retain fixes the position. A blank priority denotes an unassigned score. The file stores the fields consumed by the algorithm. The [prompt](../prompts/ranking_prompt.txt) specifies the response structure for new judgments.
