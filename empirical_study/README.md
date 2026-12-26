# Empirical study

| File | Unit of analysis | Use |
|---|---|---|
| [systems.csv](systems.csv) | One RAG system | Issue selection and primary-stage counts |
| [configuration_issues.csv](configuration_issues.csv) | One configuration issue within a system | Issue type, root cause, external component and stages |
| [configuration_options.csv](configuration_options.csv) | One distinct option within a system | Associated bug numbers, cross-stage effects, numerical type and boundary relevance |

Join issue numbers within the same system. The nine systems yielded 4,438 retrieved issues, 3,061 closed issues and 591 configuration issues. The 432 configuration bugs are linked to 430 distinct options. An option can have several associated bugs.

[Analysis](analysis.py) pools counts across systems. Primary-stage counts are available at system level. Divide each stage count by 430 for the first six coefficients. The eleven responsibility coefficients use 432 as the denominator. The seven external system categories subdivide the 159 external system adaptation bugs. The parent category contributes no additional weight.

An option has cross-stage effects when at least one linked bug has different root cause and symptom stages. This gives 163 of 430 options. Among 86 numerical options, 64 have evidence of boundary relevance, 14 have negative assessments and eight remain inconclusive. The paper's binary comparison groups the latter 22 together. A blank boundary field denotes a non-numerical option.
