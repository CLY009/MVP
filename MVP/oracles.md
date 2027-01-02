# Configuration testing oracles

MVP checks whether a task completes and whether changing a configuration option has the expected effect on latency, answer quality or token consumption. Success applies to every pair. If both executions complete, MVP applies the behavioral oracle assigned to the option. A change exactly at the threshold passes.

## Speedup

The Speedup oracle applies to options whose higher values are expected to reduce or preserve end-to-end latency. A pair violates this oracle if latency is **more than 5% higher** at the larger setting.

**Example.** In [LightRAG](../data/LightRAG/configuration_pairs.csv#L3639), latency was **20.54% higher** with `embedding_batch_num` set to 49 than with 41. The pair violates Speedup.

## Quality

The Quality oracle applies to options whose higher values are expected to improve or preserve answer quality. A pair violates this oracle if answer quality is **more than 5% lower** at the larger setting.

**Example.** In [NaiveRAG](../data/NaiveRAG/configuration_pairs.csv#L1337), answer quality was **7.00% lower** with `RETRIEVER_K` set to 9 than with 6. The pair violates Quality.

## Token

The Token oracle applies to options whose lower values are expected to reduce token consumption or leave it unchanged. A pair violates this oracle if token consumption is **more than 5% higher** at the lower setting.

**Example.** In [LightRAG](../data/LightRAG/configuration_pairs.csv#L14247), the recorded token metric was **6.95% higher** with `max_token_for_global_context` set to 2,144 than with 4,150. The pair violates Token.

## Invariant

The Invariant oracle applies to options whose values are expected to have little effect on execution time or answer quality. A pair violates this oracle if the slowdown factor or the quality degradation factor **exceeds 3**.

**Example.** In [NaiveRAG](../data/NaiveRAG/configuration_pairs.csv#L2925), execution took **3.19 times as long** with `embedding_temperature` set to 0.6923 as with 0.6064. The pair violates Invariant.

## Success

The Success oracle checks whether the RAG system can complete the same task under both configurations. A pair violates this oracle if **either execution fails to complete**.

**Example.** In [LightRAG](../data/LightRAG/configuration_pairs.csv#L10859), **at least one run failed to complete** the task when comparing the `global` and `hybrid` retrieval modes. The pair violates Success.
