"""Check the paper tables with the Python standard library."""

import csv


from pathlib import Path

from collections import Counter

root = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O.")


def read(path):
    with (root / path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


systems = read("systems.csv")
issues = read("configuration_issues.csv")
options = read("configuration_options.csv")
bugs = {
    (x["RAG system"], x["Issue number"]): x
    for x in issues
    if x["Issue type"] == "Configuration bug"
}
assert (len(systems), len(issues), len(bugs), len(options)) == (9, 591, 432, 430)
assert sum(int(s["Retrieved issues"]) for s in systems) == 4438
assert sum(int(s["Closed issues"]) for s in systems) == 3061
for s in systems:
    for k, records in zip(
        ("Configuration issues", "Configuration bugs", "Options"),
        (issues, bugs.values(), options),
    ):
        assert int(s[k]) == sum(x["RAG system"] == s["RAG system"] for x in records)
linked = set()
for x in options:
    links = [(x["RAG system"], k) for k in x["Configuration bug numbers"].split(", ")]
    linked.update(links)
    assert (x["Cross-stage effects"] == "Yes") == any(
        bugs[k]["Root cause stage"] != bugs[k]["Symptom stage"] for k in links
    )
assert linked == set(bugs)
assert Counter(x["Boundary-related"] for x in options) == {
    "Yes": 64,
    "No": 14,
    "Inconclusive": 8,
    "": 344,
}
assert sum(x["Value type"] == "Numerical" for x in options) == 86
prior = read("../MVP/domain_prior.csv")
stages = list(systems[0])[-6:]
counts = [sum(int(s[k]) for s in systems) for k in stages]
causes = Counter(x["External system"] or x["Root cause"] for x in bugs.values())
keys = [
    "Configuration handling bug",
    "RAG component implementation bug",
    "Inter-component integration bug",
    "LLM",
    "Database",
    "Embedding Model",
    "External Data Source",
    "Network Infrastructure",
    "External Application",
    "Reranking Model",
    "Resource provisioning and orchestration bug",
]
assert sum(counts) == 430 and set(keys) == set(causes)
weights = (
    [n / 430 for n in counts]
    + [causes[k] / 432 for k in keys]
    + [sum(x["Cross-stage effects"] == "Yes" for x in options) / 430]
)
assert [float(x["Coefficient"]) for x in prior] == weights
print("Empirical study and 18 coefficients verified.")


print("9 systems, 591 configuration issues, 432 configuration bugs, 430 options")
for row, count in zip(
    prior,
    counts
    + [causes[k] for k in keys]
    + [sum(x["Cross-stage effects"] == "Yes" for x in options)],
):
    print(row["Description"], count, format(float(row["Coefficient"]), ".2%"))
print(
    "External system adaptation bugs",
    sum(bool(b["External system"]) for b in bugs.values()),
)
print("Numerical options", sum(x["Value type"] == "Numerical" for x in options))
print("Boundary-related options", sum(x["Boundary-related"] == "Yes" for x in options))
