# Public-finance retrieval failure analysis

The frozen final set has 22/37 answerable queries without a directly relevant chunk in the accepted top five. The top results and scores remain in `artifacts/evaluation/public_finance_final.json`.

## Dominant failure classes

1. **Wrong year, correct entity/metric.** Repeated SEC facts for adjacent years receive nearly identical cosine scores. Examples include shares outstanding for Bank of America, Citigroup, Wells Fargo, Goldman Sachs, and BNY Mellon. This explains document Recall@5 of 0.784 versus chunk Recall@5 of 0.378.
2. **Cross-language mismatch.** Vietnamese questions against English SEC facts reached only 0.111 chunk Recall@5 and MRR 0.037. Some top results switch entirely to Vietnamese World Bank material despite the requested U.S. entity.
3. **Generic semantic similarity.** Phrases such as “reported value,” “fiscal year,” and “financial facts table” dominate the embedding while exact entity/concept/year tokens are insufficiently discriminative.
4. **Table row/year competition.** Table queries reached 0.333 Recall@5. SEC extraction preserves entity, concept, definition, year, value, and unit, so most failures are ranking among structurally similar rows rather than missing extraction. Long PDF tables remain underrepresented and may still suffer row/column context loss.
5. **Source-version ambiguity.** Vietnamese growth questions retrieve a different World Bank forecast vintage (for example March 2025 instead of August 2024) because both discuss the same country, years, and GDP outlook.

## Data-quality issue

One final factual query contains `None` as its concept label because SEC supplied a null label and the corpus builder did not fall back to the concept identifier. It is disclosed rather than repaired after the final run. This contributes one malformed benchmark item and should be corrected only in a new dataset version.

## Table diagnosis

For structured SEC facts, extraction is not the primary bottleneck: direct row context is present. Ranking fails on year-sensitive near duplicates. For SBV/World Bank PDF tables, the small sample prevents a defensible extraction conclusion. A table-specialized model is not justified by this evidence yet.
