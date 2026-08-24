"""Render final reports from consumed confirmation artifacts; no retrieval."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; ART=ROOT/"artifacts"/"confirmation"
def main():
    s=json.loads((ART/"confirmation_summary.json").read_text(encoding="utf-8")); e=s["e5"]; b=s["baseline"]
    failures=s["e5_failures"]
    lines=["# Confirmatory failure analysis","","> Frozen results only. No query, relevance label, threshold, or retrieval configuration was changed after inspection.","","## Failure counts","" ]
    for name,count in s["failure_category_counts"].items(): lines.append(f"- {name}: {count}")
    lines += ["",f"At chunk Recall@5, transitions were: {s['transitions']}. E5 missed {len(failures)} of 64 answerable queries; MiniLM had {len(s['minilm_only_wins'])} exclusive wins.","","## Every E5 Recall@5 failure",""]
    for x in failures: lines.append(f"- `{x['query_id']}` ({x['language']}, {x['query_type']}): {x['category']} — {x['query']}")
    lines += ["","## MiniLM-only wins",""]
    for x in s["minilm_only_wins"]: lines.append(f"- `{x['query_id']}`: {x['query']} ({x['category']})")
    lines += ["","## Calibration failure","",f"The frozen E5 threshold accepted {e['abstention']['answerable_coverage']:.1%} of answerable queries and rejected all unanswerable queries. The {e['abstention']['false_rejection']:.1%} false-rejection rate is the sole failed predeclared confirmation gate. It must not be repaired using this consumed holdout."]
    (ROOT/"reports"/"CONFIRMATORY_FAILURE_ANALYSIS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    q=e["quality"]; qb=b["quality"]; p=s["paired_bootstrap"]["overall"]
    report=["# One-shot confirmatory evaluation","",f"**Decision: {s['decision']}**","",f"Frozen manifest: `{s['frozen_manifest_sha256']}`. The 74-query holdout was consumed once by frozen E5 and once by the predeclared MiniLM control.","","## Quality","","| Model | Chunk R@1 | R@3 | R@5 | R@10 | Doc R@5 | MRR | nDCG@5 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,x in (("MiniLM",qb["overall"]),("E5",q["overall"])): report.append(f"| {name} | {x['recall@1']:.3f} | {x['recall@3']:.3f} | {x['recall@5']:.3f} | {x['recall@10']:.3f} | {x['document_recall@5']:.3f} | {x['mrr']:.3f} | {x['ndcg@5']:.3f} |")
    report += ["","## Generalization", "",f"E5's Recall@5 advantage was {p['recall@5']['difference']:+.3f}, paired 95% CI [{p['recall@5']['ci95'][0]:+.3f}, {p['recall@5']['ci95'][1]:+.3f}]. Development Recall@5 shifted from {s['development_to_confirmation']['overall_recall@5']['development']:.3f} to {s['development_to_confirmation']['overall_recall@5']['confirmation']:.3f}; cross-lingual Recall@5 shifted from 1.000 to {q['query_type:cross_lingual']['recall@5']:.3f}. The gain generalizes, but near-perfect development performance does not.","","## Abstention and decision","",f"E5 correct abstention {e['abstention']['correct_abstention']:.3f}, false acceptance {e['abstention']['false_acceptance']:.3f}, coverage {e['abstention']['answerable_coverage']:.3f}, false rejection {e['abstention']['false_rejection']:.3f}. Coverage failed the predeclared 0.70 gate, so full canonical confirmation is not permitted.","",s["development_restriction"]]
    (ROOT/"reports"/"CONFIRMATORY_EVALUATION.md").write_text("\n".join(report)+"\n",encoding="utf-8")
if __name__=="__main__": main()
