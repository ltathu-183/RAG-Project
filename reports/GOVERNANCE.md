# Governance and traceability

Documents now carry `document_id`, owner, roles, groups, classification, source, content hash, and timestamps in SQLite and chunk metadata. Retrieval accepts an `AccessScope` and requires classification clearance, group membership when restricted, and either owner or role authorization. Tests demonstrate role, group, and classification isolation.

Audit events are JSONL records at `logs/audit.jsonl` for ingestion, retrieval, and generation. They include request/document/chunk IDs, scores, model identifier, actor scope, timestamp, and outcome. Raw document text and raw queries are intentionally excluded to reduce sensitive-data exposure.

This is a demonstrator, not IAM. The API currently trusts identity/role fields supplied in the request; a real deployment must derive them from authenticated, signed claims. Audit logs also need restricted permissions, rotation, retention, integrity protection, and centralized monitoring before handling sensitive data.

## Neural/FAISS regression

`tests/test_neural_governance_regression.py` exercises real MiniLM and selected E5 embeddings with FAISS. `tests/test_confirmatory_freeze.py` applies authorization filtering to the frozen E5 confirmatory rankings. The tests verify that a higher-ranked restricted chunk is removed, a lower-ranked public chunk remains available, all evidence is removed under a denied scope, the endpoint abstains without invoking generation, and emitted audit JSON contains IDs/scores but neither raw query nor document text. Full suite result: 28 passed.

Evaluation labels refer to the public scope only. Restricted chunks are filtered before ranking is accepted; inaccessible chunks must not count as available relevance evidence.
