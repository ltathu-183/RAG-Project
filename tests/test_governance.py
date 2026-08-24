from app.governance.access import AccessScope, is_authorized


def test_role_isolation():
    document = {"roles": ["risk"], "groups": [], "classification": "internal", "owner": "alice"}
    risk = AccessScope.build("bob", ["risk"], [], 1)
    operations = AccessScope.build("carol", ["operations"], [], 1)
    assert is_authorized(document, risk)
    assert not is_authorized(document, operations)


def test_classification_and_group_are_both_enforced():
    document = {"roles": ["risk"], "groups": ["model-review"], "classification": "confidential"}
    assert not is_authorized(document, AccessScope.build("u", ["risk"], ["model-review"], 1))
    assert not is_authorized(document, AccessScope.build("u", ["risk"], ["other"], 2))
    assert is_authorized(document, AccessScope.build("u", ["risk"], ["model-review"], 2))


def test_missing_acl_defaults_to_public():
    assert is_authorized({}, AccessScope())
