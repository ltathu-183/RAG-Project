from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class AccessScope:
    """Small document-level policy model; this is not an IAM replacement."""

    user_id: str = "anonymous"
    roles: frozenset[str] = field(default_factory=lambda: frozenset({"public"}))
    groups: frozenset[str] = field(default_factory=frozenset)
    max_classification: int = 0

    @classmethod
    def build(cls, user_id: str, roles: Iterable[str], groups: Iterable[str], max_classification: int = 0):
        return cls(user_id, frozenset(roles), frozenset(groups), max_classification)


CLASSIFICATION_LEVELS = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}


def is_authorized(metadata: dict, scope: AccessScope | None) -> bool:
    scope = scope or AccessScope()
    required_roles = set(metadata.get("roles") or ["public"])
    required_groups = set(metadata.get("groups") or [])
    level = CLASSIFICATION_LEVELS.get(metadata.get("classification", "public"), 3)
    owner_ok = bool(metadata.get("owner")) and metadata["owner"] == scope.user_id
    role_ok = bool(required_roles & set(scope.roles))
    group_ok = not required_groups or bool(required_groups & set(scope.groups))
    return level <= scope.max_classification and group_ok and (owner_ok or role_ok)
