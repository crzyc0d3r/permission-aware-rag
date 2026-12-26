"""An authoritative, in-memory directory and document source for the lab."""

from dataclasses import dataclass, field

Account = tuple[str, str]  # tenant, authenticated user ID
Key = tuple[str, str]      # tenant, document ID


@dataclass(frozen=True)
class Principal:
    account: Account
    groups: frozenset[str]


@dataclass(frozen=True)
class ACL:
    groups: frozenset[str] = frozenset()
    users: frozenset[str] = frozenset()
    denied: frozenset[str] = frozenset()

    def permits(self, who: Principal) -> bool:
        name = who.account[1]
        return name not in self.denied and bool(
            name in self.users or self.groups & who.groups
        )

    def inherit(self, parent: "ACL") -> "ACL":
        return ACL(self.groups | parent.groups, self.users | parent.users,
                   self.denied | parent.denied)


@dataclass(frozen=True)
class Document:
    text: str
    acl: ACL | None
    folder: str | None = None


@dataclass
class Source:
    users: dict[Account, frozenset[str]]
    documents: dict[Key, Document]
    folders: dict[Key, ACL] = field(default_factory=dict)
    unavailable: set[Key] = field(default_factory=set)

    def identity(self, account: Account) -> Principal:
        if account not in self.users:
            raise PermissionError("Unknown account")
        return Principal(account, self.users[account])

    def policy(self, key: Key) -> ACL | None:
        doc = self.documents.get(key)
        if doc is None or doc.acl is None:
            return None
        if doc.folder is None:
            return doc.acl
        parent = self.folders.get((key[0], doc.folder))
        return doc.acl.inherit(parent) if parent is not None else None

    def readable(self, account: Account, key: Key, indexed_text: str) -> bool:
        """Resolve current memberships and policy even if both replicas are stale."""
        if account[0] != key[0] or key in self.unavailable or account not in self.users:
            return False
        acl = self.policy(key)
        return bool(acl and acl.permits(self.identity(account))
                    and self.documents[key].text == indexed_text)
