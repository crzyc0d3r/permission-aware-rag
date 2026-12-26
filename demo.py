"""Replay the same query before, during and after an access change."""

import argparse
from dataclasses import replace
import json

from policy import ACL, Document, Source
from retrieval import Search

ENGINEER = ("acme", "engineer")
LEAD = ("acme", "lead")
QUERY = "release plan"
PLAN = ("acme", "D1")
TEAM = ("acme", "D2")


def fixture() -> Source:
    engineering = ACL(groups=frozenset({"engineering"}))
    leadership = ACL(groups=frozenset({"leadership"}))
    return Source(
        users={ENGINEER: engineering.groups, LEAD: leadership.groups | engineering.groups,
               ("other", "engineer"): engineering.groups},
        folders={("acme", "strategy"): leadership},
        documents={
            PLAN: Document("Release plan. Acquisition.", ACL(), "strategy"),
            TEAM: Document("Release plan. Budget reserve.", leadership),
            ("acme", "D3"): Document("Release plan. Test API compatibility.", engineering),
            ("acme", "D4"): Document("Release plan. Update regional price list.",
                                     ACL(groups=frozenset({"sales"}))),
            ("acme", "D5"): Document("Launch plan. Document public endpoint changes.",
                                     engineering),
            ("acme", "D6"): Document("Rollout roadmap. Retry canaries in the west region.",
                                     ACL(users=frozenset({"engineer", "lead"}))),
            ("other", "D1"): Document("Release plan. Other tenant.", engineering),
        },
    )


def revoke(source: Source) -> None:
    for key in (PLAN, TEAM):
        doc = source.documents[key]
        source.documents[key] = replace(doc, acl=ACL(denied=frozenset({"lead"})))


def scenario():
    source = fixture()
    search = Search(source)
    rows = []

    def capture(label, who=LEAD, **options):
        result = search.ask(who, QUERY, **options)
        rows.append(dict(step=label, user=who[1], cache=result.cache,
                         considered=result.candidates, rejected=result.rejected,
                         documents=[row.key[1] for row in result.answer.context],
                         answer=result.answer.summary, embeddings=search.embeddings_built))
        return result.answer.handle

    capture("Filter after top three", ENGINEER, mode="post")
    capture("Filter before and after ranking", ENGINEER)
    handle = capture("Prime the lead's cache")
    capture("Repeat with warm cache")
    revoke(source)
    capture("Revoke while index is stale")
    try:
        search.share(LEAD, handle)
    except PermissionError:
        pass
    else:
        raise AssertionError("A stale summary was shared")
    capture("Fetch extra candidates", extra=3)
    search.reconcile()
    capture("Reconcile permissions")
    source.documents[PLAN] = replace(source.documents[PLAN], acl=ACL())
    capture("Restore grant before sync")
    search.sync_document(PLAN)
    capture("Apply permission event")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit the full replay")
    args = parser.parse_args()
    steps = scenario()
    if args.json:
        print(json.dumps(steps, indent=2))
    else:
        print(f"{'Experiment':35} {'Account':10} {'Cache':12} {'Rejected':9} Context")
        for step in steps:
            print(f"{step['step']:35} {step['user']:10} {step['cache']:12} "
                  f"{step['rejected']:<9} {', '.join(step['documents'])}")
        print(f"Embeddings built: {steps[0]['embeddings']} -> {steps[-1]['embeddings']}")
        print("Sharing the old summary after revocation was denied.")
