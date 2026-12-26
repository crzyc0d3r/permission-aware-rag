from dataclasses import replace
import unittest

from demo import ENGINEER, LEAD, PLAN, QUERY, TEAM, fixture, revoke, scenario
from policy import ACL, Document
from retrieval import Search


def ids(result):
    return [row.key[1] for row in result.answer.context]


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.source = fixture()
        self.search = Search(self.source)

    def ask(self, actor=ENGINEER, **kwargs):
        return self.search.ask(actor, QUERY, **kwargs)

    def test_top_three_recall(self):
        self.assertEqual(ids(self.ask(mode="post")), ["D3"])
        self.assertEqual(ids(self.ask()), ["D3", "D5", "D6"])
        self.assertEqual(ids(self.ask(mode="post", extra=3)), ids(self.ask()))

    def test_two_accounts_same_query(self):
        self.assertEqual(ids(self.ask(LEAD)), ["D1", "D2", "D3"])
        self.assertEqual(self.ask(LEAD).cache, "hit")
        result = self.ask()
        self.assertEqual(result.cache, "miss")
        self.assertNotIn("Acquisition", result.answer.summary)
        self.assertNotIn("Budget", result.answer.summary)

    def test_tenant_partition_even_with_identical_ids(self):
        other = ("other", "engineer")
        for mode in ("post", "two-stage"):
            result = self.ask(other, mode=mode)
            self.assertEqual(ids(result), ["D1"])
            self.assertNotIn("Other tenant", self.ask(LEAD, mode=mode, k=20).answer.summary)
            with self.assertRaises(PermissionError):
                self.search.share(LEAD, result.answer.handle)

    def test_revocation_despite_warm_cache_and_stale_index(self):
        self.ask(LEAD)
        revoke(self.source)
        result = self.ask(LEAD)
        self.assertEqual(result.cache, "invalidated")
        self.assertEqual(result.rejected, 2)
        self.assertEqual(ids(result), ["D3"])
        self.assertNotIn("Acquisition", str(result.answer.context))
        self.assertNotIn("Budget", result.answer.summary)
        self.assertEqual(ids(self.ask(LEAD, extra=3)), ["D3", "D5", "D6"])

    def test_current_membership_supersedes_replica(self):
        self.ask(LEAD)
        self.source.users[LEAD] = self.source.users[ENGINEER]
        self.assertEqual(ids(self.ask(LEAD)), ["D3"])
        self.search.reconcile()
        self.assertEqual(ids(self.ask(LEAD)), ["D3", "D5", "D6"])

    def test_one_inaccessible_citation_blocks_entire_summary(self):
        answer = self.ask(LEAD).answer
        self.assertEqual(self.search.share(LEAD, answer.handle), answer.summary)
        with self.assertRaises(PermissionError):
            self.search.share(ENGINEER, answer.handle)
        self.source.unavailable.add(PLAN)
        with self.assertRaises(PermissionError):
            self.search.share(LEAD, answer.handle)

    def test_permission_service_outage_then_recovery(self):
        self.ask(LEAD)
        self.source.unavailable.add(TEAM)
        self.assertEqual(ids(self.ask(LEAD)), ["D1", "D3"])
        self.source.unavailable.clear()
        self.assertEqual(ids(self.ask(LEAD)), ["D1", "D2", "D3"])

    def test_absent_acl_even_with_known_parent(self):
        self.source.documents[PLAN] = replace(self.source.documents[PLAN], acl=None)
        for mode in ("two-stage", "post"):
            self.assertNotIn("D1", ids(self.ask(LEAD, mode=mode)))
        self.search.reconcile()
        self.assertNotIn("D1", ids(self.ask(LEAD)))

    def test_deny_overrides_direct_and_inherited_grants(self):
        rule = ACL(users=frozenset({"lead"}), denied=frozenset({"lead"}))
        self.source.documents[PLAN] = replace(self.source.documents[PLAN], acl=rule)
        self.assertNotIn("D1", ids(self.ask(LEAD)))
        self.search.sync_document(PLAN)
        self.assertNotIn("D1", ids(self.ask(LEAD)))

    def test_missing_parent_fails_closed(self):
        self.source.folders.clear()
        self.assertNotIn("D1", ids(self.ask(LEAD)))

    def test_direct_user_grant_and_semantic_only_match(self):
        result = self.search.ask(ENGINEER, "launch plan")
        self.assertIn("D6", ids(result))
        row = next(c for c in result.answer.context if c.key[1] == "D6")
        self.assertTrue(set(row.keywords).isdisjoint({"launch", "plan"}))

    def test_stale_grant_recovers_without_embedding(self):
        built = self.search.embeddings_built
        self.source.documents[TEAM] = Document(
            self.source.documents[TEAM].text, ACL(users=frozenset({"engineer"}))
        )
        self.assertNotIn("D2", ids(self.ask()))
        self.search.sync_document(TEAM)
        self.assertIn("D2", ids(self.ask()))
        self.assertEqual(self.search.embeddings_built, built)

    def test_deleted_source_cannot_be_replayed(self):
        old = self.ask(LEAD).answer
        del self.source.documents[TEAM]
        self.assertNotIn("D2", ids(self.ask(LEAD)))
        self.search.reconcile()
        with self.assertRaises(PermissionError):
            self.search.share(LEAD, old.handle)

    def test_content_change_blocks_stale_chunks(self):
        old = self.ask(LEAD).answer
        self.source.documents[PLAN] = Document("Release plan.\nRelease plan revised.",
                                              ACL(users=frozenset({"lead"})))
        self.assertNotIn("D1", ids(self.ask(LEAD)))
        self.search.sync_document(PLAN)
        revised = self.ask(LEAD, k=10)
        self.assertEqual(ids(revised).count("D1"), 2)
        self.assertNotIn("Acquisition", revised.answer.summary)
        with self.assertRaises(PermissionError):
            self.search.share(LEAD, old.handle)

    def test_unchanged_paragraph_does_not_restore_a_superseded_summary(self):
        old = self.ask(LEAD, k=1).answer
        doc = self.source.documents[PLAN]
        self.source.documents[PLAN] = replace(doc, text=doc.text + "\nAcquisition canceled.")
        with self.assertRaises(PermissionError):
            self.search.share(LEAD, old.handle)
        self.search.sync_document(PLAN)
        with self.assertRaises(PermissionError):
            self.search.share(LEAD, old.handle)

    def test_policy_only_sync_keeps_authorized_shares_available(self):
        old = self.ask(LEAD).answer
        self.search.reconcile()
        self.assertEqual(self.search.share(LEAD, old.handle), old.summary)

    def test_missing_identity(self):
        self.ask(LEAD)
        del self.source.users[LEAD]
        with self.assertRaises(PermissionError):
            self.ask(LEAD)

    def test_no_match_and_unrecognized_handles(self):
        result = self.search.ask(LEAD, "unrelated")
        self.assertEqual(result.answer.context, ())
        self.assertEqual(result.answer.summary, "No verified evidence.")
        for handle in ("bogus", result.answer.handle):
            with self.assertRaises(PermissionError):
                self.search.share(LEAD, handle)

    def test_invalid_options(self):
        for opts in ({"k": 0}, {"extra": -1}, {"mode": "unverified"}):
            with self.assertRaises(ValueError):
                self.ask(**opts)
        with self.assertRaises(ValueError):
            self.search.ask(ENGINEER, "  ")

    def test_scenario(self):
        rows = scenario()
        self.assertEqual(len(rows), 9)
        self.assertEqual({r["embeddings"] for r in rows}, {7})
        self.assertNotIn("D1", rows[-2]["documents"])
        self.assertIn("D1", rows[-1]["documents"])
