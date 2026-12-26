# Permission-aware RAG

Ask two people the same question about a product release. The engineering team needs test plans and rollout instructions. A team lead can also see an acquisition and a budget reserve. What happens if the lead loses access while an answer is still cached?

This offline lab lets you inspect the exact text that would enter a model prompt. It splits synthetic documents into paragraphs, builds sparse vectors, combines vector and keyword scores, checks access, and constructs a short extractive answer with citations. No keys, downloads or services are required.

## Run

Use Python 3.10 or later from this directory.

```sh
python demo.py
python demo.py --json > replay.json
python -m unittest -v
```

The first command compares nine requests. The JSON version includes the verified snippets and citations. Open `demo.py` to change groups, folder rules or the query.

| Request | Chunks that reach the answer | What changed |
|---|---|---|
| Engineer, authorize after ranking | D3 | Two blocked documents consumed top-three slots. |
| Engineer, filter first and verify again | D3, D5, D6 | The index ranked only eligible chunks. |
| Lead, first and repeated request | D1, D2, D3 | A cached answer still needs three current source checks. |
| Lead, revoked before index refresh | D3 | Two stale grants invalidate the cached answer. |
| Same request with three extra candidates | D3, D5, D6 | Lower-ranked eligible chunks fill the gaps. |
| After reconciliation | D3, D5, D6 | All seven vectors were reused. |
| Newly granted D1, before the event | D3, D5, D6 | The cached result still omits the newly visible plan. |
| After the grant event | D1, D3, D5 | The updated filter can select D1 again. |

The synthetic dataset includes the same document ID in two tenants. The query uses `release plan`. D6 contains only synonyms for those terms, so a keyword-only search would miss it.

## Code map

| File | Responsibility |
|---|---|
| `policy.py` | Owns current accounts, group membership, documents and folder policies. Combines direct and inherited grants with user denials and checks content freshness. |
| `retrieval.py` | Builds chunk vectors, refreshes copied policies, ranks candidates, verifies sources, scopes the answer cache and checks shared summaries. |
| `demo.py` | Defines the fixture and drives the nine requests, including a failed attempt to reopen a revoked answer. |
| `test_retrieval.py` | Checks context and citations across tenants, grants, revocations, missing policies, outages, deletions and content changes. |
| `requirements.txt` | Records the standard-library runtime. |

```mermaid
flowchart TD
    S[Document source and directory] -->|Events and reconciliation| I[Paragraphs, vectors and copied ACLs]
    U[Authenticated account and query] --> C{Cached answer?}
    C -->|Miss or stale| R[Rank by concept and keyword scores]
    I -->|Tenant and optional ACL filter| R
    R --> V[Check current access and content for each source]
    S --> V
    C -->|Hit| H[Revalidate every citation]
    D[Open shared answer] --> H
    S --> H
    H -->|All verified| A[Return cited text]
    H -->|Any failure| B[Reject share or discard cache entry]
    B -->|Retry query only| R
    V -->|Verified chunks only| A
```

## How the experiment works

- `post` ranks within the tenant, then authorizes. `two-stage` also checks the copied ACL before either scoring channel. Both require current authorization before composing context. Increase `extra` to trade more source checks for recall.
- Vectors are normalized counts with three synonym mappings. Ranking weights cosine similarity at 80% and exact query token coverage at 20%. These choices make scores reproducible on a laptop.
- `sync_document` handles one document event. `reconcile` refreshes all memberships and policies, including inherited rules and missed deletions. Only new or changed text triggers embedding work.
- Cache entries depend on tenant, account, current groups, exact query and search options. A failed source check invalidates the whole answer. The shared-answer path looks up a server-held handle and checks every source again for the recipient.
- An unknown identity raises an error. Missing ACLs, missing parents, deleted documents, changed text and unavailable authorization checks exclude the affected sources. An explicit user denial overrides direct and inherited grants.

This is a single-process teaching example. The caller supplies a trusted account from the fixture. A service must derive it from its own authenticated session. The diagnostic counts and full replay are for the operator. Keep them away from end users. There is no concurrent change handling, production identity provider, persistent storage, language model or external connector. The cache uses exact queries and the answer simply concatenates verified excerpts.

For a larger search stack, explore [Onyx](https://github.com/onyx-dot-app/onyx). For design guidance, see the [OWASP authorization cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html).
