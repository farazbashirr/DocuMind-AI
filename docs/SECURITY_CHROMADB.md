# ChromaDB dependency security risk

This document records the known risk from the pinned ChromaDB dependency. It
does **not** claim that the advisories are fixed, and no dependency changes were
made in this phase.

**Advisory verification date: 2026-11-27.**

## Installed version (directly verified)

`backend/requirements.txt` pins:

```
chromadb==1.5.9
langchain-chroma==1.2.0
```

PyPI metadata for `langchain-chroma==1.2.0` declares `chromadb>=1.5.5`, so
downgrading below that floor would break the LangChain integration. No upgrade
or downgrade was performed here.

## Advisories (verified 2026-11-27)

The records below were checked directly against the NVD CVE records and the
GitHub Advisory Database on 2026-11-27. Severity and CVSS v4 values are the NVD
values unless noted otherwise. GitHub's displayed score is included where it
differs.

| Advisory | Severity / CVSS | Affected versions | Patched status | Authoritative records |
| --- | --- | --- | --- | --- |
| CVE-2026-45829 (GHSA-f4j7-r4q5-qw2c, PYSEC-2026-311) | **Critical**, CVSS 4.0 **10.0** (NVD). GitHub displays Critical 9.3. | `>=1.0.0, <=1.5.9` (GitHub); NVD describes 1.0.0 and later as affected. | **None listed** in NVD or GitHub as of 2026-11-27. | [NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-45829), [GitHub Advisory](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c) |
| CVE-2026-45833 (GHSA-36p7-vc44-83pf, PYSEC-2026-3814) | **Critical**, CVSS 4.0 **9.4**. | `>=0.4.17, <=1.5.9` (GitHub and NVD). | **None listed** in NVD or GitHub as of 2026-11-27. | [NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-45833), [GitHub Advisory](https://github.com/advisories/GHSA-36p7-vc44-83pf) |
| CVE-2026-45831 (GHSA-xph7-9rjv-w5fr, PYSEC-2026-3815) | **High**, CVSS 4.0 **8.8**. | `>=0.5.0, <=1.5.9` (GitHub and NVD). | **None listed** in NVD or GitHub as of 2026-11-27. | [NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-45831), [GitHub Advisory](https://github.com/advisories/GHSA-xph7-9rjv-w5fr) |
| CVE-2026-45830 (GHSA-2wm9-hf6c-p5cr, PYSEC-2026-3813) | **High**, CVSS 3.1 **8.8** (NVD primary); CVSS 4.0 **8.8** is also documented by NVD and GitHub. | `>=0.4.17, <=1.5.9` (GitHub and NVD). | **None listed** in NVD or GitHub as of 2026-11-27. | [NVD](https://nvd.nist.gov/vuln/detail/CVE-2026-45830), [GitHub Advisory](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr) |

Descriptions from the advisories:

- **CVE-2026-45829:** pre-authentication code injection by supplying a malicious
  model repository with `trust_remote_code=true` to a Chroma HTTP collections
  endpoint.
- **CVE-2026-45833:** code injection by an authenticated actor with
  `UPDATE_COLLECTION` permission using the same `trust_remote_code=true` model
  repository mechanism.
- **CVE-2026-45831:** `SimpleRBACAuthorizationProvider` checks whether a user
  holds a permission but does not bind it to a tenant, database, or collection,
  allowing cross-tenant actions.
- **CVE-2026-45830:** missing authorization validation lets any authenticated
  user read, write, update, or delete data in another tenant's collection.

No patched version is listed for any of the four advisories in the authoritative
records checked on 2026-11-27. This document therefore does not assert that any
of them is fixed.

## Embedded local usage vs. a remotely exposed Chroma server

Directly verified from `backend/app/main.py` and
`backend/app/integrations/vectorstore.py`:

- The app constructs an embedded client: `chromadb.PersistentClient(path=...)`
  for persistent deployments (and `EphemeralClient()` only for tests).
- There is no ChromaDB HTTP server, no Chroma auth/RBAC configuration, and no
  network listener for the vector store.
- No `trust_remote_code` parameter is used, and `embedding_function=None` is
  passed to `langchain_chroma.Chroma`; embeddings are computed by the app and
  supplied explicitly.

Consequences for this application's deployment architecture:

- The HTTP-endpoint pre-authentication and authenticated code-injection paths
  described in CVE-2026-45829 and CVE-2026-45833 are not reachable here because
  there is no exposed Chroma HTTP collections API and no
  `trust_remote_code=true` path.
- The RBAC and cross-tenant paths described in CVE-2026-45831 and
  CVE-2026-45830 are not reachable here because there is no Chroma server, no
  Chroma authentication, and no tenant-scoped RBAC configuration.
- This does **not** eliminate vulnerable-dependency risk. The vulnerable library
  is still imported and executed in-process. A future change that exposes a
  Chroma HTTP server, enables Chroma auth/RBAC, enables remote embedding
  functions, or sets `trust_remote_code=true` would reintroduce those paths.
  Supply-chain and latent-code-path risk remain, but these advisories should not
  be read as a demonstrated remote exploit against the current architecture.

## Risk acceptance and follow-up

- Keep ChromaDB embedded, not network-exposed, and without Chroma auth/RBAC or
  remote model loading.
- Do not enable `trust_remote_code`, remote embedding functions, or a Chroma
  HTTP server while the pinned version has no listed patched release.
- Run `pip-audit` and review OSV/GitHub advisories periodically, for example:

  ```bash
  .venv/bin/pip-audit --format json -r backend/requirements.txt
  ```

- Re-verify advisory status before every release and record the verification
  date.
- If the risk becomes unacceptable, evaluate an alternative vector store;
  such a migration is outside this phase.

## Sources used for the 2026-11-27 verification

- `backend/requirements.txt` — pinned `chromadb==1.5.9` and
  `langchain-chroma==1.2.0`.
- PyPI package metadata — <https://pypi.org/pypi/langchain-chroma/1.2.0/json>
  (`chromadb>=1.5.5`).
- NVD CVE records —
  [45829](https://nvd.nist.gov/vuln/detail/CVE-2026-45829),
  [45833](https://nvd.nist.gov/vuln/detail/CVE-2026-45833),
  [45831](https://nvd.nist.gov/vuln/detail/CVE-2026-45831),
  [45830](https://nvd.nist.gov/vuln/detail/CVE-2026-45830).
- GitHub Advisory Database —
  [GHSA-f4j7-r4q5-qw2c](https://github.com/advisories/GHSA-f4j7-r4q5-qw2c),
  [GHSA-36p7-vc44-83pf](https://github.com/advisories/GHSA-36p7-vc44-83pf),
  [GHSA-xph7-9rjv-w5fr](https://github.com/advisories/GHSA-xph7-9rjv-w5fr),
  [GHSA-2wm9-hf6c-p5cr](https://github.com/advisories/GHSA-2wm9-hf6c-p5cr).
