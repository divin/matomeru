# Job source feasibility recon (2026-12-03)

Findings from probing the 8 candidate job-search sites with plain HTTP
(`curl` with a browser UA) and through Sagashi's `fetch_page` MCP tool
(Crawl4AI/Playwright). Purpose: decide what `matomeru-jobs` (third cron
command) can ingest and with which adapters.

## Decisions made during this session

- `matomeru-jobs` becomes a third cron-driven digest command, mirroring
  `matomeru-arxiv`.
- Selection: reranker threshold against the CV (deterministic), then one
  LLM summary pass (`summary` + `why_relevant`) for postings above
  threshold. No LLM screening stage.
- CV provided as a YAML file, referenced by path from `matomeru.toml`.
- v1 source set: 7 sites, OHB postponed.
- Hard filters (citizenship, clearance, required degrees): per-source
  keyword blocklist applied **before** reranking; dropped postings are
  logged, not silently discarded. Documented limitation: a pure reranker
  threshold cannot catch binary eligibility constraints.

## Per-site results

| Site | Platform | Verdict | Ingest path |
|---|---|---|---|
| ESA (jobs.esa.int) | own (Phenom-style) | ✅ works | Server-rendered listing + detail pages; plain HTTP GET. 22 jobs in default listing. |
| Uni Tübingen ML Cluster | TYPO3 | ✅ works | Server-rendered full postings, plain HTTP GET. |
| HIDA Data Science Jobbörse | TYPO3 | ✅ works | Server-rendered list, paginated (`tx_dreipchelmholtzjobs_job[currentPage]=1,2,…`); entries link out to per-center systems (dzne.de, fz-juelich.de, …). 67 jobs. |
| SAP (jobs.sap.com) | Happydance | ✅ works | Server-rendered listing with title/team/location/date; 1218 jobs. |
| BWI (bwi.de/karriere/stellenangebote) | TYPO3 | ✅ works | Server-rendered job links in HTML (`/karriere/stellenangebote/job/<slug>`); `job_loader` AJAX exists but list is already in source. |
| DLR (jobs.dlr.de) | SuccessFactors | ✅ works | **RSS per keyword search**: `https://jobs.dlr.de/services/rss/job/?locale=de_DE&keywords=(Data Scientists)` — titles + descriptions (descriptions contain base64 images: strip them). The HTML search page itself is not server-rendered for results. |
| Airbus (ag.wd3.myworkdayjobs.com) | Workday | ✅ works (with UA) | List: `POST https://ag.wd3.myworkdayjobs.com/wday/cxs/ag/Airbus/jobs` body `{"appliedFacets":{},"limit":20,"offset":0,"searchText":"…"}` → JSON `total` + `jobPostings[]` (`title`, `externalPath`, `locationsText`, `postedOn`, `bulletFields`). Details: detail HTML (needs browser-ish UA) contains **JSON-LD `JobPosting`** with title, identifier, datePosted, employmentType, location, full description. Sagashi's crawler is **blocked** by Workday (406/blocked); direct httpx with a browser UA works. |
| OHB (career-ohb.csod.com) | Cornerstone CSOD | ❌ holdout | JS-only app; token endpoint `services/api/player/token` 401s without auth; `/ux/api/...` search endpoints 302→`/ui/error`. Sagashi's crawler renders the shell but the listing never loads (site's own default search shows count 0). ohb.de funnels all careers traffic to the CSOD site — no alternative backend. Postponed. |

## Adapter model for v1

Adapters are per **platform**, not per company:

1. `workday` — tenant + site params → JSON list API + JSON-LD details.
2. `successfactors-rss` — base URL + keywords → RSS items.
3. `generic-html` — per-site listing parser (ESA, BWI, Tübingen, HIDA,
   SAP each need a small parser; no API work involved).

Notes:

- Workday's `tenant`/`site` are extractable from the careers page source
  (`tenant: "ag"`, `siteId: "Airbus"`), so new Workday employers are
  config-only additions.
- HIDA is an aggregator over per-center systems; its entries still carry
  enough text (category, title, center, location, direct link) for
  reranking, with detail fetching deferred or skipped.
- DLR RSS descriptions embed base64 images — must be stripped before
  hashing/dedup or the content hash will churn on irrelevant bytes.
