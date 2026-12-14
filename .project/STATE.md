---
pipeline: gsd-path/v2
project: fluenz
milestone: onnx-export
phase: shipped
                    # inspect only for brownfield; greenfield starts at define
                    # roadmap only in program flow (CHARTER.md exists)
status: done
branch: gsd-path/M005
                    # the router rebinds before any next-milestone file change
                    # the bound branch is never main; ship integrates it there
archive: .project/archive/005-onnx-export
integration_default: direct
integration: direct
integration_source: default
default_branch: main # origin default branch; initialization records it once, nothing changes it
---

# Project State

One file, always current. The router reads this first; every phase updates
it on completion. If this file and the artifacts disagree, the artifacts win
— fix this file.

## Log

<!-- append one line per transition: date, phase, event -->
- 2026-12-13 — inspect — project initialized
- 2026-12-13 — inspect — router bound initial milestone
- 2026-12-13 — inspect — inspection artifacts passed
- 2026-12-13 — define — definition started
- 2026-12-13 — define — program charter approved
- 2026-12-13 — research — research started
- 2026-12-13 — research — research complete: .project/research/RESEARCH.md; dispatched domain, stack, pitfalls, similar; skipped none; 5 questions
- 2026-12-13 — decide — decision synthesis started
- 2026-12-13 — decide — synthesis validated: .project/SYNTHESIS.md (19 decisions; interpreter ruling recorded)
- 2026-12-13 — roadmap — roadmap started
- 2026-12-13 — roadmap — program roadmap approved
- 2026-12-13 — define — definition started
- 2026-12-13 — define — milestone intent approved
- 2026-12-13 — plan — planning started
- 2026-12-13 — plan — plan approved
- 2026-12-13 — build — build started
- 2026-12-13 — build — T001 NEEDS-ORCHESTRATOR answered by user ruling '1': rocm extra deferred to M003; T001 AC4/Approach repaired as plan defect; attempt-1 files preserved in scratch; T001 back to pending for redispatch
- 2026-12-13 — build — wave 1/3 done, 1 review cycle(s): pass
- 2026-12-13 — build — wave 2/3 done, 1 review cycle(s): pass
- 2026-12-13 — build — wave 3/3 done, 1 review cycle(s): pass (verify-only)
- 2026-12-13 — ship — build done; final review pending
- 2026-12-13 — ship — final gate passed; shipping approval pending
- 2026-12-13 — shipped — archive preflight passed; shipment recorded
- 2026-12-13 — inspect — next milestone M002 neural-free-baseline bound at base d35ae54170080b4f21506b24db5382e46cb0bea0; M001 integrated d35ae54170080b4f21506b24db5382e46cb0bea0 (archive .project/archive/001-dict-lattice-coverage, ship a6cf9202ec4468bd516f87b2192e198a9dc14e73, branch gsd-path/M001)
- 2026-12-13 — inspect — inspection artifacts passed (prior DOCS-AUDIT rows 10-11 had an orchestrator-introduced empty cell; gate run on a column-corrected prior with identical values)
- 2026-12-13 — define — define started (milestone + brownfield)
- 2026-12-13 — define — milestone intent approved
- 2026-12-13 — plan — planning started
- 2026-12-13 — plan — plan approved
- 2026-12-13 — build — build started
- 2026-12-13 — build — wave 1/3 done, 1 review cycle(s): pass
- 2026-12-13 — build — T004 plan defect repaired: Verify jsonl absence check scoped to lattice_scorer (pipeline ledgers matched); attempt-1 files preserved in scratch
- 2026-12-13 — build — wave 2/3 done, 1 review cycle(s): pass
- 2026-12-14 — build — wave 3/3 done, 1 review cycle(s): pass (verify-only)
- 2026-12-14 — ship — build done; final review pending
- 2026-12-14 — ship — final gate passed; shipping approval pending
- 2026-12-14 — shipped — archive preflight passed; shipment recorded
- 2026-12-14 — inspect — next milestone M003 small-scale-training bound at base 7443f4ca47ddc250670c9a23cf791ec8c568e6a2; M002 integrated 7443f4ca47ddc250670c9a23cf791ec8c568e6a2 (archive .project/archive/002-neural-free-baseline, ship 6d8fbb24d25b9bd0861ee56be3efe1e376a8dfb2, branch gsd-path/M002)
- 2026-12-14 — inspect — inspection artifacts passed
- 2026-12-14 — define — define started (milestone + brownfield)
- 2026-12-14 — define — milestone intent approved
- 2026-12-14 — plan — planning started
- 2026-12-14 — plan — plan approved
- 2026-12-14 — build — build started
- 2026-12-14 — build — wave 1/3 done, 1 review cycle(s): pass
- 2026-12-14 — build — wave 2/3 done, 1 review cycle(s): pass
- 2026-12-14 — build — wave 3/3 done, 1 review cycle(s): pass
- 2026-12-14 — ship — build done; final review pending
- 2026-12-14 — ship — final gate passed; shipping approval pending
- 2026-12-14 — shipped — archive preflight passed; shipment recorded
- 2026-12-14 — inspect — next milestone M004 full-training-eval bound at base bbb6ed88a15065b1f130b0769e855a9d2c690e75; M003 integrated bbb6ed88a15065b1f130b0769e855a9d2c690e75 (archive .project/archive/003-small-scale-training, ship 3c21f6e260f4943a139d76ff1588dfa9084df9d7, branch gsd-path/M003)
- 2026-12-14 — inspect — inspection artifacts passed
- 2026-12-14 — define — define started (milestone + brownfield)
- 2026-12-14 — define — milestone intent approved
- 2026-12-14 — plan — planning started
- 2026-12-14 — plan — plan approved
- 2026-12-14 — build — build started
- 2026-12-14 — build — wave 1/3 done, 1 review cycle(s): pass
- 2026-12-14 — build — wave 2/3 done, 1 review cycle(s): pass
- 2026-12-14 — build — wave 3/3 done, 1 review cycle(s): pass
- 2026-12-14 — ship — build done; final review pending
- 2026-12-14 — ship — final gate passed; shipping approval pending
- 2026-12-14 — shipped — archive preflight passed; shipment recorded
- 2026-12-14 — inspect — next milestone M005 onnx-export bound at base 3297a02102bb267f099be0d53cf4fa846b169c48; M004 integrated 3297a02102bb267f099be0d53cf4fa846b169c48; previous archive .project/archive/004-full-training-eval ship 68c907f8d60c0e5b520d7514278a77f4d7d0fd03 branch gsd-path/M004
- 2026-12-14 — inspect — inspection artifacts passed
- 2026-12-14 — define — define started (milestone + brownfield)
- 2026-12-14 — define — milestone intent approved
- 2026-12-14 — plan — planning started
- 2026-12-14 — plan — plan approved
- 2026-12-14 — build — build started
- 2026-12-14 — build — wave 1/3 done, 1 review cycle(s): pass
- 2026-12-14 — build — wave 2/3 done, 1 review cycle(s): pass
- 2026-12-14 — build — user ruling on testvector size (42.7 MB as indented JSON): "gzip 圧縮する (推奨)" — SC4 testvectors/*.json must change to gzip; build intent corrections needed before T004
- 2026-12-14 — define — build intent corrections requested
- 2026-12-14 — define — build recovery: {"base": "658044ec7211cef33b95b63fc29daf399e1b2a73", "branch": "gsd-path/M005", "kind": "define", "source": "build"}
- 2026-12-14 — define — milestone intent approved
- 2026-12-14 — plan — planning started
- 2026-12-14 — plan — plan approved
- 2026-12-14 — build — build started
- 2026-12-14 — build — wave 1/3 done, 1 review cycle(s): pass
- 2026-12-14 — build — wave 2/3 done, 1 review cycle(s): pass
- 2026-12-15 — build — wave 3/3 done, 1 review cycle(s): pass
- 2026-12-15 — ship — build done; final review pending
- 2026-12-15 — ship — final gate passed; shipping approval pending
- 2026-12-15 — shipped — archive preflight passed; shipment recorded
