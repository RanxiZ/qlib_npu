# L1 dW RNA Reg stage receipt
Target user-specified Ascend950PR / dav-3510. Official ops-direct-invoke-flash workflow read. Canonical skill mul used for Reg and CMake structure.
Complexity simple: pure elementwise integer bit transform, no casts/reduction/UB copies. harness.review=auto: definition/design subagent reviews skipped by configuration. Required read-only Reg API query completed PASS with target SDK compilation caveat. harness.test_gate=off.
- [x] 0 preparation: source witnesses inspected; no device probe (user prohibits NPU execution), target supplied explicitly.
- [x] 1 state and definition/design documents
- [x] 2 complete source skeleton/host/CMake provided
- [ ] 2 target configuration/build success: BLOCKED locally, cmake missing (exit 127)
- [x] 3 arithmetic definition
- [x] 4 design and UB/DMA/mask checks
- [x] 5 host tests and real-shape device regression/timing entry supplied
- [x] 6 full kernel implemented, API/static scan completed
- [ ] 6 target compilation and target tests: NOT RUN
- [ ] 7 board validation: NOT AUTHORIZED, no SSH/publish/queue/device work performed
- [x] 7.5 test gate disabled as configured
- [x] 8 source delivery and limitations recorded; hardware acceptance remains pending
CPU checks: 104600 word patterns PASS; supplied controlled replay RNA 20/20 both paths, RNE 16/20, FP32 8/20. Python syntax PASS with local pycache prefix. No compiled shared library exists; artifact SHA unavailable (not fabricated).
