# Table 1 — Scope & Native Eligibility

| fixture_id | model | particles | charge_pct | constraints | electrostatics | dt_fs | output_xtc | native_eligibility | reason | provenance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | Martini 3 CG | 5259 | 0.0% | LINCS 8/2 (top) + VS3OUT | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P4 primary, P8 sensitivity | campaign |
| B | Martini 3 CG | 67566 | 0.0% | none | RF (er=15, erf=inf) | 20 | NONWATER | SUPPORTED | P10 primary (B also P4) | campaign |
| C | Martini 3 CG | 90483 | 1.278% | none | PME (er=15) | 20 | NONWATER | UNSUPPORTED (V71.3) | Charged; historical C03 SM89 replay only | campaign |
| W8192 | Martini 3 CG | 8192 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| W16384 | Martini 3 CG | 16384 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| W32767 | Martini 3 CG | 32767 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| W32768 | Martini 3 CG | 32768 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| W32769 | Martini 3 CG | 32769 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| W65536 | Martini 3 CG | 65536 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| W131071 | Martini 3 CG | 131071 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| W131072 | Martini 3 CG | 131072 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| W131073 | Martini 3 CG | 131073 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | UNSUPPORTED | N > kMaxListAtoms (131,072) | campaign |
| W262144 | Martini 3 CG | 262144 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | UNSUPPORTED | N > kMaxListAtoms (131,072) | campaign |
| W1048576 | Martini 3 CG | 1048576 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | UNSUPPORTED | N > kMaxListAtoms (131,072) | campaign |
| W2097152 | Martini 3 CG | 2097152 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | UNSUPPORTED | N > kMaxListAtoms (131,072) | campaign |
| M | Martini 3 CG | 32768 | 0.0% | none | RF (er=15, erf=inf) | 20 | System | SUPPORTED | P10 primary (B also P4) | campaign |
| Y | Martini 3 CG | 49152 | 0.0% | none | RF (er=15, erf=inf) | 20 | Y8 | SUPPORTED | P10 primary (B also P4) | campaign |
| WAT | AMBER99SB-ILDN/TIP3P | 30000 | 100% partial | SETTLE rigid | PME (rc=0.9) | 2 | see MDP/TPR | UNSUPPORTED | All-atom + PME + SETTLE; stock control | campaign |
| RN | All-atom (external) | ~24000 | partial | see TPR dump | PME | FROM_TPR | see MDP/TPR | UNSUPPORTED | All-atom + PME; stock scaling & refusal | external_benchmark |
| MEM | All-atom (external) | ~82000 | partial | see TPR dump | PME | FROM_TPR | see MDP/TPR | UNSUPPORTED | All-atom + PME; stock scaling & refusal | external_benchmark |
| GLU | All-atom (external) | ~142000 | partial | see TPR dump | PME | FROM_TPR | see MDP/TPR | UNSUPPORTED | All-atom + PME; stock scaling & refusal | external_benchmark |
| ST | All-atom (external) | ~1060000 | partial | see TPR dump | PME | FROM_TPR | see MDP/TPR | UNSUPPORTED | All-atom + PME; stock scaling & refusal | external_benchmark |
| RIB | All-atom (external) | ~2000000 | partial | see TPR dump | PME | FROM_TPR | see MDP/TPR | UNSUPPORTED | All-atom + PME; stock scaling & refusal | external_benchmark |
| PEP | All-atom (external) | ~12000000 | partial | see TPR dump | PME | FROM_TPR | see MDP/TPR | UNSUPPORTED | All-atom + PME; stock scaling & refusal | external_benchmark |
| NV-D | External (NVIDIA blog) | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | Read-only external reference; not executed | external_reference |
| NV-A | External (NVIDIA blog) | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | Read-only external reference; not executed | external_reference |
| NV-B | External (NVIDIA blog) | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | Read-only external reference; not executed | external_reference |
| NV-W | External (NVIDIA blog) | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | Read-only external reference; not executed | external_reference |
| NV-T | External (NVIDIA blog) | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | Read-only external reference; not executed | external_reference |
| NV-C | External (NVIDIA blog) | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | CONTEXT | Read-only external reference; not executed | external_reference |
