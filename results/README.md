# CUDA-Q results of the paper

VQE results for the 12 closed-shell molecules of the benchmark in the cc-pVDZ basis,
9 active spaces each, one PKL per molecule and backend. These are the runs reported in
the paper; all figures and tables are generated from them by the scripts in `analysis/`.

- `cpu/`: CUDA-Q `qpp-cpu` target, 20 OpenMP threads, Intel Xeon Gold 5320 (December 2026)
- `gpu/`: CUDA-Q `nvidia` target, FP64, one NVIDIA H100 NVL GPU (October 2026)

Both sets were run with the same code (commit `5320014`) and the same environment
(CUDA-Q 0.11.0, PySCF 2.6.2, OpenFermion 1.6.1, SciPy 1.16.0, NumPy 1.26.4, Python 3.11.13);
each file records these in `run_metadata`. All runs start from the CCSD amplitudes
(`theta0.source = "CCSD-sliced (corrected packer, x2 doubles)"`, `theta_scale = 1.0`)
with seed 12345.

For every active space the file stores the energies (HF, CASCI, VQE, CCSD), the initial and
optimized parameters, the energy and time of every evaluation, and the final state
(`final_state`: state vector `psi`, overlap with the exact CASCI ground state `fidelity`,
`S2`, `weight_in_N_sector`).

## Loading

```python
import pickle

with open("results/cpu/04_DEC_2026_Benzene_cc-pVDZ_qpp-cpu_COBYLA_VQE_results.pkl", "rb") as fh:
    data = pickle.load(fh)
res = data["Benzene"]
for run in res["active_space_runs"]:
    s, v = run["space"], run["vqe"]
    print(s["nele_cas"], s["norb_cas"], v["E_total"], run["casci"]["E_casci_total"],
          run["final_state"]["fidelity"])
```