
# A conservative readout and symmetry-structured spectral surrogate for two-group diffusion eigenproblems

**Hang Li, Yun Hu, Jianxiong Shao, Rui Yang, and Xingkai Huo**

This is the CPU-verifiable companion to the fixed-grid two-group diffusion study. It does not launch any GPU operation, train a model, run a benchmark, or regenerate reference fields. It reproduces the three discrete invariants on synthetic, double-precision arrays and checks the published aggregate values against archived raw scores, timing records, and split metadata.

On Python 3.11 or newer, install the dependencies and run from the extracted folder:

    python -m pip install -r requirements.txt
    python -B verify_invariants_and_tables.py

An assertion failure is fatal. A successful run prints JSON with provenance, privacy, numerical and manuscript-value check counts. The public payload can be verified without a parent workspace. Each packaged file is hashed in package_manifest.json. For selected arrays, normalized JSON or source excerpts, both the payload hash and the original archive hash are recorded. An original digest whose bytes are absent is a locator for a separate deposit, not evidence of local possession.

## Contents and limits

- data: archived per-state scores and timing rows, reduced panel indexes, primary CSV results, and available split/lock/release manifests. The first and confirmation B2 timing tables remain distinguishable. Machine/process inventories are omitted; public monitor summaries retain the relevant aggregates and original log digests where present. Batch throughput has aggregate records only, so no individual batch quantile can be reconstructed.
- source_extracts: verbatim selected blocks from the research implementation, including the spectral layer, harmonic flux exchange, thermal slow-down projection, graph replay, Anderson rebasing, the matched RQI implementation and the preconditioned thermal Newton-Krylov method. These extracts show the implementation and do not constitute an independently installable training or GPU package.
- verify_invariants_and_tables.py: portable, synthetic CPU invariant checks and the entry point to independent raw-score reconstruction. Tests do not assert that learned fields satisfy all PDE equations or that residual convergence bounds field error.
- external_artifacts.json: archive-relative paths, byte counts, and SHA256 identifiers for large checkpoints, full snapshots and training tapes. Entries marked as not carried are not available from this package. The file is a checksum inventory, not a download endpoint or a claim that the omitted items have been deposited. End-to-end retraining and hardware timing require a separate set of artifacts and an appropriate execution environment.
- environment_spec.json distinguishes the verification environment from historical measurement hardware. Driver capability is not the same as the training framework's runtime version.

## License

Code and software documentation: [MIT](LICENSE). Research data, result tables and any figures included in this package: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [LICENSE](LICENSE) for scope and attribution. This package does not assign a DOI or grant a license for omitted artifacts.
