# Numerical differences between the Windows and Fedora native builds

The earlier 0.1B BF16 plan comparison matched generated tokens across
Windows and Fedora WSL2 while producing different numerical hashes. This
follow-up repeated the three frozen prompts using the archived v5 source,
original pack and plan, and each platform's original native binary. Both
new runs reproduce the earlier tokens and numerical hashes exactly on
their own platform. Both environments run on the same physical CPU.

| Final output | Maximum absolute difference, by prompt | Relative L2 difference, by prompt |
| --- | --- | --- |
| 65,536 logits | 0.00910–0.01487 | 0.000116–0.000186 |
| 608,256 state values | 0.00727–0.00976 | 0.000395–0.000411 |

All 12 generated tokens and the three final logit argmax IDs match across
platforms. The metrics compare Fedora with Windows as the relative-norm
reference. The `.f32` files store little-endian final arrays without weights.
The two builds can differ in compiler, numerical libraries and operating
system. The run does not isolate any one cause, validate a general numerical
tolerance, or estimate divergence for other prompts or longer sequences.

To reanalyze, copy the protocol, `windows` and `fedora` subdirectories into
a new evidence directory, then run `native_portability_magnitude.py audit
--out <copied-directory>` with NumPy. The auditor verifies raw array hashes
and historical output signatures, then writes a new `review-audit.json`.
