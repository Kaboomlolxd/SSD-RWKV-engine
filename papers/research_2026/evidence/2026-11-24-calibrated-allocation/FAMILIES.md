# Concentration of the local sensitivity measure

Every eligible BF16 vector is included; column shares use the sum of the archived mean squared directional derivatives on all eight calibration snippets as denominator. Selections count vectors chosen / available. This is a descriptive breakdown of the frozen rule, not an end-to-end attribution of loss.

| Parameter family | 0.1B selected | 0.1B share | 2.9B selected | 2.9B share |
| --- | ---: | ---: | ---: | ---: |
| att.a0 | 0/12 | 0.0038% | 0/32 | 0.0009% |
| att.k_a | 10/12 | 0.2444% | 27/32 | 0.1391% |
| att.k_k | 4/12 | 0.0890% | 24/32 | 0.0309% |
| att.ln_x.bias | 12/12 | 90.0184% | 32/32 | 2.0714% |
| att.ln_x.weight | 12/12 | 1.4969% | 32/32 | 1.7130% |
| att.v0 | 0/12 | 0.0053% | 0/32 | 0.0015% |
| att.w0 | 0/12 | 0.0044% | 5/32 | 0.0291% |
| att.x_a | 0/12 | 0.0016% | 0/32 | 0.0003% |
| att.x_g | 1/12 | 0.0024% | 1/32 | 0.0006% |
| att.x_k | 1/12 | 0.0254% | 0/32 | 0.0008% |
| att.x_r | 1/12 | 0.0098% | 0/32 | 0.0005% |
| att.x_v | 1/12 | 0.0375% | 1/32 | 0.0013% |
| att.x_w | 0/12 | 0.0005% | 0/32 | 0.0001% |
| ffn.x_k | 7/12 | 0.0481% | 15/32 | 0.0116% |
| ln0.bias | 1/1 | 6.1754% | 1/1 | 87.9031% |
| ln0.weight | 1/1 | 0.1156% | 1/1 | 7.9495% |
| ln1.bias | 8/12 | 0.2718% | 17/32 | 0.0486% |
| ln1.weight | 4/12 | 1.2597% | 6/32 | 0.0476% |
| ln2.bias | 10/12 | 0.1085% | 27/32 | 0.0329% |
| ln2.weight | 2/12 | 0.0780% | 5/32 | 0.0094% |
| ln_out.bias | 1/1 | 0.0034% | 1/1 | 0.0044% |
| ln_out.weight | 0/1 | 0.0000% | 1/1 | 0.0036% |

The two input-normalization vectors (ln0 weight and bias) account for 6.29% at 0.1B but 95.85% at 2.9B. Conversely, the family of attention-normalization biases accounts for 90.02% at 0.1B but 2.07% at 2.9B. Both masks select all of those biases. Selection frequency and share of the local score measure different things.
