# Does a mask retain sensitivity on a calibration file it did not see?

For each fold, rank eligible vectors using six snippets from three files. On the two snippets from the fourth file, compute the fraction of the total squared directional-derivative score contained in each candidate mask. Each mask uses the same number of BF16 slots. Overlap counts refer to the eight-snippet mask that was actually packed.

| Model | Omitted file | Overlap | Fixed control | All normalization | Fitted on other files |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.1B | austen-persuasion | 74/76 | 0.261% | 99.655% | 99.947% |
| 0.1B | carroll-alice | 72/76 | 0.503% | 99.415% | 99.927% |
| 0.1B | chesterton-brown | 70/76 | 0.704% | 99.213% | 99.841% |
| 0.1B | bryant-stories | 74/76 | 0.233% | 99.706% | 99.946% |
| 2.9B | austen-persuasion | 187/196 | 0.164% | 99.782% | 99.967% |
| 2.9B | carroll-alice | 174/196 | 0.225% | 99.468% | 99.852% |
| 2.9B | chesterton-brown | 185/196 | 0.100% | 99.857% | 99.984% |
| 2.9B | bryant-stories | 190/196 | 0.520% | 98.711% | 99.743% |

These percentages are fractions of a **local, additive surrogate**, evaluated at the dense source checkpoint. They are not percentages of deployed loss, error removed, or downstream accuracy. The surrogate ignores interactions when matrices and multiple vectors change together. Each fold's learned allocation is evaluated on a different file from those used to rank it, but all files belong to the original calibration set. This diagnostic was added after calibration. It did not alter either frozen mask.
