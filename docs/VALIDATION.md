# TotalSegmentator on Tenstorrent p150a: validation

**Accuracy validation in progress: the p150a outputs are being compared against fp32 reference outputs, using pass criteria fixed before measurement. Results will be published in v0.2.**

Release v0.1 ships the code, the fp32 CPU reference backend, the HTTP server and the speed measurements of the WAVEFIVE test PC.
The accuracy gates, the reference outputs they are checked against and the results are not part of this release. They ship together in v0.2.
Host tests that need those files are reported as skipped, with the missing path in the reason.
