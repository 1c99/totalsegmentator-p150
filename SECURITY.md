# Security and safety

## Not for clinical use

totalsegmentator-p150 is research software. It is **not a medical device** and is **not for diagnosis, treatment, or any
clinical decision**. Its outputs have not been validated for clinical use. Do not use them to care for a patient.

## Reporting a security vulnerability

Report a vulnerability privately through GitHub: open the repository's **Security** tab and choose **Report a
vulnerability**. Please do not open a public issue for a vulnerability. Include the version or commit, the steps to
reproduce, and the impact you expect.

Examples: a crafted input that crashes or hangs the HTTP server, path traversal through a request field, or code
execution through a loaded file.

## Reporting a wrong or unsafe output

A wrong output is a bug, not a vulnerability. Open a public issue with the input source (a public sample only),
the backend (`tt` or `cpu_fp32`), the profile, and the output you expected. **Never attach patient data**: no
patient images, reports or identifiers.

## Supported versions

Only the latest release receives fixes.
