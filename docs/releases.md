# Version and release management

The integration branch is `main`. Use short-lived topic branches and review changes through pull requests. Open a maintenance branch such as `release/0.4` when a supported series needs independent fixes. Backport reviewed fixes with their origin recorded.

Version tags follow `vMAJOR.MINOR.PATCH` with optional `-rc.N`. Release candidates are GitHub pre-releases. Treat published tags as immutable. A fix goes into a new version. Rust package versions and tags must agree. C ABI negotiation has its own version and feature checks. An incompatible table needs a new ABI version.

1. Verify source origin, license, privacy, CPU tests and public measurement replay. Record scope and failures for new hardware evidence.
2. Review the release notes and update package metadata. Tag the tested main commit with an annotated version tag.
3. A tag-scoped workflow verifies the source and assembles the source archive, sanitized measurement files and SHA-256 sums. Only the release step needs repository write access.
4. Compare the public tag to the reviewed commit, clone independently, re-run the offline checks and verify downloaded assets against the manifest.

Public releases exclude SDK archives, closed device libraries, firmware, compiled vendor images, local operator guides, machines' raw traces and model weights of uncertain provenance.
