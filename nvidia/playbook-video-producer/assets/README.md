# Video Producer playbook assets

Follow the [Video Producer playbook](../overview.md) for prerequisites, setup,
footage preparation, Golden Gate Bridge search, reframing, and export.
This workflow requires Windows ARM64 and **128 GB unified memory**.

This `assets/` directory is the application root. Run `deploy/`, `review-tools/`,
and Python commands from here. Follow Step 3 of the playbook to register the
setup instructions in your active Hermes home; registration does not install
runtime dependencies. Existing registrations from another checkout must be
resolved explicitly before registering this bundle.

See [installation details](docs/reviewer-installation.md),
[review tools](review-tools/README.md), and the [skill catalog](skills/README.md)
for supporting reference material.

## Source

Imported from [NVIDIA/Video-Producer-Agent](https://github.com/NVIDIA/Video-Producer-Agent/tree/public-repo-cleanup),
branch `public-repo-cleanup`, commit `984e526d5f6b5dd400b1482b80a08c78c5d7d693`.
