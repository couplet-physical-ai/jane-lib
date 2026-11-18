# jane-lib

The bench library in Rust: `jl-core` (typed decision points), `jl-skills`, `jl-tasks/*`, `jl-r1`, `jl-gpu`, and the
Python shim `jl-py`. Start with `README.md`; operations and the Python-side tests are in `ops/README.md`.

## CI/CD

This repo runs its CI on **Roadrunner** (Exowatt's Woodpecker + Dagger CI, `.woodpecker/`); it does not deploy from there. Check builds with `gh rr status`, `gh rr watch`, `gh rr logs`, `gh rr rerun` (install: `gh extension install Exowatt-Labs/gh-roadrunner && gh alias set rr roadrunner --clobber`) — `gh run` only sees GitHub Actions. Console: https://cicd.apps.exowatt.com.
