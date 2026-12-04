# AGENTS.md

- Build/test: `cargo test -p instantjpdict` (ncnn setup is in `README.md`);
  pipeline conformance: `cargo test -p jpdict-core conformance`.
- A pipeline behavior fix adds a conformance case under `tests/conformance/`;
  the corpus is the executable spec. `tools/check_agent_text.py` checks the
  corpus envelope and the docs.
- Known baseline failure: `recognition-01-tategaki-fonts` line `i=1` expects
  `た的めしがき` and gets `ためしがき`. It is a real recognition gap, not a
  pin to move.
