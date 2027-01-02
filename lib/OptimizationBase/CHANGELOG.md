# Changelog

## Unreleased

- AutoEnzyme's generated in-place gradient and combined value/gradient preserve
  workspace aliases between the objective and its parameters.
- `EnzymeWorkspace` declares the writable storage of a stateful AutoEnzyme
  objective so its read-only captures can stay out of the shadow.
