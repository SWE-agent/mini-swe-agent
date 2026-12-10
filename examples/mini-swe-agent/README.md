# mini-SWE-agent: read the route's own facts into the model registry

- Upstream: `SWE-agent/mini-swe-agent`, model registry per
  https://mini-swe-agent.com/latest/reference/models/litellm
  (`LitellmModelConfig.litellm_model_registry` is loaded via
  `litellm.utils.register_model` for cost/metadata of non-registry models).
- Deliverables: `client/check.ts` (reference client, bun/node, no dependencies)
  and `server/` (a listing item whose `describedby` carries a model-layer
  facts document inline, contract H4 — the spec repo's OpenAI example listing
  reused as the fixture).
- Integration point: building the registry entry for a served model — facts
  limits (`limit.context`/`limit.output`) map onto the registry's
  max-input/max-output fields, under explicit config overrides (contract C4).
- Behavior: decode `describedby` data, verify size and sha256 over the exact
  bytes, read limits type-checked; any failure is a warning and behavior is
  unchanged (C1-C5).
- Verification: `bun client/check.ts server/listing.json gpt-6.1-sol` prints
  `{"model":"gpt-6.1-sol","layer":"model","context":1050000,"output":128000}`
  with digest and size verified. Not wired into a mini-SWE-agent checkout;
  the checker is the contract logic the registry path would call.
