# Model versions and API provenance

Model aliases, endpoints, tokenizer settings and generation options belong to reusable YAML profiles. A provider alias is not an immutable model-weight identity. Record explicit snapshot identifiers only when the provider actually supplies them.

`apt_agent.policy.APIClient` records request/response model names, response identifiers, available fingerprints, timestamps, generation settings, token usage and canonical JSON hashes. A server fingerprint is not a weight checksum. Never substitute a request date for a deployment revision.

The historical synthetic service receipt is [teacher-version-receipt-20260923.json](../resources/protocols/teacher-version-receipt-20260923.json). It documents those calls only; it does not establish the model version or effectiveness of a later experiment. Current model availability must be checked before a run.

Credentials are read from environment variables or protected server files and are not included in public run snapshots. API context capacity and tokenizer selection are configured as described in [configuration.md](configuration.md).
