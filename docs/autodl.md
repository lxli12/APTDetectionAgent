# Server deployment

The maintained source checkout is `/root/APTDetectionAgent`. Runtime environments, datasets and experiment outputs use configured data-disk paths. Source changes are reviewed and tested locally, pushed to the selected Git revision, then pulled on the server while no active process uses the changed source.

Inspect existing environments before installing dependencies. Real runs require compatible GPU libraries, sufficient container memory (not host-wide memory), available disk space and a ready database. Installation and layout tools are documented in [ops/autodl/README.md](../ops/autodl/README.md).

Use `scripts/*.sh` for reusable experiment entry points. Run long experiments in a background session such as tmux. Resume only after inspecting run status and exit codes; successful process exit alone does not imply a complete stream or completed evaluation.

Tool and policy processes run under separate non-root identities. The tool process reads public graph data and detector artifacts; only the evaluator reads GT. API credentials are injected into the authorized policy process by the launcher, not committed or included in tool configuration.

`ops/autodl/shutdown_after_agent.py` defaults to a readiness check. `--execute` is used only when shutdown has been authorized; completion requires a fully exhausted stream and successful independent evaluation. Budget termination is not completion.
