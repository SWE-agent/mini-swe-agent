# Wisp

!!! note "Wisp Environment class"

    - [Read on GitHub](https://github.com/swe-agent/mini-swe-agent/blob/main/src/minisweagent/environments/extra/wisp.py)
    - Requires Linux and Python 3.11+

    ??? note "Full source code"

        ```python
        --8<-- "src/minisweagent/environments/extra/wisp.py"
        ```

::: minisweagent.environments.extra.wisp

## Setup

1. Install the dependencies:
   ```bash
   pip install "mini-swe-agent[wisp]"
   ```

2. Install [skopeo](https://github.com/containers/skopeo/blob/main/install.md), which downloads the images.

3. Install the `wisp` binary (0.4.1 or newer) and put it on your `PATH`:
   ```bash
   python -c "import wisp_sandbox; print(wisp_sandbox.install('v0.4.1', '$HOME/.local/bin'))"
   ```

4. Check that your machine supports it. Every failed check comes with its fix:
   ```bash
   wisp doctor
   ```

## Usage

```bash
mini-extra swebench \
    --subset verified \
    --split test \
    --workers 4 \
    --environment-class wisp
```

## Differences from Docker

- There is no network access by default. Set `network_allow` to a list of hosts, e.g., `["pypi.org", "files.pythonhosted.org"]`,
  to reach them through a proxy. Programs must support the `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` environment variables.
  Without it, `pip install` fails whenever it has to download something, including build dependencies for `pip install -e .`.
- Files written in the sandbox are kept in memory and count towards both `disk` and `memory`.
- Exceeding `memory` ends the whole sandbox, not just the command.
- Background processes are stopped when the command that started them returns.
- Output is limited to 1 MiB per command. The rest is dropped with a notice, and a submission that reaches the limit is not accepted.
- Commands share one CPU core by default. Raise `cpu_percent` to use more, e.g., `400` for four cores.
- `cwd` must already exist in the image. It is not created.
- The image must match the architecture of your machine. The official SWE-bench images are x86-64 only.

{% include-markdown "../../_footer.md" %}
