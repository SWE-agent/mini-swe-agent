# Amber

!!! note "Amber Environment class"

    - [Read on GitHub](https://github.com/swe-agent/mini-swe-agent/blob/main/src/minisweagent/environments/extra/amber.py)
    - Requires an [Amber](https://sandbox.agent.cloud) account

    ??? note "Full source code"

        ```python
        --8<-- "src/minisweagent/environments/extra/amber.py"
        ```

::: minisweagent.environments.extra.amber

This environment executes commands in [Amber](https://sandbox.agent.cloud) sandboxes, Firecracker microVMs, using the [amber-sandbox](https://pypi.org/project/amber-sandbox/) SDK.

## Setup

1. Install the dependencies:

   ```bash
   pip install "mini-swe-agent[amber]"
   ```

2. Make an account at [sandbox.agent.cloud/signup](https://sandbox.agent.cloud/signup) and save a card. A new account starts no sandbox before its card is saved.

3. Sign in this machine once. The installer runs `amber login --browser` and saves the key in `~/.amber/key`:

   ```bash
   curl -fsSL https://sandbox.agent.cloud/install.sh | sh
   ```

   On a machine with no browser, such as a CI runner, set an API key from the [console](https://sandbox.agent.cloud/console) instead:

   ```bash
   export AMBER_API_KEY="your-amber-api-key"
   ```

## Usage

Run mini-swe-agent like with any other environment:

```bash
mini --environment-class amber
```

Other options go under `environment` in your config, for example `-c mini.yaml -c environment.size=m`:

* `size`: `mu` (1 vCPU, 2 GiB of memory), `s` (2 vCPUs, 4 GiB), `m` (4 vCPUs, 8 GiB) or `l` (8 vCPUs, 16 GiB). The default is `mu`.
* `network`: `public` (the default) gives the sandbox outbound internet access.
* `template`: the Amber template to start from. The default is the template of `size`.
* `user`: `agent` (the default) or `owner`.
* `ttl_seconds`: the lease that the environment keeps ahead while it is open. The default is 600.

Each environment makes one sandbox. The environment deletes it at cleanup, or at the latest at the exit of the process. If the process dies first, Amber deletes the sandbox at the end of its lease.

Commands run as the user `agent`, with no root access through `sudo`. The default template is Debian 12 with `git`, `python3` and `pip3`. The output has stdout and stderr in the order that the command wrote them.

Amber starts each sandbox from one of its own templates, not from a Docker image. So this environment does not run the SWE-bench images, and `mini-extra swebench` does not support it.

{% include-markdown "../../_footer.md" %}
