# BlinkVM

!!! note "BlinkVM Environment class"

    - [Read on GitHub](https://github.com/swe-agent/mini-swe-agent/blob/main/src/minisweagent/environments/extra/blinkvm.py)
    - Requires a [BlinkVM](https://blinkvm.dev) API key

    ??? note "Full source code"

        ```python
        --8<-- "src/minisweagent/environments/extra/blinkvm.py"
        ```

::: minisweagent.environments.extra.blinkvm

This environment executes commands in [BlinkVM](https://blinkvm.dev) sandboxes, Linux microVMs, using the [blinkvm](https://pypi.org/project/blinkvm/) SDK.

The first time an image is used, the environment builds a BlinkVM template from it (`FROM <image>`).
Later runs find the template by name and start from it, so each image is built once.
No local Docker daemon is needed.

## Setup

1. Install the dependencies:
   ```bash
   pip install "mini-swe-agent[blinkvm]"
   ```

2. Set your API key:
   ```bash
   export BLINK_SANDBOX_API_KEY="your-blinkvm-api-key"
   ```

## Usage

Run SWE-bench with BlinkVM sandboxes:
```bash
mini-extra swebench \
    --subset verified \
    --split test \
    --workers 8 \
    --environment-class blinkvm
```

It can be specified both through the CLI parameter or by setting `environment_class` to `blinkvm` in your swebench.yaml config.
Other options go under `environment`, for example `-c environment.cpu_count=4 -c environment.memory_mb=8192`:

* `cpu_count` and `memory_mb`: the vCPUs and memory of the sandboxes. They are set when the template is built (default: 2 vCPUs, 4096 MiB).
* `template`: start from an existing BlinkVM template instead of building one from `image`.
* `user`: the user that runs the commands (default: `root`, as in the SWE-bench images).
* `sandbox_timeout`: seconds after which BlinkVM deletes the sandbox, in case the process dies before `cleanup` (default: 7200).
* `build_timeout`: seconds to wait for a template build (default: 1800).

{% include-markdown "../../_footer.md" %}
