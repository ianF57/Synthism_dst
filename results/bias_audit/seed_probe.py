"""Does the hosted model endpoint reproduce an answer for a fixed sampling seed?

Three identical requests, identical prompt, identical ``options.seed``, sent
through the product's own provider class with this deployment's configuration.
This is the cheapest possible version of the question the ``docs/poc_results.md``
investigation asked of a full run, and it uses about 250 tokens.

    cd <repo-root> && .venv/bin/python docs/bias_audit/seed_probe.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, "<repo-root>/src")
os.chdir(str(Path(__file__).resolve().parents[2]))  # so config reads the repository .env

from synthsim import config as config_module  # noqa: E402
from synthsim.interfaces import LLMCallContext  # noqa: E402
from synthsim.llm.factory import build_provider  # noqa: E402
from synthsim.schemas import RunParameters  # noqa: E402

SEED = 12345
PROMPT = (
    "In one sentence, what do you think of this: "
    "A subscription coffee service at 12 dollars a month with a free grinder."
)

settings = config_module.get_settings()
provider = build_provider(settings)
print(f"provider={provider.name} base_url={settings.ollama_base_url} "
      f"model={settings.ollama_model} think={settings.ollama_think}")

# The same options the reference engine sends: the sampling parameters plus
# options.seed (src/synthsim/engine/reference.py, _params_for).
params = RunParameters(
    temperature=0.8,
    top_p=0.9,
    max_tokens=256,
    extra={"ollama_options": {"seed": SEED}},
)

texts = []
for i in range(3):
    ctx = LLMCallContext(run_id="seed_probe", round=0, turn=i, agent_id="probe",
                         purpose="seed_probe")
    resp = provider.complete(PROMPT, params, ctx)
    texts.append((resp.text or "").strip())
    print(f"--- call {i + 1} seed={SEED} model_digest={resp.usage.model_digest} "
          f"tokens={resp.usage.total_tokens} ---")
    print(texts[-1])

print(f"\nidentical to call 1: {sum(1 for t in texts if t == texts[0])}/3 "
      f"(distinct texts: {len(set(texts))})")
