# SelfForge Gen-8.3 model cards

Scaffold for the three Gen-8.3 Hugging Face model cards. Card structure comes
from the fixed template (`selfforge/model_card.py`: `TEMPLATE`,
`CARD_HEADINGS`; `selfforge.rsi.render_card` renders through it): the
promotion gate (`scripts/gen83_compare_and_promote.py`) decides per family,
then `scripts/release_tag.py` renders and publishes each card from its
validated receipt (docs/g43-hf-release-tag.md). This file stays a template
until receipts land, and every unknown value is a `{{placeholder}}`.

| Gate family | Release model | Architecture | Parameters |
|---|---|---|---|
| 35B-A3B | 35B | Mixture of experts | 35B |
| 30B-Dense | 30B-Dense | Dense | 30B |
| 12B-Dense | 12B-Dense | Dense | 12B |

The flagship's default Hugging Face repository is `joshuaswarren/SelfForge-35B`
(`scripts/promote_flagship.DEFAULT_FLAGSHIP_REPO`); the destination for each
card gets recorded per family at population time.

## How population works

- A family is populated after its Gen-8.3 receipt clears the promotion gate:
  zero contaminated rows, General-5 at 5/5, Coding canary at 48/50 or above,
  and both paired OptBench suites at zero solve-count regression against
  Gen-8.2 (`scripts/gen83_compare_and_promote.py` policy).
- Placeholder names match their receipt fields: `{{candidate_score}}` fills
  from `candidate_score`, `{{canary_passed}}` from `coding_canary` (scored
  against 50), `{{prefix_leaks}}` from `prefix_leaks`.
- Each family section below mirrors the card `render_card` emits, so a
  populated section matches the published card byte for byte. The flagship
  section carries the gate family name (35B-A3B); the release path renders
  the same card under the model name 35B (`rsi.MODELS`).
- Every populated section must pass `rsi.card_problems`: the wording stays
  measurements and commands.

## Verification

`tests/test_gen83_model_card_scaffold.py` keeps this scaffold in sync with the
renderer; run `python3 -m pytest tests/test_gen83_model_card_scaffold.py -q`.

# SelfForge-35B-A3B

## Specifications

- Parameters: 35B
- Architecture: Mixture of experts

## Measured benchmarks

| Metric | Result |
| --- | ---: |
| Candidate score | {{candidate_score}} |
| Coding canary | {{canary_passed}}/50 |
| Prefix leaks | {{prefix_leaks}} |

## Usage

PEFT

```python
from peft import AutoPeftModelForCausalLM

model = AutoPeftModelForCausalLM.from_pretrained("./adapter")
```

MLX-LM

```sh
mlx_lm.generate --model ./mlx --prompt "Write a Python factorial function."
```

GGUF

```sh
llama-cli -m ./model.gguf -p "Write a Python factorial function."
```

# SelfForge-30B-Dense

## Specifications

- Parameters: 30B
- Architecture: Dense

## Measured benchmarks

| Metric | Result |
| --- | ---: |
| Candidate score | {{candidate_score}} |
| Coding canary | {{canary_passed}}/50 |
| Prefix leaks | {{prefix_leaks}} |

## Usage

PEFT

```python
from peft import AutoPeftModelForCausalLM

model = AutoPeftModelForCausalLM.from_pretrained("./adapter")
```

MLX-LM

```sh
mlx_lm.generate --model ./mlx --prompt "Write a Python factorial function."
```

GGUF

```sh
llama-cli -m ./model.gguf -p "Write a Python factorial function."
```

# SelfForge-12B-Dense

## Specifications

- Parameters: 12B
- Architecture: Dense

## Measured benchmarks

| Metric | Result |
| --- | ---: |
| Candidate score | {{candidate_score}} |
| Coding canary | {{canary_passed}}/50 |
| Prefix leaks | {{prefix_leaks}} |

## Usage

PEFT

```python
from peft import AutoPeftModelForCausalLM

model = AutoPeftModelForCausalLM.from_pretrained("./adapter")
```

MLX-LM

```sh
mlx_lm.generate --model ./mlx --prompt "Write a Python factorial function."
```

GGUF

```sh
llama-cli -m ./model.gguf -p "Write a Python factorial function."
```
