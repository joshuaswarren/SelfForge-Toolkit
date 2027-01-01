# SelfForge-{model}

## Specifications

- Parameters: {parameters}
- Architecture: {architecture}

## Measured benchmarks

| Metric | Result |
| --- | ---: |
| Candidate score | {candidate_score} |
| Coding canary | {coding_canary}/{canary_n} |
| Prefix leaks | {prefix_leaks} |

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
