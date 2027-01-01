# SelfForge-35B

## Specifications

- Parameters: 35B
- Architecture: Mixture of experts

## Measured benchmarks

| Metric | Result |
| --- | ---: |
| Candidate score | 81.5 |
| Coding canary | 48/50 |
| Prefix leaks | 0 |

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