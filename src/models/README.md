# src/models — Architectures & Adapters

- `factory.py`: build models from config (resnet18, bert‑base, rnn).
- `adapters.py`: LoRA, input‑side adapters, and other PEFT modules.
- Layer utilities (freezing/unfreezing, BN control).

**Do:** keep definitions modular.  
**Don’t:** put training loops here.
