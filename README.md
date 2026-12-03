# FractalTransUNet

[![ci](https://github.com/victormedinaa/FractalTransUNet/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/FractalTransUNet/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A controlled study of whether a FractalNet-style multi-path encoder block helps a CNN-ViT U-Net at matched parameters and FLOPs.

## Status

The repository is being rebuilt around that question. The original code was a residual U-Net with attention gates and one self-attention block. It had no fractal component, so the earlier README claims about a fractal encoder were wrong and are removed.

| Item | State |
|---|---|
| Fractal encoder block | not implemented (planned) |
| U-Net and TransUNet-style baselines | not implemented (planned) |
| Kvasir-SEG data pipeline and fixed splits | not implemented (planned) |
| Dice, IoU, HD95, paired bootstrap | not implemented (planned) |
| Headline result (Dice, fractal minus TransUNet-style) | pending |

What exists today is the foundation: a `src/` package, a size-safe attention residual U-Net that returns logits, a Dice plus cross-entropy loss, a deterministic synthetic shapes dataset, a seeded training loop that writes its config and a run manifest, and CI.

## Quickstart

```bash
uv sync
uv run fractal-train --config configs/smoke.yaml
uv run pytest
```

The smoke run trains for three epochs on synthetic shapes on CPU in a few seconds and writes `config.yaml`, `manifest.json` and `last.pt` to `results/smoke/`. The validation Dice it logs is a pipeline check, not a result.

## Planned design

- Three models in one codebase and one training loop: U-Net, TransUNet-style (CNN encoder plus ViT bottleneck), and the same with a fractal encoder block (join by mean, local and global drop-path).
- Width multipliers to match parameters within 5 %, FLOPs reported with `torch.utils.flop_counter.FlopCounterMode`.
- Kvasir-SEG, three or more seeds, paired bootstrap 95 % confidence intervals on per-image Dice differences, and effect sizes. A null result is a result.
- ONNX export with a parity test and a CPU latency table.

## Limitations

- No pretrained weights are planned; all models train from scratch.
- No comparison with nnU-Net is planned. Nothing here implies superiority over it.
- The fractal idea in segmentation is not claimed to be new; one limited search found no prior use, which is not proof.

## References

- Larsson, Maire, Shakhnarovich (2016). FractalNet: Ultra-deep neural networks without residuals. arXiv:1605.07648.
- Chen et al. (2021). TransUNet: Transformers make strong encoders for medical image segmentation. arXiv:2102.04306.
- Ronneberger, Fischer, Brox (2015). U-Net: Convolutional networks for biomedical image segmentation. arXiv:1505.04597.
- Oktay et al. (2018). Attention U-Net: Learning where to look for the pancreas. arXiv:1804.03999.
- Jha et al. (2020). Kvasir-SEG: A segmented polyp dataset. arXiv:1911.07069.

## Citation

See `CITATION.cff`.

## License

MIT, 2024-2026, Victor Medina.
