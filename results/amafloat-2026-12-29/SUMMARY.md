# AmaFloat on Vulkan — RX 9070 (Dec 29, 2026)

Español: [RESUMEN.es.md](RESUMEN.es.md) · Data: [summary.json](summary.json) · Public report: [AmaFloat #48](https://github.com/AmaLS367/AmaFloat/issues/48)

AmaFloat 0.3.0 compresses BF16 weights losslessly. Both variants ran in the same AmaFloat Vulkan engine on an AMD Radeon RX 9070 16 GB (gfx1201), Ryzen 5 9600X, 48 GB RAM, PikaOS 4 and Mesa 26.3.3 (RADV). Full model revisions and commands are in summary.json.

Method: greedy decoding, batch 1, context 4096, ignoring end-of-sequence tokens. Three runs per variant, each in a fresh process, alternating order. Values are **means**; rounds 2-4 report medians and used different engines and mostly quantized models, so do not compare the speeds directly. Long prompt: [prompt.txt](prompt.txt).

| Test | BF16 | AmaFloat |
| --- | ---: | ---: |
| Qwen3-4B-Instruct-2507, 400-token prompt: prefill tok/s | 985.7 | 799.9 (−18.9%) |
| Qwen3-4B-Instruct-2507, 400-token prompt: decode tok/s | 67.87 | 70.21 (+3.5%) |
| Qwen3-4B-Instruct-2507, 400-token prompt: VRAM reported by AmaFloat | 8310 MiB | 6120 MiB (−26.4%) |
| Qwen3-4B-Instruct-2507: load time | 2.97 s | 6.93 s |
| Qwen3-8B, 400-token prompt: prefill tok/s | 41.8 | 430.7 (10.3x) |
| Qwen3-8B, 400-token prompt: decode tok/s | 37.41 | 38.93 (+4.1%) |
| Qwen3-8B, 400-token prompt: VRAM reported by AmaFloat | 16212 MiB | 11751 MiB (−27.5%) |
| Qwen3-8B: load time | 5.54 s | 12.88 s |

- **4B:** fits comfortably in both formats. Compression saved memory and made decoding slightly faster, but prompt processing and loading were slower. Logits and generated text were identical.
- **8B:** BF16 completed every run without offloading, but nearly filled the card. AmaFloat disabled batched prefill for BF16 and processed the prompt token by token. The compressed model kept batched prefill enabled, which explains the much faster prefill, and left about 4.4 GiB free.
- **Exactness:** all weights are bit-identical (398/398 tensors for 4B, 399/399 for 8B). With default settings, the 8B logits and generated text differed. With `AMAF_VK_PREFILL=0` on the compressed model, logits, generated text and a 32-token trace were identical to BF16. The difference came from the prefill path.

All recorded runs completed successfully. Engine logs are not included.

Made with help from Grok Bot.
