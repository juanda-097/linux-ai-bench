# AmaFloat con Vulkan — RX 9070 (29 dic 2026)

English: [SUMMARY.md](SUMMARY.md) · Datos: [summary.json](summary.json) · Reporte público: [AmaFloat #48](https://github.com/AmaLS367/AmaFloat/issues/48)

AmaFloat 0.3.0 comprime pesos BF16 sin pérdida. Las dos variantes usaron el mismo motor Vulkan de AmaFloat en una AMD Radeon RX 9070 de 16 GB (gfx1201), con Ryzen 5 9600X, 48 GB de RAM, PikaOS 4 y Mesa 26.3.3 (RADV). Las revisiones completas de los modelos y los comandos están en summary.json.

Método: decodificación greedy, lote de 1, contexto de 4096, ignorando los tokens de fin de secuencia. Tres ejecuciones por variante, cada una en un proceso nuevo y alternando el orden. Los valores son **promedios**; las rondas 2 a 4 muestran medianas y usaron otros motores y sobre todo modelos cuantizados, así que no se deben comparar directamente las velocidades. Prompt largo: [prompt.txt](prompt.txt).

| Prueba | BF16 | AmaFloat |
| --- | ---: | ---: |
| Qwen3-4B-Instruct-2507, prompt de 400 tokens: prefill tok/s | 985,7 | 799,9 (−18,9 %) |
| Qwen3-4B-Instruct-2507, prompt de 400 tokens: decodificación tok/s | 67,87 | 70,21 (+3,5 %) |
| Qwen3-4B-Instruct-2507, prompt de 400 tokens: VRAM según AmaFloat | 8310 MiB | 6120 MiB (−26,4 %) |
| Qwen3-4B-Instruct-2507: carga | 2,97 s | 6,93 s |
| Qwen3-8B, prompt de 400 tokens: prefill tok/s | 41,8 | 430,7 (10,3 veces) |
| Qwen3-8B, prompt de 400 tokens: decodificación tok/s | 37,41 | 38,93 (+4,1 %) |
| Qwen3-8B, prompt de 400 tokens: VRAM según AmaFloat | 16212 MiB | 11751 MiB (−27,5 %) |
| Qwen3-8B: carga | 5,54 s | 12,88 s |

- **4B:** cabe sin problema en los dos formatos. La compresión ahorró memoria y aceleró un poco la decodificación, pero leer el prompt y cargar el modelo tardó más. Los logits y el texto generado fueron idénticos.
- **8B:** BF16 completó todas las ejecuciones sin descargar partes del modelo a la RAM, pero casi llenó la tarjeta. Con BF16, AmaFloat desactivó el prefill por lotes y procesó el prompt token por token. El modelo comprimido mantuvo el prefill por lotes, lo que explica que leyera el prompt mucho más rápido, y dejó unos 4,4 GiB libres.
- **Exactitud:** todos los pesos son idénticos bit a bit (398/398 tensores en 4B, 399/399 en 8B). Con la configuración predeterminada, los logits y el texto generado del 8B fueron diferentes. Con `AMAF_VK_PREFILL=0` en el modelo comprimido, los logits, el texto generado y una traza de 32 tokens fueron idénticos a BF16. La diferencia se debió a la forma de procesar el prompt.

Todas las ejecuciones registradas terminaron correctamente. No se incluyen los registros del motor.

Hecho con ayuda de Grok Bot.
