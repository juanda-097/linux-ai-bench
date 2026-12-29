# Privacy audit protocol (optional) / Protocolo de auditoría de privacidad (opcional)

Status: draft, not automated yet. Off by default.

## Scope / Alcance

**EN.** Only programs installed by the author on the author's own machines. Never third-party, employer or client systems. Record connection **metadata only**: never decrypt traffic, never store prompts, credentials, cookies or personal content.

**ES.** Solo programas instalados por el autor en sus propios equipos. Nunca sistemas de terceros, empleadores o clientes. Registrar **solo metadatos** de conexión: nunca descifrar tráfico ni guardar prompts, credenciales, cookies o contenido personal.

## Steps / Pasos

1. **Baseline / Línea base.** Close the program. List current connections:
   ```bash
   ss -tunap
   ```
2. **Capture / Captura.** Start a metadata capture on the active interface (needs permission; ask before using sudo):
   ```bash
   sudo tcpdump -i <interface> -n -q 'not port 22' -w audit-<program>-<phase>.pcap
   ```
   Or enable firewall logging of new outbound connections (for example `nft`/`ufw` logs) and read them with `journalctl -k`.
3. **Phases / Fases.** Repeat for: idle after start, first launch, model download or update check, and inference.
4. **Summarize / Resumir.** Extract destination IP, port, protocol, DNS name (from DNS queries), time and bytes:
   ```bash
   tcpdump -n -r audit-<program>-<phase>.pcap | head -n 50
   ss -tunap | grep <program>
   ```
5. **Classify / Clasificar.** Mark each destination as *expected* (model registry, update server, documented service), *unknown* or *unexpected*. Check the program's documentation and source code before calling anything telemetry.
6. **Clean / Limpiar.** Remove local IPs, MAC addresses, user names, hostnames and tokens. Delete raw captures after review, or keep them private.
7. **Report / Reportar.** Publish only reviewed, reproducible findings with versions, dates and commands. Give the project a chance to respond. Nothing is posted without the author's approval.

## Notes / Notas

- Encrypted traffic (HTTPS) shows destinations, not content. Do not try to break encryption.
- A connection is not proof of misuse; describe what was observed, not intentions.
