# basadrito-corpus

Corpus normativo oficial de la UNJBG, su indexación reproducible y el pipeline de
entrenamiento del consultor de Basadrito. Es un **repo separado** de la app a
propósito: aquí vive Python/datos/modelos, allí vive la app KMP.

## Qué cubre (issues de Linear)

| Carpeta | Issue | Responsabilidad |
|---|---|---|
| `fuentes/` | [OUT-68](https://linear.app/outofdays/issue/OUT-68/crear-repositorio-indexado-de-normativa) | Inventario oficial: URL, versión, procedencia, hash |
| `scrapers/` · `corpus/` | OUT-68 | Descarga reproducible y texto extraído |
| `index/` | OUT-68 | Índice de recuperación (artefacto que consume la app) |
| `eval/` | [OUT-87](https://linear.app/outofdays/issue/OUT-87/definir-contrato-de-fuentes-respuestas-y-latencia-del-consultor) | Casos de referencia, prueba de recuperación, benchmark del consultor |
| `train/` | Fase IA del consultor | Dataset QLoRA, entrenamiento, export GGUF |

La generación de respuestas (consultar → recuperar evidencia → responder) vive
en la app: [OUT-79](https://linear.app/outofdays/issue/OUT-79/implementar-consultor-de-normativa-universitaria).

## Reglas del corpus

1. **Procedencia siempre**: cada documento cita URL oficial, resolución que lo aprueba, fecha de versión y `fecha_consulta`. Sin eso, no entra al inventario.
2. **Los PDF crudos no se versionan** (`corpus/raw/` está ignorado); se reconstruyen con `python scrapers/descargar.py`, que verifica el SHA-256 contra el inventario.
3. **El texto extraído sí se versiona** (`corpus/texto/`): es la materia prima del índice y del dataset.
4. Un documento escaneado sin capa de texto queda `extraccion: pendiente_ocr` hasta pasarle OCR; no se indexa a ciegas.
5. Si el hash de una fuente cambia, la versión vieja se archiva y se registra la nueva: la app debe poder distinguir vigencias.

## Estado

- [x] Inventario inicial con 3 documentos vigentes (pregrado 2023, calendario 2026, admisión 2026-II)
- [x] Descarga reproducible con verificación de hash
- [ ] OCR del Reglamento de Pregrado 2023 (PDF escaneado, 32 páginas)
- [ ] Estatuto, Reglamento General, Grados y Títulos, DASA FAQ
- [ ] Índice de recuperación + prueba con conjunto conocido (OUT-68)
- [ ] Dataset sintético en español y entrenamiento QLoRA (fase IA)
