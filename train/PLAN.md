# Plan — Fase IA: modelo propio del consultor

Objetivo: reemplazar el motor de reglas (`consultantReply` en la app) por
**Qwen3-1.7B fine-tuneado** que emite tool-calls sobre la data personal del
estudiante y (después) sobre la normativa indexada, corriendo 100 % local.
Decisión registrada en memoria: QLoRA SFT + GGUF Q4 + llama.cpp.

## Principios (salidos de los papers 2025-2026)

1. Catálogo de herramientas **fijo y pequeño** → el fine-tune internaliza los
   esquemas y el prompt queda corto (arXiv:2605.17774).
2. **SFT con LoRA (r=32, α=64, lr 2e-4, 2-3 épocas)**, nunca full fine-tune:
   mejor en distribución y preserva lo preentrenado (arXiv:2609.17848).
3. Modelo ≥ 1B: los <1B caen en picado multi-turno (arXiv:2511.22138).
4. Todo modelo pasa por **eval antes de entrar a la app**; sin benchmark verde
   no hay swap.

## Fases

### F0 · Catálogo + benchmark (lo primero, sin GPU)
- `train/herramientas.json`: catálogo con esquema JSON de cada herramienta:
  `promedio`, `proxima_clase`, `tareas_pendientes`, `asistencia`, `creditos`,
  `fecha_calendario` (las mismas que el motor de reglas usa hoy). Este
  catálogo es a futuro la lista de tools del MCP.
- `eval/benchmark_consultor.jsonl`: ~100 casos en español con respuesta
  esperada: 5 categorías + multi-turno (5 cadenas) + fuera-de-alcance (10, el
  modelo debe pedir aclarar o negarse). Semilla: las plantillas del motor de
  reglas y las FAQ de DASA.
- Métricas: % de herramienta correcta, % de argumentos con esquema válido,
  % multi-turno. Línea base: medir Qwen3-1.7B zero-shot sin fine-tune.
- Salida: `eval/resultados-baseline.json`.

### F1 · Dataset sintético en español
- `train/generar_dataset.py`: generación **combinatorial con plantillas** (no
  necesita LLM teacher ni API key): escenas académicas parametrizadas (cursos,
  notas, fechas, asistencia) × paráfrasis manuales (~20 por intención) →
  ~2.000 conversaciones.
- Formato: chat con respuestas que **internalizan las herramientas** — el
  asistente responde con el JSON de tool-call + el texto de respuesta final
  posterior a resultado, sin incluir el catálogo en el prompt.
- Control de calidad: validación de esquema automática de cada ejemplo +
  revisión manual del 10 %; los que fallen, se descartan.
- Salida: `train/dataset/dataset_v1.jsonl`.

### F2 · Entrenamiento QLoRA en Colab (T4 gratis, ~1 h)
- `train/entrenar_qlora.ipynb`: Qwen3-1.7B en 4-bit (bitsandbytes), LoRA r=32
  α=64 sobre todas las lineales, loss solo en turnos del asistente.
- Eval en el benchmark: comparar contra baseline. **Aceptación: ≥ 85 % tool
  correcta, ≥ 70 % multi-turno.** Si no llega: más datos de la categoría débil,
  no más épocas.
- Export: merge de LoRA → conversión a GGUF → cuantización `Q4_K_M`
  (~1.1 GB) → subir a un release del repo (o HuggingFace privado).
- Salida: `train/salidas/consultor-v1-q4_k_m.gguf` + `resultados-v1.json`.

### F3 · Runtime en la app (mismo patrón que la voz)
- Desktop primero: **llama-server como proceso local** — idéntico al patrón de
  `DesktopPiperVoice`: descarga bajo demanda con progreso, fase observable
  (`NoDescargado → Descargando → Cargando → Lista`), nada embebido en el repo.
- La app habla HTTP local (127.0.0.1) con el server de llama.cpp; streaming
  SSE real reemplaza el simulado en `ConsultantScreen` (la cola ya existe).
- Swap limpio: extraer `ConsultantEngine` (`consultar(pregunta, contexto):
  Flow<String>`) con dos impls: `MotorReglas` (actual, queda como fallback
  cuando el modelo no está descargado) y `MotorModelo` (llama-server).
- El chip "Modelo local" pasa de `NoDisponible` a ciclo real.
- Android después: llama.cpp vía JNI (llama-android de oficial) con el mismo
  GGUF; mismo contrato.

### F4 · Loop agéntico con herramientas reales
- El modelo emite `{"tool": "...", "args": {...}}` → la app ejecuta contra los
  repositorios existentes (cursos, notas, horario de Intranet/Moodle) → el
  resultado vuelve al modelo → respuesta final con tarjeta de fuente.
- Validador de esquema antes de ejecutar (nunca ejecutar JSON inválido); para
  escrituras (acciones MCP) confirmación del usuario — cuando existan.

### F5 · Voz punta a punta
- STT con whisper.cpp (mismo patrón de descarga, ~40 MB modelo tiny/base
  español); el mic de la vista Escucha deja de ser simulado.
- TTS ya está (piper). Cadena: hablas → texto → modelo → respuesta hablada.

## Riesgos y mitagación

| Riesgo | Mitigación |
|---|---|
| Multi-turno débil en 1.7B | Ventana corta + resumen incremental (patrón Hermes); benchmark manda |
| Español sintético poco natural | Paráfrasis manuales + revisión 10 % + FAQ DASA como dominio |
| 1.1 GB de GGUF en teléfonos chicos | Descarga bajo demanda; tier 0.6B Q4 (~450 MB) como opción |
| Colab inestable | Checkpoints en Drive; el notebook reanuda |

## Calendario estimado (no bloqueante)

Semana 1: F0 + F1 · Semana 2-3: F2 · Semana 3-4: F3 · Semana 4-5: F4 · Semana 5-6: F5.
