# campaign_sanity

Misma secuencia que `campaign`: preflight, train, validación. Receta de la campaña binaria con filtro sanity.

- Celdas: `bin_full_s0` (sin filtro), `bin_full_s1` (con filtro, features de hoy) y `bin_full_s1_v2` (con filtro y máscara por articulación, 48 números por frame, calculada del mismo npy).
- Mismo corte 80/10/10 por clip, estratificado por categoría y por pase/fallo.
- Modelos 49, 53, 11 y el ST-GCN 31 (solo en v1: el grafo del catálogo espera 4 números por articulación). Tres semillas. Aumento online en train (espejo, giro, escala, desplazamiento, ruido; sin cambiar la velocidad). Val y test sin aumento.
- 33 entrenamientos, dos a la vez. 40 épocas, paciencia 8. El checkpoint se elige por el falso positivo de validación al 80 % de recall.
- La validación de buffers (96 frames, stride 48, umbral fijado en validación) la escribe `replay_eval.py`.

```bash
cd experiments/training/campaign_sanity
./run_campaign.sh new-run
./run_campaign.sh preflight --data-root /ruta/data_result
./run_campaign.sh train
./run_campaign.sh eval
```

El preflight vuelve a leer cada `poses_full.npy` crudo (NaN intactos) y guarda `artifacts/runs/<RUN_ID>/sanity_split_v1.json`. Si el recuento no coincide con el del 3 de diciembre (19 717 pases / 4 020 fallos), avisa y sigue con los clips que el entrenamiento puede cargar.
