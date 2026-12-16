# Original Mitsuba HKTex versus lit HKS update timing

Timing only. Camera projection agreement is reported in metrics.json. This run does not establish comparable image quality.

Common setup and target generation: 21.362 s.

Training ray budget per update: 128.

| Method | Updates | Synchronized training (s) | ms/update |
|---|---:|---:|---:|
| Original Mitsuba HKTex | 405 | 225.641 | 557.138 |
| Lit HKS | 405 | 4.707 | 11.623 |

Native uses original density control. HKS uses its residual/cost policy.

| Method | Final kernels | Count-changing updates |
|---|---:|---|
| Original Mitsuba HKTex | 1285 | 308 (1000 → 1285) |
| Lit HKS | 1100 | 401 (1000 → 1100) |
