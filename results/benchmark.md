| Policy | Success (ID) | 95 % CI | Success (OOD) | 95 % CI | Box off table (ID / OOD) | Final dist. median, cm (ID / OOD) | Time to success, s (ID) | Push efficiency (ID) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Scripted expert | 100.0 % | 99–100 % | 100.0 % | 99–100 % | 0.0 / 0.0 % | 2.8 / 2.9 | 1.77 | 0.91 |
| BC | 97.8 % | 96–99 % | 65.8 % | 62–70 % | 0.0 / 0.0 % | 2.8 / 2.9 | 2.04 | 0.85 |
| DAgger | 100.0 % | 99–100 % | 81.4 % | 78–85 % | 0.0 / 0.0 % | 2.9 / 3.0 | 1.87 | 0.88 |
| PPO | 99.6 % | 99–100 % | 97.6 % | 96–99 % | 0.0 / 0.0 % | 2.7 / 2.7 | 1.83 | 0.84 |
| SAC + HER | 99.2 % | 98–100 % | 76.4 % | 72–80 % | 0.0 / 0.0 % | 2.5 / 2.7 | 1.43 | 0.84 |
| Random | 0.0 % | 0–1 % | 0.0 % | 0–1 % | 0.0 / 0.0 % | 14.6 / 25.5 | nan | nan |

500 test seeds per split, identical for every policy.

**Decomposing the OOD shift** (success rate):

| Policy | ID | Heavier + grippier box only | Longer pushes only | Both (OOD) |
|---|---:|---:|---:|---:|
| Scripted expert | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| BC | 97.8 % | 88.2 % | 85.0 % | 65.8 % |
| DAgger | 100.0 % | 94.0 % | 92.2 % | 81.4 % |
| PPO | 99.6 % | 99.8 % | 98.2 % | 97.6 % |
| SAC + HER | 99.2 % | 99.4 % | 79.0 % | 76.4 % |

**Observation noise** (ID seeds, success rate):

| Policy | σ = 0 | σ = 5 mm | σ = 10 mm | σ = 20 mm |
|---|---:|---:|---:|---:|
| Scripted expert | 100.0 % | 100.0 % | 98.5 % | 2.0 % |
| BC | 97.8 % | 96.5 % | 96.5 % | 71.5 % |
| DAgger | 100.0 % | 100.0 % | 100.0 % | 93.0 % |
| PPO | 99.6 % | 99.0 % | 99.0 % | 89.0 % |
| SAC + HER | 99.2 % | 99.5 % | 100.0 % | 87.0 % |
