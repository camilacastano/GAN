# Instability note

| Symptom | What you see | Where it showed up |
|---|---|---|
| **Mode collapse** | Every noise vector gives (almost) the same image | Vanilla NS, epochs 1–4 (default init) and up to epoch 8 (DCGAN init). Only 1–3 digit classes produced |
| **Mode hopping** | The single output switches from one digit to another between checkpoints | Pilot runs: the generator jumped between digit pairs (4/8 → 2/5) |
| **D overpowers G** | D loss falls toward 0 while D(real) − D(fake) and the G loss spike | DCGAN init, vanilla seed 0, around iteration 500: gap ≈ 11, G loss ≈ 4.9 |
| **Sharp discriminator** | ‖∇ₓD(x)‖ at real images is large | Peaks of 1.1–2.5 without R1, vs 0.2–0.3 with R1 |
| **Late wobble** | FD jumps up and down between epochs instead of settling | "FD jitter" from 0.14 to 0.30 |

Early in training, the discriminator learns faster than the generator. Once D can separate real from fake by a large margin, it becomes very steep around the real data. The generator then receives large gradients that all push every sample toward the one region D currently rates as "real". That is mode collapse. When D adapts, that region moves, and the generator hops to a new mode instead of covering all of them.

## The cost: over-regularization

A discriminator that is too flat also gives little information about fine detail. At γ = 10 the R1 runs improved more slowly late in training:

- Plain hinge had the best final FD in both regimes (31.8 and 55.3).
- Hinge + R1 was the worst (63.2 and 122.0). The hinge loss only passes gradient through its ±1 margin, and R1 pushes D's outputs into that flat zone.
- NS + R1 was the best balance and the fastest out of collapse, had the best recall under stress (0.869), and finished within 12% of vanilla's FD with default init.
