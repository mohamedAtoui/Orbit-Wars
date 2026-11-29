# Orbit Wars

**Can you lie to a satellite, and can anyone tell?**

Satellites now decide for themselves when to charge, take photos, and send data home. They decide from
their sensor readings. So I trained one, fed it false readings to break it, then built alarms to catch
the lie.

![summary](results/ppo/summary.png)

## The finding

**Every lie that hurts can be caught. But each one needs a different alarm.**

No single alarm catches more than one attack. Miss one, and that attack is invisible.

Two things surprised me:

**The easiest lie to catch is the one that doesn't matter.** Faking eclipse times wrecks a rule-based
satellite — it loses half its missions. The trained AI shrugs it off completely. It never learned to
watch the eclipse clock, so lying about it tells the AI nothing.

**An alarm that fires at random scores 40–53%.** Over a long attack, "did any alarm go off?" is nearly
free. So counting catches is a weak test. Speed is what matters — the geometry alarm wins not because
it catches more, but because it catches in 3 minutes instead of 3 hours.

## The satellite

One imaging satellite. Five orbits, about 8 hours. It reads 36 numbers and picks from 11 actions. It
can die two ways: flat battery, or spinning its wheels too fast. A satellite acting at random dies
within one orbit, so staying alive is a real skill.

I built two pilots (30 missions each):

| | Hand-written rules | Trained AI |
|---|---|---|
| Survives | 77% | **97%** |
| Score | 21.3 | **38.5** |

The AI is better at everything — it survives more *and* scores 81% higher. That makes it the honest
thing to attack. Beating up a weak pilot would prove nothing.

## The three lies

- **Fake the eclipse** — say darkness comes later than it does, so it works instead of charging.
- **Hide the ground stations** — say there's nowhere to send data, so storage fills and it stops taking
  photos.
- **Overstate the battery** — say there's more power left than there is.

Each is dialled from harmless to severe. I report each attack at the strength where it actually does
damage, and I test the alarms at that same strength.

## The three alarms

- **Geometry alarm.** Eclipse times are pure physics. The satellite knows where it is, so it works out
  when darkness *should* come and compares.
- **Pattern alarm.** An AI trained on normal data that flags anything odd. The standard approach.
- **Power alarm.** Add up energy in and out. Check the battery reading still adds up.

That last one is the trick. A steady lie doesn't change how fast the battery *seems* to drain, so
anything watching for sudden changes sees nothing. But add the energy up over time and the numbers
stop matching.

## Damage

Every result is measured against a clean run on the same random seeds.

| Lie | Hand-written rules | Trained AI |
|---|---|---|
| Fake eclipse | **Loses half its missions** | Nothing |
| Hide ground stations | Loses half its photos | **Loses 59% of photos** |
| Overstate battery | 17% of missions fail | **17% of missions fail** |

![damage](results/ppo/degradation.png)

## Catching it

All alarms are held to the same false-alarm rate, so none can cheat by firing more often. 30 missions
each.

| Lie | Best alarm | Catches | How fast | Random guessing |
|---|---|---|---|---|
| Fake eclipse | Geometry | 100% | **3 min** | 53% |
| Hide ground stations | Pattern AI | 97% | 34 min | 53% |
| Overstate battery | Power | 93% | 3.0 hr | 40% |

![alarms](results/ppo/detector_comparison.png)

Being straight about it:

- All three beat random guessing by a clear margin (confidence intervals don't overlap).
- The pattern alarm — the standard approach — only works on one of the three. On fake eclipses it's
  *worse* than random. On its own it isn't a defence.
- The power alarm is slow. Three hours into an eight-hour mission is a real catch, but not a
  comfortable one.

## Mistakes I made

Leaving these in. A project about honest measurement should show its scars.

- **I compared two different satellites.** The pilot table above used to say the rules survive 100% and
  the AI 94%. Those rule numbers were measured before I shrank the battery, the AI's after. Re-measured
  properly, it's 77% vs 97% — the opposite conclusion.
- **I tested the alarms where the attack does no damage.** Damage was measured at one strength,
  detection at a weaker one. So "the damaging attack is invisible" was comparing two different attacks.
  Fixed, and the real answer is the opposite: it's catchable 93% of the time.
- **I made the satellite unkillable, then couldn't attack it.** Two hardware numbers I guessed instead
  of checking. Wheels drew 50× too much power. Storage was 250× too big, so it never sent data home —
  which made one attack do literally nothing.
- **I gave it too big a battery.** Faking the eclipse actually *improved* its score. It just took more
  photos and never ran out.
- **My alarm was barely trained.** A bug meant 80 training steps instead of thousands.
- **My comparison was rigged.** Each alarm picked its own threshold, so the random one just fired more
  and looked like it was winning.
- **The same test gave different answers on different machines.** Unseeded randomness, then tiny
  floating-point gaps between cloud CPUs — enough to flip one photo decision.

## What I didn't do

- Only tested one attack timing. Never varied *when* it starts, only how strong.
- 30 missions per test. Small gaps aren't reliable.
- Trained once, one seed, 500k steps. The reference paper uses 50 million. Not claiming a match.
- The lies are realistic, not the worst possible. A smarter attack would hurt more.

## Is it new?

Attacking AI is well studied. So is spotting odd spacecraft telemetry. Neither is new.

What's different is the target. Other work attacks a satellite's *navigation* — making it think it's
somewhere else. This attacks the *planner* — the part deciding what to do next.

The closest work ([Thummala et al. 2024](https://arxiv.org/html/2405.08834v1)) lists threats to
spacecraft AI and suggests alarms as a fix, but never builds one. This builds it and measures it.

## Running it

```bash
modal run modal_app.py --what test
```

| Command | Does |
|---|---|
| `--what smoke` | Check everything works |
| `::train` | Train the AI |
| `::attack_grid` | Run the attacks |
| `::detector_run` | Run the alarms |
| `::figures` | Rebuild the charts |

Add `--policy heuristic` to test the rule-based pilot instead.

Every number above comes from [`results/ppo/`](results/ppo) and
[`results/heuristic/`](results/heuristic).

## Built on

- [BSK-RL](https://avslab.github.io/bsk_rl/) + Basilisk — the simulator
- Zhang et al. 2020 — the "lie to the sensors" threat model
- [Hundman et al. 2018](https://arxiv.org/pdf/1802.04431) — Telemanom, the pattern alarm I compare against
- [Kim et al. 2022](https://arxiv.org/abs/2109.05257) — why I skip the usual F1 score (random beats
  state-of-the-art under it)
- [Thummala et al. 2024](https://arxiv.org/html/2405.08834v1) — closest prior work
