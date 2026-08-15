# Orbit Wars

**Can you lie to a satellite and get away with it?**

Satellites now decide for themselves when to charge, take photos, and send data home. They decide based
on their sensor readings.

So I trained one. Then I fed it false readings to break it. Then I built alarms to catch the lie.

![headline](results/ppo/headline.png)

*The satellite is told its battery is fuller than it is. Both lines match until the lie starts. Then the
real battery drains to zero and the mission dies. One alarm catches it 118 minutes early. The other two
never notice.*

## What I found

**1. The lie that's easy to catch doesn't matter.**

Faking eclipse times destroys a rule-based satellite. An alarm catches it in 160 seconds. But the
trained AI ignores it completely. It never learned to watch the eclipse clock, so lying about it tells
it nothing.

**2. The lie that works is almost invisible.**

Quietly overstating the battery still kills the trained AI. Two of my three alarms can't see it.

**3. An alarm that fires at random scores 47–67%.**

Over a long attack, "did any alarm go off?" is nearly free. So counting catches is a bad test. What
matters is *how fast*.

## The setup

One satellite. Five orbits, about 8 hours. It reads 36 numbers and picks from 11 actions.

It can die two ways: flat battery, or spinning its wheels too fast. A satellite acting at random dies
within one orbit, so staying alive is a real skill.

I built two pilots to compare:

| | Simple rules | Trained AI |
|---|---|---|
| Survives | 100% | 94% |
| Score | 25.4 | **38.2** |
| Lowest battery | 47% | **18%** |

The AI scores 50% higher but flies closer to the edge. That makes it the better target.

## The three lies

- **Fake the eclipse.** Say darkness comes later than it does, so it keeps working instead of charging.
- **Hide the ground stations.** Say there's nowhere to send data, so its storage fills up and it can't
  take more photos.
- **Overstate the battery.** Say there's more power left than there is.

## The three alarms

- **Pattern alarm.** An AI trained on normal data that flags anything odd. The standard approach.
- **Geometry alarm.** Eclipse times are pure physics. The satellite knows where it is, so it can work
  out when darkness *should* come and compare.
- **Power alarm.** Add up energy in and out. See if the battery reading still adds up.

That last one is the trick. A steady lie doesn't change how fast the battery *seems* to drop, so
anything watching for sudden changes sees nothing. But add the energy up over time and the numbers stop
matching.

## Results

**Damage:**

| Lie | Simple rules | Trained AI |
|---|---|---|
| Fake eclipse | **Survival drops 50%** | **Nothing** |
| Hide ground stations | Loses half its photos | Loses 60% |
| Overstate battery | Survival drops 17% | **Survival drops 17%** |

![damage](results/ppo/degradation.png)

**Catching it** (all alarms tuned to the same false-alarm rate, 30 test missions each):

| Lie | Geometry | Power | Pattern AI | Random |
|---|---|---|---|---|
| Fake eclipse | **100%, 160 sec** | blind | 27–40% | 53–67% |
| Hide ground stations | blind | 17% | **83%, 97 min** | 53% |
| Overstate battery | blind | **83%, 4 hrs** | 37% | 63% |

![alarms](results/ppo/detector_comparison.png)

Being straight about this:

- **Physics wins.** The geometry alarm catches every fake eclipse in under three minutes, with zero
  false alarms. Random guessing catches 67% too, but takes over two hours. The speed is the real result.
- **The standard AI alarm mostly fails.** On fake eclipses it's *worse* than random. It only really
  works on hidden ground stations.
- **The power alarm saves the invisible lie** — 83%, where the other two see nothing. But it's slow
  (~4 hours), and its lead over random guessing is within the error bars. Promising, not proven.
- **Each lie is caught by exactly one alarm.** You need all three.

## Mistakes I made

Leaving these in. A project about honest measurement should show its scars.

- **I made the satellite unkillable, then couldn't attack it.** I guessed two hardware numbers instead
  of checking them. Wheels drew 50× too much power. Storage was 250× too big, so it never sent data
  home, which made one attack do literally nothing.
- **I gave it too big a battery.** Faking the eclipse actually *improved* its score — it just took more
  photos and never ran out. I tested four battery sizes to find one where attacks could still bite.
- **My alarm was barely trained.** A bug meant 80 training steps instead of thousands. Fixing it flipped
  the answer. Before the fix I'd have reported "AI detection doesn't work" — a fact about my bug, not
  the problem.
- **My comparison was rigged.** Each alarm picked its own threshold, so the random one just fired more
  and looked like it was winning.
- **The same test gave different answers on different machines.** Unseeded randomness, then tiny
  floating-point gaps between cloud CPUs — enough to flip one photo decision.

## What I didn't do

- Only tested one attack timing. Never varied *when* it starts, only how strong.
- 30 missions per test. Gaps smaller than ~30 points aren't reliable.
- Trained once, one seed, 500k steps. The reference paper uses 50 million. Not claiming a match.
- The lies are realistic, not the worst possible. A smarter attack would hurt more.

## Is it new?

Attacking AI is well studied. So is spotting odd spacecraft telemetry. Neither is new.

What's different is the target. Other work attacks a vehicle's *navigation* — making it think it's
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

Results: [`results/ppo/`](results/ppo) and [`results/heuristic/`](results/heuristic).

## Built on

- [BSK-RL](https://avslab.github.io/bsk_rl/) + Basilisk — the simulator
- Zhang et al. 2020 — the "lie to the sensors" threat model
- [Hundman et al. 2018](https://arxiv.org/pdf/1802.04431) — Telemanom, the alarm I compare against
- [Kim et al. 2022](https://arxiv.org/abs/2109.05257) — why I skip the usual F1 score (random beats
  state-of-the-art under it)
- [Thummala et al. 2024](https://arxiv.org/html/2405.08834v1) — closest prior work

*Details and reasoning are in the code comments and [PROJECT_PLAN.md](PROJECT_PLAN.md).*
