# Orbit Wars

**Can you lie to a satellite's autopilot, and can anyone tell?**

I trained a satellite to run its own missions, then fed it false sensor readings to see if I could
break it. Then I built detectors to catch the lie before the satellite died.

![headline](results/ppo/headline.png)

*The trained satellite, being told its battery is 70% fuller than it really is. Both lines match until
the lie starts. After that the real battery drains to zero and the mission ends. One detector spots it
118 minutes before that happens. The other two never notice at all.*

## The short version

Modern Earth-observation satellites decide for themselves when to charge, when to take pictures, and
when to send data home. They make those calls based on a stream of readings: battery level, storage
space, when the next eclipse hits, when a ground station comes into view.

So what if you corrupt that stream? The satellite doesn't crash. It keeps making decisions, confidently,
on bad information.

I found three things, and the interesting one wasn't what I expected:

1. **The easiest attack to spot is the one that doesn't matter.** Faking eclipse times wrecks a
   rule-based controller, and a detector catches it in 160 seconds. But the *trained* AI shrugs it off
   completely.
2. **The attack that actually works is nearly invisible.** Quietly overstating the battery level still
   kills the trained satellite, and two of my three detectors can't see it at all.
3. **A detector that fires at random scores 47–67%.** That sounds impossible until you realise that
   over a multi-hour attack, "did any alarm go off?" is almost free. It means detection rate is a bad
   way to judge these systems. Speed is what matters.

## What I built

**The satellite.** A single imaging satellite flying five orbits (about 8 hours), simulated with
[BSK-RL](https://avslab.github.io/bsk_rl/) on top of NASA-grade orbital physics. It sees 36 numbers
(battery, storage, wheel speeds, eclipse timing, upcoming photo targets, ground station windows) and
picks from 11 actions (charge, dump momentum, downlink, or photograph one of 8 targets).

It can die two ways: run the battery flat, or spin its reaction wheels past their limit. Both happen
for real. A satellite acting randomly dies of a dead battery within one orbit, so staying alive is a
skill it has to learn.

**The pilots.** Two of them, so I could compare:

| | Hand-written rules | Trained AI (PPO) |
|---|---|---|
| Survives the mission | 100% | 94% |
| Photos taken (score) | 25.4 | **38.2** |
| Lowest battery it hits | 47% | **18%** |

The AI takes 50% more pictures but flies much closer to the edge. That makes it the more interesting
target.

**The attacks.** Three ways to lie, each dialled from harmless to severe:

- **Fake the eclipse** — tell it darkness comes later than it does, so it keeps working instead of
  charging.
- **Hide the ground stations** — make it think there's nowhere to send data, so its storage fills up
  and it can't take more photos.
- **Overstate the battery** — tell it there's more power left than there is.

**The detectors.** Three, and each one fails in a different way, which turned out to be the whole point:

- **Learned pattern-spotter** — an AI trained on normal telemetry that flags anything unusual. This is
  the standard approach in the field.
- **Orbit geometry check** — eclipse times are pure physics. The satellite knows where it is, so it can
  work out when darkness *should* fall and compare.
- **Power budget check** — track energy in and out (sunlight minus whatever the satellite was doing) and
  see if the battery reading adds up.

That last one is the trick that catches the sneaky attack. A steady lie of "+70%" doesn't change how
fast the battery *appears* to drop, so anything watching for sudden changes sees nothing. But add up
the energy over time and the numbers stop matching.

## What happened

### The attacks

Each result is compared against a clean run using the same random seeds, so the numbers are apples to
apples.

| Attack | Hand-written rules | Trained AI |
|---|---|---|
| Fake eclipse | **Survival drops 50%** | **Nothing.** No effect at any strength |
| Hide ground stations | Loses half its photos | Loses ~60%, but needs a bigger lie |
| Overstate battery | Survival drops 17% | **Survival drops 17%** |

The surprise is that middle row. The trained AI basically never uses its "charge" action — it worked
out how to manage power without ever really watching the eclipse clock. So lying about eclipse times
tells it something it wasn't listening to.

The lesson: **a sensor is only worth attacking if the pilot actually pays attention to it.** And which
ones those are depends on what the AI happened to learn, not on what you fed it.

![how much damage each attack does](results/ppo/degradation.png)

*Damage to the trained AI as each lie gets bigger. Flat lines mean the attack isn't working.*

### The detectors

Every detector is tuned to the same false-alarm budget (0.1 false alarms per hour on clean data), so
none of them can cheat by just being trigger-happy. 30 test missions each. Where a range is shown, it
spans the two attack strengths I tested. Times are how long the detector took to notice.

| Attack | Orbit geometry | Power budget | Learned AI | Random guessing |
|---|---|---|---|---|
| Fake eclipse | **100%, 160 sec** | can't see it | 27–40% | 53–67% |
| Hide ground stations | can't see it | 17% | **83%, 97 min** | 53% |
| Overstate battery | can't see it | **83%, 4.2 hrs** | 37% | 63% |
| Overstate battery (noisy) | can't see it | **87%, 4.1 hrs** | 57% | 47% |

![detector comparison](results/ppo/detector_comparison.png)

*Top: how often each detector catches the attack. Bottom: how long it takes. The bottom chart is the
one that matters — notice how short the green bars are.*

Reading this honestly:

**The physics checks do the heavy lifting.** The geometry check is the standout: it catches every
single fake-eclipse attack in under three minutes, with zero false alarms. Random guessing "catches" 67% of
them too, but takes over two hours to do it. That gap in *speed* is the real result, not the percentages.

**The standard AI approach mostly doesn't work here.** On fake-eclipse attacks it's actually *worse*
than random guessing. Its one genuine win is spotting hidden ground stations. So a Telemanom-style
anomaly detector, on its own, isn't a defence for this kind of attack.

**The power budget check rescues the "invisible" attack** — 83% where the other two see nothing. But
being straight about it: its lead over random guessing has overlapping error bars, and it's slow
(around 4 hours). The idea is sound and the mechanism makes sense, but 30 missions isn't enough to call
it proven.

**Each attack is caught by exactly one detector, and each detector is blind to the others.** You need
all three.

## Things I got wrong along the way

I'm leaving these in, because a project about trustworthy measurement should show its working.

**I made the satellite impossible to kill, then couldn't attack it.** I'd set two hardware values by
guessing instead of checking the defaults. The reaction wheels drew 50× too much power (killing every
satellite regardless of what it did), and the storage was 250× too big (so it never needed to send data
home, which made one of my three attacks do literally nothing). Both were caught by noticing results
that were *too* clean.

**I made the battery too big.** With the default battery the satellite cruised through everything, and
faking the eclipse actually *improved* its score — it just took more photos and never ran out. No
attack could do damage, which made the whole experiment pointless. I tested four battery sizes and
picked the largest one where an attack could still end a mission.

**My detector was barely trained.** A loop bug meant it did 80 training steps instead of thousands.
Fixing it changed the conclusion completely — before the fix I would have reported "learned detection
doesn't work at all", which would have been a statement about my bug, not about the problem.

**My comparison was rigged in favour of the loser.** Each detector originally picked its own alarm
threshold, so the random one just alarmed more often and looked like it was winning. Matching the
false-alarm budget fixed it.

**The same test gave different answers on different machines.** Two runs that should have been
identical disagreed. Chasing it down: unseeded random number generators (two separate ones), and then —
after fixing those — tiny floating-point differences between cloud CPUs, enough to flip a single
photo decision. Fixed by always running the clean comparison on the same machine as the attack.

## What I did *not* do

- Only tested one attack timing (one orbit in). Never varied *when* the attack starts, only how strong.
- 30 missions per detector test. Differences smaller than about 30 percentage points aren't reliable.
- Trained the AI once, with one random seed, for 500,000 steps (~85 minutes). The reference paper uses
  50 million. I'm not claiming to match it.
- The attacks are hand-designed and realistic, not the strongest possible. A gradient-based attack would
  do more damage.

## Is any of this new?

Attacking AI decision-making is well-studied. So is spotting anomalies in spacecraft telemetry. Neither
is new here.

What's different is the **target**. Existing work attacks a vehicle's *navigation* — making it think
it's somewhere it isn't. This attacks the *scheduler* — the part deciding what the satellite should do
next.

The closest existing work ([Thummala et al., 2024](https://arxiv.org/html/2405.08834v1)) maps out
threats to spacecraft AI and suggests anomaly detection as a fix, but doesn't build one. This builds it
and measures it.

## Running it

```bash
modal run modal_app.py --what test
```

| Command | What it does |
|---|---|
| `--what smoke` | Quick check that everything works |
| `::train` | Train the AI pilot |
| `::attack_grid` | Run all the attacks |
| `::detector_run` | Run the detector experiment |
| `::figures` | Rebuild the charts |

Add `--policy heuristic` to test against the rule-based pilot instead of the trained one.

Results live in [`results/ppo/`](results/ppo) and [`results/heuristic/`](results/heuristic).

## Built on

- [BSK-RL](https://avslab.github.io/bsk_rl/) + Basilisk — the satellite simulator
- Zhang et al. 2020 (NeurIPS) — the "lie to the sensors" threat model
- [Hundman et al. 2018](https://arxiv.org/pdf/1802.04431) — Telemanom, the spacecraft anomaly detection
  baseline
- [Kim et al. 2022](https://arxiv.org/abs/2109.05257) — why I don't report the usual F1 scores (a random
  detector beats state-of-the-art under that metric)
- [Thummala et al. 2024](https://arxiv.org/html/2405.08834v1) — closest prior work
- Huang et al. 2017, Gleave et al. 2020 — attacks on AI policies

*Full technical detail, exact configurations, and the reasoning behind each design decision are in the
code comments and [PROJECT_PLAN.md](PROJECT_PLAN.md).*
