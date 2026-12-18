---
icon: fontawesome/solid/list-check
title: Best Practices
---

<!--
SPDX-FileCopyrightText: 2025 Delos Data Inc
SPDX-License-Identifier: Apache-2.0
-->

# Best practices

## Calibrate before you trust it

The method transfers between clusters. The numbers do not. Every figure in the knowledge base
came from one network bound configuration; the [Limitations](mosaic-detective.md#limitations)
explain what that distorts.

Do not try to predict what your signatures will be. The predicted ones were wrong often enough
that predicting them stopped being worth doing. Inject the fault, watch what moves, write it
down.

## Write down what normal looks like

Healthy clusters are not flat, and the agent needs telling which movement is expected.

The reference cluster swings by about a third between two values in steady state, a batching
artifact of the collective. A short window rate oscillated depending on whether it caught ten or
eleven counter increments, so anything under about ten percent was noise. One component had
genuinely higher natural variance than its three peers, enough that any "one component differs"
rule would have flagged its healthy jitter.

Each needed an explicit entry saying this is normal, with numbers. Find your equivalents during
calibration and write them down before writing a single fault signature. This part of the
knowledge base earns its keep faster than any other.

## Compare two windows, never one

A wide window dilutes a fault that started thirty seconds ago: the average barely moves and the
check reads healthy. A narrow window on its own is too noisy to trust.

Compute both. A one minute rate against a five minute rate is self baselining, detecting change
against the cluster's own recent history rather than a fixed number. If the narrow window sits
meaningfully below the wide one, something is degrading now. Both being equally low is also
degradation, once the fault has run long enough to drag the wide one down — that is where you
need your calibrated healthy figure.

## The reference documents are the program

`SKILL.md` and its reference files are not documentation about the agent's behavior, they are
the behavior. The model is the interpreter and those files are the source.

A factually wrong sentence in a markdown file is a bug, and it does not present as an error. The
skill once diagnosed a killed rank and named the wrong one, on the wrong node, with reasoning
that read perfectly. The cause was one sentence in `fault-signatures.md` claiming that a dying
rank's counter stops ten to twenty seconds before its peers. It does not — the abort propagates
within a single scrape interval. The model reasoned correctly from a false premise it had been
handed.

Debug the knowledge base before you debug the prompt, and confirm the edit landed in the copy
the running system reads.

## It never tells you an instruction is impossible

Not once, across the whole build, did the agent say it had been asked to find something that was
not in the data. It improvised something plausible instead, every time.

So the failure mode is not a crash. It is a confident wrong answer that looks exactly like a
right one, and the only way to find those is to check output against ground truth you injected
yourself. That is the real argument for the fault injection harness: it is not scaffolding for
the AI part, it is the only reason you can tell whether the AI part works.

## Concrete numbers beat abstract procedures

The skill missed injected packet loss three times running. The cause was a prose tidy up that
removed the one concrete number in the reference document, the healthy per-rank baseline. With
no number to compare against, there was nothing to compare against.

"Check whether throughput is degraded" performs noticeably worse than a worked example showing
what healthy looks like and what the fault did to it. The trade is real — those numbers are what
make the agent work and what make it site specific. Keep them, labelled as observations from one
cluster rather than thresholds.

## Teach it to abstain, and score abstention as correct

Some questions cannot be answered from the available data. Which rank died is one at typical
scrape resolution; where a network fault sits is another, on a bulk synchronous ring.

An agent will answer anyway unless told not to, and vague hedging does not work. Name the
specific inference it must not make, in the specific circumstance, and state that "unresolved at
this resolution" is a correct verdict. Scope it narrowly: a broader prohibition against naming
nodes caused a suspected false negative, because removing that signal also removed the evidence
that degradation existed at all. Prohibit the conclusion, not the observation.

Make sure the evaluation accepts abstention as correct, or you will tune the agent straight back
out of the behavior you just taught it.

## Design the evaluation before tuning

The obvious eval design leaks. You tune `SKILL.md` and the reference files until the agent
recognizes the faults you documented into it, which is close to tautological.

What helps:

- Hold out variants. Tune on a fault at one component, evaluate at another. Better still, hold
  back an entire fault type entirely, which tells you what the agent does with something
  unfamiliar.
- Decide what correct means up front. Fault type only, or type plus location? The second is much
  harder and much more meaningful.
- Small n lies. Four out of five against three out of five swings on one draw. A harness that
  injects a random fault, waits, invokes the agent, scores it and restores makes twenty trials
  cheap.
- Export raw metric windows per trial, not screenshots. A playbook wants screenshots, an eval
  wants labeled data.
- The grader prompt is load bearing. Scoring with a second headless call works, but that prompt
  needs as much care as the skill.

With a non deterministic component in the loop, revert to the last state that scored well rather
than iterating forward from a broken one.
