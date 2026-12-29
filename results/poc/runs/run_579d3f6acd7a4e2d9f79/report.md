# Synthetic simulation report — run `run_579d3f6acd7a4e2d9f79`

> **SYNTHETIC, NOT VALIDATED.** This report describes generated agent behaviour. It is not a measurement of real people and has not been shown to predict anything.

| Field | Value |
|---|---|
| Run id | `run_579d3f6acd7a4e2d9f79` |
| Generated | 2026-10-13T16:29:16.709030+00:00 |
| Engine | `reference` @ `c84c0309f510eb2105013004c60c8e666ffbd2a0` |
| Seed | 20261013 |
| Personas | 50 |
| Rounds | 5 |
| LLM calls | 250 |
| Prompt tokens | 190,516 |
| Completion tokens | 17,132 |
| Total tokens | 207,648 |
| Cost (USD) | not computed — price table unset |
| Synthetic, not validated | **True** |

## Claims

### C1 — The 'value_shopper' segment produced the most turns (50 of 250, 20%).

- **Confidence:** high (n=50 turns attributable to this segment.)
- **Evidence:** `[r0/t1/af204672]`, `[r0/t3/e667cf31]`, `[r0/t4/e8a3bb33]`, `[r0/t5/ed3342f5]`, `[r0/t7/5f1a99ab]`, `[r0/t11/0dd51d9a]`
  - > Twelve dollars every two weeks adds up fast, and "cancel anytime" never seems to work out that way in my experience. I'd want to hear from someone who actually tried it for a few m
  - > Twelve bucks every two weeks for coffee I didn't pick myself feels like a lot when my usual bag is cheaper and lasts longer. Show me a real person who actually cancelled without a

### C2 — 'post' was the most frequent action (126 of 250 turns, 50%).

- **Confidence:** high (n=250 turns classified; 126 carried this action.)
- **Evidence:** `[r0/t0/5751a132]`, `[r0/t1/af204672]`, `[r0/t2/91515acc]`, `[r0/t3/e667cf31]`, `[r0/t4/e8a3bb33]`, `[r0/t5/ed3342f5]`
  - > Rotating single-origin every two weeks for twelve bucks with no commitment is exactly the kind of thing I'd try on day one, but "freshness within five days" is a claim I want to se
  - > Twelve dollars every two weeks adds up fast, and "cancel anytime" never seems to work out that way in my experience. I'd want to hear from someone who actually tried it for a few m

### C3 — The most negative lean came from 'social_broadcaster' (mean polarity +0.20).

- **Confidence:** medium (mean over n=35 turns using a fixed lexicon.)
- **Evidence:** `[r3/t40/73dddb84]`, `[r4/t2/73dddb84]`
  - > I'm a broadcaster, so my reach is my reputation — I'll only put this in front of my audience after an independent review I trust confirms the roast-to-door timeline and that the fa
  - > "Independent review first, then I'll put it in front of my audience — but only if the roast date is stamped on the bag and the farm is named on the label, not just promised in a br
- **Caveat:** Lexicon polarity counts words, it does not understand meaning. Negation and sarcasm are not modelled.

### C4 — The most positive lean came from 'novelty_seeker' (mean polarity +0.38).

- **Confidence:** medium (mean over n=40 turns using a fixed lexicon.)
- **Evidence:** `[r0/t26/296260e4]`, `[r0/t30/6f1c0618]`, `[r0/t31/a6a11316]`, `[r0/t49/49f366ae]`, `[r1/t12/010ff2d5]`, `[r1/t35/6f1c0618]`
  - > Heard about this rotating single-origin coffee subscription and I'm curious but not sold yet — twelve bucks every two weeks is fine, I just want to see a few real people rave about
  - > Heard whispers about a rotating single-origin coffee sub at $12 a delivery with cancel-anytime — sounds like my kind of low-commitment thrill, but I'll wait for a few independent r
- **Caveat:** Same lexicon limitation as above.

### C5 — The term 'roast' recurs across 200 turn(s).

- **Confidence:** medium (n=200 turns contain the normalised token 'roast'.)
- **Evidence:** `[r0/t4/e8a3bb33]`, `[r0/t7/5f1a99ab]`, `[r0/t9/ab220ee5]`, `[r0/t10/bb852e2e]`, `[r0/t15/458d36ce]`, `[r0/t17/8ed15058]`
  - > Twelve dollars every two weeks sounds reasonable, but I want to see the actual roast dates and farm paperwork before I commit to a subscription. "Cancel anytime" is easy to say, so
  - > Twelve dollars every two weeks is $26 a month, and I need to see the actual roast date and farm details on the bag before I'd commit to a subscription. Show me a sample delivery wi
- **Caveat:** Recurrence is not importance; this counts surface tokens, not themes.

### C6 — The term 'actually' recurs across 176 turn(s).

- **Confidence:** medium (n=176 turns contain the normalised token 'actually'.)
- **Evidence:** `[r0/t0/5751a132]`, `[r0/t1/af204672]`, `[r0/t2/91515acc]`, `[r0/t3/e667cf31]`, `[r0/t5/ed3342f5]`, `[r0/t6/e85ab096]`
  - > Rotating single-origin every two weeks for twelve bucks with no commitment is exactly the kind of thing I'd try on day one, but "freshness within five days" is a claim I want to se
  - > Twelve dollars every two weeks adds up fast, and "cancel anytime" never seems to work out that way in my experience. I'd want to hear from someone who actually tried it for a few m
- **Caveat:** Recurrence is not importance; this counts surface tokens, not themes.

### C7 — The term 'date' recurs across 156 turn(s).

- **Confidence:** medium (n=156 turns contain the normalised token 'date'.)
- **Evidence:** `[r0/t7/5f1a99ab]`, `[r0/t9/ab220ee5]`, `[r0/t17/8ed15058]`, `[r0/t31/a6a11316]`, `[r0/t33/2c5d368d]`, `[r0/t35/73dddb84]`
  - > Twelve dollars every two weeks is $26 a month, and I need to see the actual roast date and farm details on the bag before I'd commit to a subscription. Show me a sample delivery wi
  - > Before I'd consider this, I need to see the actual spec on "freshness within five days of roasting" — roast date printed on the bag, or just a claim? And at $12 per delivery, what'
- **Caveat:** Recurrence is not importance; this counts surface tokens, not themes.

### C8 — 124 of 250 turns (50%) reacted to an earlier turn rather than starting a new thread.

- **Confidence:** high (n=250 turns; reaction identified by a non-empty references list.)
- **Evidence:** `[r1/t1/ab220ee5]`, `[r1/t2/2c332bb4]`, `[r1/t5/9cef841c]`, `[r1/t8/1af6a01b]`, `[r1/t9/ccab4f15]`, `[r1/t11/458d36ce]`
  - > Agreed — "rotating" is a nice word for "you don't get a say," and at $12 a delivery that's a real risk of paying for coffee I'll never drink. Before I'd bite, I want the actual roa
  - > I'm with you — I'm not handing over my card until I hear from people I actually trust that the roasts are worth it. Twelve bucks a delivery is cheap enough to trial, but only if th

### C9 — 126 turn(s) opened a new thread.

- **Confidence:** high (n=126 turns with no outgoing reference.)
- **Evidence:** `[r0/t0/5751a132]`, `[r0/t1/af204672]`, `[r0/t2/91515acc]`, `[r0/t3/e667cf31]`, `[r0/t4/e8a3bb33]`, `[r0/t5/ed3342f5]`
  - > Rotating single-origin every two weeks for twelve bucks with no commitment is exactly the kind of thing I'd try on day one, but "freshness within five days" is a claim I want to se
  - > Twelve dollars every two weeks adds up fast, and "cancel anytime" never seems to work out that way in my experience. I'd want to hear from someone who actually tried it for a few m

## Caveats

- Synthetic output. These are generated agent responses, not statements by real people, and are not a measurement of any real population.
- No discrimination testing has been performed: no real-world outcome data is loaded or compared against. Nothing here has been shown to predict anything.
- Personas are derived from broad category definitions only, at a fixed seed; changing the seed changes the population.
