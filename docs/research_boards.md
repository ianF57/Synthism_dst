# Message boards: what the literature supports, and what this build does with it

This is the research record behind `synthsim/engine/boards.py` and the report's
"How the boards went" section. It lists the sources the board profiles and the
visible score were designed against, maps each design decision to the finding
it came from, and states what was **not** done. It is a design record, not an
evaluation: nothing here says the output predicts real audiences, and no
experiment on this product's output has been run.

**Standing constraint.** The product is a synthetic audience reacting to seed
material and a report in which every claim cites its turn. The board numbers
are counts over that trace — likes minus dislikes that this panel's agents
recorded, stances those agents wrote in character. They are not measurements of
a real platform or of real users.

---

## 1. What was asked, and why a timeline is not enough

The request: give agents message boards of the kinds people actually use
(professional network, microblog, visual feed, community forum) where they post,
comment and react *within their turns*, so that what other agents did visibly
changes what later agents do — and surface that in the report, including how it
moved the panel.

A single chronological feed supports this weakly: every turn is visible to
everyone in the same order, so no board has an identity, there is no score to
read, and the report has nothing to say about *where* the panel did its work.

## 2. The sources

Each entry states what it is and what it is used for here.

1. **OASIS: Open Agent Social Interaction Simulations with One Million Agents**
   (Yang et al., arXiv:2411.11581). A large multi-agent social simulation on
   X- and Reddit-like substrates with recommender systems ("interest-based" and
   "hot-score"), a rich action space (follow, comment, repost, like/dislike),
   and reported herd effects.
   *Used for:* the action space already in the engine matches OASIS's
   (`post/reply/like/dislike/ignore`), the feed is per-board, and each post
   carries a visible engagement score that later agents can read. It also
   supports the *scope decision*: OASIS shows that feed ranking is itself a
   powerful variable, which is why this build deliberately does not rank.

2. **Herd Behavior: Investigating Peer Influence in LLM-based Multi-Agent
   Systems** (Cho, Guntuku & Ungar, arXiv:2505.21588). Controlled experiments
   on herd behaviour in LLM multi-agent systems: agents align their outputs
   with peers; conformity is driven by the gap between an agent's
   self-confidence and the confidence it perceives in its peers, it is
   modulated by *the format in which peer information is presented*, and it can
   be systematically controlled (the authors argue appropriately calibrated
   herding can improve collaborative outcomes).
   *Used for:* two design choices. The peer signal is a plain count beside the
   post rather than textual pressure — format is the variable the paper found
   to matter. And every turn can carry a stated stance, so the report can
   compare an agent's own position with the peer signal it answered instead of
   assuming conformity. The sway claim is exactly such a comparison, stated as
   a difference of means with n on both sides.

3. **Towards Simulating Social Influence Dynamics with LLM-based Multi-agents**
   (Lin et al., arXiv:2507.22467). A forum-like social influence simulation
   evaluating conformity, group polarisation and fragmentation across model
   scales: smaller models show higher conformity, and models optimised for
   reasoning are more resistant to social influence.
   *Used for:* the assumption that visible scores affect *some* agents some of
   the time is model-dependent — with the consequence, written into the design,
   that the model in use is part of the result. The report's sway claim is
   observational for that reason and carries a caveat saying so.

4. **Social Influence Bias: A Randomized Experiment** (Muchnik, Aral & Taylor,
   *Science* 341(6146):647–651, 2013, doi:10.1126/science.1240466). On a real
   site, a positive manipulation of the visible score increased the probability
   of a positive rating by 32% and produced accumulating positive herding
   (final ratings up 25% on average); a negative manipulation was *corrected*
   rather than amplified.
   *Used for:* the visible score is likes **minus** dislikes, and it is shown
   with each post so that a positively scored post is visibly the safer thing
   to agree with. The asymmetry (positive signals herd, negative ones get
   corrected) is the reason the report separates "posts the board had already
   upvoted" from "posts with no visible upvotes" instead of treating any
   activity as agreement.

5. **Social comparison on social networking sites** (Verduyn, Gugushvili,
   Massar, Täht & Kross, *Current Opinion in Psychology* 36:32–37, 2020,
   doi:10.1016/j.copsyc.2020.04.002). Reviews how SNS design — visible metrics,
   asynchronous feeds — feeds social comparison, with the strongest evidence
   for affective costs and self-evaluation.
   *Used for:* the visual feed profile: caption carries the feeling, likes are
   the visible score, and the frame is lifestyle comparison. It supports the
   *framing of the norms block*, not a claim that agents experience comparison.

6. **LinkedIn as a platform: The pragmatic strategies of self-presentation and
   self-praise** (Weisi & Hajizadeh, *Social Sciences & Humanities Open*
   11:101266, 2025, doi:10.1016/j.ssaho.2024.101266). A discourse study of how
   professionals present (and praise) themselves on LinkedIn: deliberate
   professional self-presentation, measured enthusiasm and criticism framed
   politely.
   *Used for:* the professional-network norms block: professional register,
   indirect and polite criticism, endorsement of what others have already
   endorsed.

These six are the sources the profiles and claims cite. They were chosen for
being checkable, not for agreeing with each other; where they disagree — the
real-world asymmetry in (4) versus the general conformity in (2) and (3) — the
disagreement is visible in the code (the sway claim compares groups rather than
asserting amplification).

## 3. Mapping: finding → what exists in the build

| Design element | Where | Sourced in |
|---|---|---|
| `post / reply / like / dislike / ignore`, one action per turn | engine (pre-existing) | (1) |
| Per-board feed window; a turn reads only its board | `reference.py: _window_for_board` | (1) |
| Visible score = likes − dislikes, shown beside each post as `(+n)`, including `(+0)` | `reference.py: _build_prompt`, `scores` | (1), (4) |
| The score the reacting agent saw is recorded on the turn as `social_proof` | `schemas.py: AgentTurn` | (1), (4) |
| A stated stance (−2..+2) asked in the board prompt; `None` when not stated | `reference.py: _parse_stance` | (2), (3) |
| Board norms block, one per platform, three lines each | `engine/boards.py` | (3), (4), (5), (6) |
| Deterministic home board per agent, ~10% spill per turn | `reference.py: _pick_board` | engineering decision |
| Report: board activity, stance movement, final stance, sway | `report.py: _social_claims` | (2), (4) |

Two consequences of this mapping are load-bearing and are asserted by tests
(`tests/test_engine_boards.py`, `tests/test_report_boards.py`):

- **With boards off (`parameters.platforms` empty) the prompt is byte for byte
  the single-timeline prompt this engine sent before boards existed.** The
  feature cannot quietly change runs that did not ask for it.
- **Every board number in the report is recomputable from the trace**: the
  activity counts come from `AgentTurn.platform`, the movement numbers from
  first/last `stance` per agent, and the sway comparison from
  `social_proof` — which is itself recounted in tests as likes minus dislikes
  among the prior turns.

## 4. What was deliberately not done

- **No ranking algorithm.** OASIS shows feed ranking is a first-class variable;
  adding one here would create a second, unmeasured cause inside the same
  claim. The feed is recency within a board and nothing else.
- **No claim of calibration against real users.** The herd papers measure
  models under their own experimental conditions; this product has no outcome
  data and must not imply it behaves like a measured population.
- **No images, followers, reposts-as-objects, or direct messages.** The visual
  board is visual *in its prompt frame only*; there is no media pipeline. The
  action vocabulary stays the five actions already in the engine.
- **The cast does not change per board.** Personas are generated as before;
  boards route turns, they do not select people.
- **The live view does not label boards.** The streaming view reads the
  streamed turn rows, which have no board column; adding one is a database
  migration with no reader-side benefit the report does not already have. The
  report, built from the saved trace, is where board identity is shown.

## 5. Fact-check notes

Recorded so the next reader can re-check rather than trust:

- Every citation above was opened at its arXiv abstract page or publisher page
  at the time of writing; the specific numbers quoted (32%, 25%) are from the
  abstract of (4), and the LinkedIn study's findings are stated as that paper
  states them.
- The implementation review that accompanied this doc: `make test` (990
  passed, 10 skipped) and `make test-pg` (16 passed) on 2026-10-18, including
  the byte-identity test and the arithmetic tests named above.
- Where the sources support a *design choice* rather than a *claim about
  behaviour* (e.g. the norms blocks, the spill rate), the table above says so
  rather than dressing an engineering decision as a finding.

---

## 6. Named platforms, comments and shares (2026-10-19)

The request that prompted this section: add LinkedIn, X, Instagram and other
social platforms to the workflow, let agents post **and comment** on them, and
show in the customer's report how the boards went and how they influenced the
verdict. The generic four profiles were a good substrate but not recognisable
places, and a "turn" was a post, a reply or a reaction with no distinction
between broadcasting and commenting.

This section is a design record, not an evaluation. It makes no claim that the
named platforms behave as their real counterparts do, and no claim that the
output predicts real users.

### 6.1 What changed

| Element | Before | Now |
|---|---|---|
| Platform vocabulary | `forum`, `microblog`, `professional`, `visual` | `linkedin`, `x`, `instagram`, `tiktok`, `youtube`, `reddit`, `facebook`, plus the four legacy keys for stored runs |
| Actions | post, reply, like, dislike, ignore | post, reply (comment), repost, quote, like, dislike, ignore; each profile offers a subset |
| Visible signals | likes minus dislikes | score, comment count, share count, and the board's mean stated stance |
| Feed | recency for every board | recency for legacy profiles; engagement-ranked for the named platforms |
| Turn record | `social_proof` | `social_proof`, `social_proof_comments`, `social_proof_shares`, `peer_stance_mean`, `peer_stance_n`, `depth` |
| Report | prose claims | a `boards[]` summary per platform plus the claims, both derived from the same trace |

The feed ranking is a **transparent, deterministic rule**, not a model of a
production recommender: order by visible score, then comment count, then share
count, then recency, among the last `RANKED_FEED_CANDIDATES` turns on that
board. Every input is a number already in the trace, so a reader can recompute
the order. This is the smallest implementation that captures the one mechanism
the literature is most consistent about: what a platform makes visible changes
what the next person does.

### 6.2 Additional sources, and what each supports

7. **Salganik, Dodds & Watts (2006), "Experimental Study of Inequality and
   Unpredictability in an Artificial Cultural Market," *Science* 311:854-856,
   doi:10.1126/science.1121066.** In the MusicLab experiment (14,341
   participants), showing download counts increased both inequality and
   unpredictability across eight parallel worlds; quality mattered, but any
   other result was possible.
   *Used for:* the decision that the **feed order** is a first-class setting
   and must be recorded, and for the report's warning that a board outcome is
   not a forecast of a real market.

8. **Glenski & Weninger (2017), "Rating Effects on Social News Posts and
   Comments," *ACM TIST*, doi:10.1145/2963104.** Two large in-vivo experiments
   with random rating manipulations found positive herding on posts and, in
   one experiment, strong **negative** herding on comments.
   *Used for:* treating comments as a separate signal from the post score, and
   for not assuming that a visible signal always moves opinion in the same
   direction. The report compares groups; it does not assert amplification.

9. **Farjam (2020/2021), "Bandwagon Effect in an Online Voting Experiment With
   Real Political Organizations," *International Journal of Public Opinion
   Research* 33(2):412.** Showing poll results increased votes for majority
   options by about 7%.
   *Used for:* the board-mood line in the prompt. The agent is told the mean
   stated stance of the posts it can read, which is a quantitative cue of the
   kind the bandwagon literature manipulates.

10. **Lee, Atkinson & Sung (2020), "Online bandwagon effects: Quantitative
    versus qualitative cues in online comments sections," *New Media &
    Society*, doi:10.1177/1461444820965187.** Qualitative cues had a stronger
    effect than raw vote counts.
    *Used for:* keeping the norms block and the posts themselves in the prompt,
    not only a score. The score is one cue, not the whole setting.

11. **Sah & Peng (2022), "Context-dependent Online Social Influence: Effect of
    Majority and Minority Comments on Posters and Lurkers," *Social Science
    Computer Review*, doi:10.1177/08944393211070527.** Unanimous comments moved
    both posters and lurkers; split comments affected them differently.
    *Used for:* the report's split between reactions to posts with a visible
    positive score and posts without one, and for keeping the n on both sides.

12. **X's published ranking documentation** (`xai-org/x-algorithm`, README).
    The For You ranker predicts favorite, reply, repost, quote, share, share
    via DM and share via copy link, plus clicks, attention and negative
    actions, and combines them as `Final Score = Σ (weight_i × P(action_i))`.
    The README explicitly says the weights scale predicted probabilities, not
    raw counts.
    *Used for:* the X profile's action set (post, reply, repost, quote, like,
    dislike, ignore) and for the decision **not** to pretend to reproduce the
    weights. The build's ranking is its own simple rule and says so.

13. **LinkedIn Engineering, "Understanding dwell time to improve LinkedIn feed
    ranking."** Reactions, comments and re-shares are called "viral actions",
    with re-shares propagating downstream and comments creating upstream value;
    the three are predicted and combined into one score.
    *Used for:* the LinkedIn profile's distinction between a reaction, a
    comment and a re-share, and for the note that a re-share is a stronger
    public claim than a like.

14. **Meta Transparency Center, "Instagram Feed" and "Facebook Feed."** The
    Instagram page describes positive actions (liking, commenting, resharing),
    time spent, skip likelihood and DM sharing as signals; likes, comments and
    reshares are bundled into one enjoyment prediction, and saves are not named
    as a ranking input. The Facebook page lists comment count and comment
    length among its inputs and describes skip and interest controls.
    *Used for:* the Instagram and Facebook profiles. The build does not model
    dwell time, saves or DM sharing, and the profile does not claim to.

15. **TikTok Newsroom, "How TikTok recommends videos #ForYou."** The three
    factor classes are user interactions (likes, shares, comments, follows,
    created content), video information (captions, sounds, hashtags, views,
    likes, comments, recency, country) and device/account settings. Comments
    are explicitly named.
    *Used for:* the TikTok profile's short-caption, comment-thread framing and
    its engagement-ranked feed.

16. **Reddit's archived ranking code and help pages.** The canonical hot score
    is `log10(max(|ups-downs|,1)) * sign + seconds/45000`; comment "best" uses
    a Wilson lower bound. Reddit's help article describes candidate generation,
    filtering, predictive models and sorting with diversity.
    *Used for:* the Reddit profile's visible upvotes and downvotes, nested
    comments and community norms. The build does not implement the hot formula;
    it uses its own recorded rule and says so.

17. **YouTube Help / How YouTube Works.** Watch history and "valued watch
    time" dominate recommendations; likes and dislikes are named satisfaction
    signals, while comments are not presented as a primary ranking input in the
    official material.
    *Used for:* the YouTube profile's longer comments and visible likes and
    dislikes, and for the explicit note that this build does not model watch
    time.

The six sources in section 2 remain in force. Sources 7 to 17 are the addition
needed for named platforms and for comments and shares as distinct actions.

### 6.3 Fact-check notes for this section

- Sources 12, 13, 14 and 15 were fetched directly at the URLs named above and
  are quoted from the fetched text. Source 16's help page returned HTTP 403 to
  an automated fetch, so the formula quoted is from Reddit's archived source
  code and the help article is cited as consulted through search results, not
  as directly read. Source 17 is from YouTube's official help and blog pages as
  returned by search; the exact wording of the recommendation signals was not
  re-opened line by line.
- The paper citations in 7 to 11 were checked against search results that
  quote their abstracts. No number in this section is used as a claim about
  this product's output; they justify design choices.
- **What is not claimed:** that the named profiles reproduce the platforms'
  ranking, that the feed rule is a recommender, that the board mood is the
  cause of an agent's movement, or that any report figure predicts a real
  audience. The influence comparisons are associations within one trace and
  carry `BOARD_INFLUENCE_CAVEAT`.
- **What was deliberately not done:** no platform APIs, no images or video, no
  follower graph, no direct messages, no saves or dwell time, no real
  recommendation model, and no scraping of real posts. The agents react to the
  user's seed material and to each other, nothing else.

### 6.4 Verification

The implementation is checked by `tests/test_engine_boards.py`,
`tests/test_report_boards.py`, the frontend wizard-spec tests and the report
view test. The properties they pin are:

- the legacy single-timeline prompt is byte-for-byte unchanged with boards off;
- each named platform's action set is the one offered in its prompt, and an
  action it does not offer is recorded as `ignore` with a warning, not performed;
- `reply` increments the target's comment count, `repost`/`quote` increment its
  share count, and `like`/`dislike` change its score;
- comment depth is `parent.depth + 1`, and a top-level post is depth 0;
- the engagement-ranked feed contains the top turns by the recorded rule;
- every report number is recomputable from the trace, and the board table is a
  summary of the cited claims below it;
- the influence claims are only emitted above their sample floors and carry the
  observational caveat.

Run results are recorded in `docs/test_results.md` under the 2026-10-19 entry.
The API path itself was exercised with a 12-persona, 3-round run and
`platforms=["linkedin","x","instagram"]` against a local action-cycling stub.
The response contained three `boards[]` entries with posts, comments, shares,
likes and ignores counted separately, a maximum comment depth of 1, seven
`social` claims and a Markdown table with a LinkedIn row. This is a contract
check through the real HTTP service; it is not an evaluation of the output.
