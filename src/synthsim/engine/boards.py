"""Platform profiles for the message-board mode.

The reference engine without boards posts everything to one timeline. With
``RunParameters.platforms`` set, every turn belongs to a board, the feed an
agent reads is its board's, and the prompt carries the board's norms — which
are the only thing that distinguishes "LinkedIn-style" from "X-style" here.
The profiles below are those norms: short, explicit, and identical for every
run, so a difference between boards is a property of the prompt and not of a
hidden model.

They are written against the platform-behaviour literature recorded in
``docs/research_boards.md``. Two things follow from that literature and are
visible in every profile:

* A board makes something visible — a score, a comment count, a share count,
  a visual frame — and what it makes visible is what shapes what people post.
* A board's feed is not a public square. The named platforms rank what a
  reader sees by predicted engagement; the legacy generic profiles keep the
  old recency-only feed so that existing runs do not change underneath their
  owners.

Nothing here is a prediction about real users, and no profile claims that a
real platform behaves exactly this way. The profiles are a prompt setting.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..schemas import PlatformKey


@dataclass(frozen=True)
class PlatformProfile:
    """One board: what it is called, what it shows, and what it rewards."""

    key: PlatformKey
    display_name: str
    #: The word this board uses for the visible score in the prompt.
    engagement: str
    #: The actions this board offers. The engine canonicalises to these names;
    #: an action a board does not offer is recorded as ``ignore`` with a
    #: warning rather than silently written as something the board cannot do.
    actions: tuple[str, ...]
    #: The norms block, verbatim in the prompt. Three lines is deliberate:
    #: longer blocks crowd the material under discussion and read as a script
    #: rather than a setting.
    norms: tuple[str, ...]
    #: ``recency`` shows the last N turns in order; ``engagement`` shows the
    #: N most engaging recent turns first. The second is the platform feed the
    #: named boards model, and it is recorded rather than hidden: the report
    #: says which feed model produced its numbers.
    feed_mode: str = "recency"
    #: The board's own word for a comment and a share. ``None`` means the
    #: board has no share action (YouTube and Reddit profiles here).
    comment_label: str = "comments"
    share_label: str | None = "shares"
    #: A prompt-only hint. It is not enforced on the model's output; a long
    #: post is longer than the board's habit, not an invalid turn.
    max_chars: int | None = None
    #: Whether the report calls this a named social platform. Legacy generic
    #: profiles are kept for runs created before the named boards existed.
    named: bool = True


#: The platforms the wizard offers, in reading order. The legacy generic keys
#: below remain valid server-side so old runs and old clients still resolve.
PRIMARY_PLATFORMS: tuple[PlatformKey, ...] = (
    "linkedin",
    "x",
    "instagram",
    "tiktok",
    "youtube",
    "reddit",
    "facebook",
)


PLATFORMS: dict[str, PlatformProfile] = {
    # ---------------------------------------------------------------- named
    "linkedin": PlatformProfile(
        key="linkedin",
        display_name="LinkedIn",
        engagement="reactions",
        actions=("post", "reply", "repost", "quote", "like", "ignore"),
        feed_mode="engagement",
        comment_label="comments",
        share_label="re-shares",
        max_chars=1300,
        norms=(
            "Professional register: competent, constructive, calm. Criticism is "
            "polite and indirect, and usually framed as a question.",
            "People post the version of themselves they would want a hiring "
            "manager to see, so enthusiasm and scepticism are both measured.",
            "Reactions and comments are visible. A re-share recommends the post "
            "to your own network, so it is a stronger public claim than a like.",
        ),
    ),
    "x": PlatformProfile(
        key="x",
        display_name="X",
        engagement="likes",
        actions=("post", "reply", "repost", "quote", "like", "dislike", "ignore"),
        feed_mode="engagement",
        comment_label="replies",
        share_label="reposts",
        max_chars=280,
        norms=(
            "Short posts. A quick line, a repost or a quote-post travels; nuance "
            "does not.",
            "Scores and replies are public and loud, and they sit beside the post. "
            "The replies are where the pile-on or the defence happens.",
            "A repost repeats the post unchanged; a quote-post adds your own line "
            "and is how disagreement usually travels.",
        ),
    ),
    "instagram": PlatformProfile(
        key="instagram",
        display_name="Instagram",
        engagement="likes",
        actions=("post", "reply", "repost", "quote", "like", "ignore"),
        feed_mode="engagement",
        comment_label="comments",
        share_label="shares",
        max_chars=2200,
        norms=(
            "Posts are captioned photos or short clips. The caption carries the "
            "feeling; the comments carry the judgement.",
            "The frame is lifestyle and social comparison: how the product would "
            "look in the poster's own life, not what it does.",
            "Likes and comments are visible. Sharing to a story or a direct "
            "message is private distribution and reads as a stronger endorsement.",
        ),
    ),
    "tiktok": PlatformProfile(
        key="tiktok",
        display_name="TikTok",
        engagement="likes",
        actions=("post", "reply", "repost", "quote", "like", "ignore"),
        feed_mode="engagement",
        comment_label="comments",
        share_label="shares",
        max_chars=2200,
        norms=(
            "Short video captions. The first line is the hook; the comments are "
            "where the joke, the doubt and the correction land.",
            "The feed rewards completion and shares, so a post that is already "
            "moving is shown to more people who are not following you.",
            "Comments are visible and often become their own thread; replying to "
            "a comment is a public reply, not a private message.",
        ),
    ),
    "youtube": PlatformProfile(
        key="youtube",
        display_name="YouTube",
        engagement="likes",
        actions=("post", "reply", "like", "dislike", "ignore"),
        feed_mode="engagement",
        comment_label="comments",
        share_label=None,
        norms=(
            "Longer, reasoned comments under a video. People answer points and "
            "quote the comment above them.",
            "Watch time and satisfaction are the platform's stated signals; a "
            "comment is engagement, not a recommendation signal in the same way.",
            "Likes and dislikes are visible. Dislike counts are part of the "
            "public record in this simulation even where the real platform hides "
            "them.",
        ),
    ),
    "reddit": PlatformProfile(
        key="reddit",
        display_name="Reddit",
        engagement="upvotes",
        actions=("post", "reply", "like", "dislike", "ignore"),
        feed_mode="engagement",
        comment_label="comments",
        share_label=None,
        norms=(
            "Community norms are explicit and enforced by the regulars. A post "
            "that ignores them is answered with the norm, not the product.",
            "Upvotes and downvotes are visible and consequential; a comment at "
            "-1 is read as the community's judgement before it is read as an "
            "argument.",
            "Comments nest. Replying to a comment is normal, and the best answer "
            "often sits below a heavily upvoted correction.",
        ),
    ),
    "facebook": PlatformProfile(
        key="facebook",
        display_name="Facebook",
        engagement="reactions",
        actions=("post", "reply", "repost", "quote", "like", "ignore"),
        feed_mode="engagement",
        comment_label="comments",
        share_label="shares",
        max_chars=2200,
        norms=(
            "Posts and shares circulate through friends, groups and pages. The "
            "comment section is where people who already know each other argue.",
            "Reactions and comment counts are visible; a share puts the post in "
            "front of people who did not choose to follow it.",
            "The tone is personal and local. A recommendation from a friend "
            "carries more weight than a brand's own post.",
        ),
    ),
    # --------------------------------------------------------------- legacy
    # These four are the profiles this build shipped before the named boards.
    # They stay so that stored runs and existing clients keep resolving, and
    # they keep their recency feed so their behaviour does not change.
    "forum": PlatformProfile(
        key="forum",
        display_name="Community forum",
        engagement="upvotes",
        actions=("post", "reply", "like", "dislike", "ignore"),
        feed_mode="recency",
        comment_label="replies",
        share_label=None,
        named=False,
        norms=(
            "Longer, reasoned posts. People answer points rather than skim past "
            "them, and quoting the post above is normal.",
            "Disagreement is direct and expected; saying why matters more than "
            "being liked.",
            "Upvotes are visible to everyone, so a post that is already scored "
            "gets read first.",
        ),
    ),
    "microblog": PlatformProfile(
        key="microblog",
        display_name="Microblog",
        engagement="reposts",
        actions=("post", "reply", "repost", "quote", "like", "dislike", "ignore"),
        feed_mode="recency",
        comment_label="replies",
        share_label="reposts",
        named=False,
        norms=(
            "Short posts. A quick line or a repost travels; nuance does not.",
            "Scores are public and loud, and they are the first thing a reader "
            "sees beside a post.",
            "The replies under a post are where opinions form; a post with a "
            "score already attached is the safer thing to agree with.",
        ),
    ),
    "professional": PlatformProfile(
        key="professional",
        display_name="Professional network",
        engagement="reactions",
        actions=("post", "reply", "repost", "quote", "like", "ignore"),
        feed_mode="recency",
        comment_label="comments",
        share_label="re-shares",
        named=False,
        norms=(
            "Professional register: competent, constructive, calm. Criticism is "
            "polite and indirect, and usually framed as a question.",
            "People post the version of themselves they would want a hiring "
            "manager to see, so enthusiasm and scepticism are both measured.",
            "Reactions are visible; endorsing a post that many others have "
            "already endorsed looks safer than endorsing a lonely one.",
        ),
    ),
    "visual": PlatformProfile(
        key="visual",
        display_name="Visual feed",
        engagement="likes",
        actions=("post", "reply", "repost", "quote", "like", "ignore"),
        feed_mode="recency",
        comment_label="comments",
        share_label="shares",
        named=False,
        norms=(
            "Posts are captioned photos or short clips. The caption carries the "
            "feeling; the comments carry the judgement.",
            "The frame is lifestyle and social comparison: how the product "
            "would look in the poster's own life, not what it does.",
            "Likes are the visible score, and the feed favours what is already "
            "liked.",
        ),
    ),
}


def resolve(keys: list[str]) -> list[PlatformProfile]:
    """The profiles for ``keys``, in the order given.

    Raises ``ValueError`` on an unknown key rather than silently dropping it:
    a run asked for a board it did not get, and pretending otherwise would put
    a board in the report that never received a turn.
    """
    out: list[PlatformProfile] = []
    for key in keys:
        profile = PLATFORMS.get(key)
        if profile is None:
            raise ValueError(f"unknown platform {key!r}; known: {sorted(PLATFORMS)}")
        out.append(profile)
    return out
