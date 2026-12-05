# Per-round personality profile

The agent creates one small, immutable personality profile when it first processes a tick for a
round. The bounded profile contains a profile ID, tone, formality, verbosity, humor level, and one
harmless stylistic quirk. Profiles do not grant actions, permissions, or authority and must never
override the current game-supplied AI laws.

## Selection and identity

Profile selection is deterministic for a service seed and `round_id`. AI and station names do not
influence profile selection: they are game-provided, potentially changing observations and must
remain data rather than instructions. The profile is session state and does not add a model call or
alter the protocol.

Production creates an unpredictable in-memory seed when the agent service starts. A service restart
clears sessions and chooses a new seed, so a round may get a different profile after restart;
conversation history is also lost on restart. Tests and replay tools can inject a fixed seed to
reproduce the selected profile for the same round ID. Within one process, targeted or global `/reset`
clears the session profile along with its history; recreating a session for the same round ID and
seed deterministically selects the same profile.

Profiles are immutable and may coincide across different rounds. Round isolation applies to profile
and conversation session state; it does not promise every round has a unique personality.

## Prompt behavior

Each tick includes the selected profile as trusted, style-only guidance in the system prompt. The
complete current game-supplied laws take precedence over every trait, and conversation history
and summaries are not authoritative. Each tick's lawset replaces the previous one, even when
empty; law-change events and remembered laws do not modify it. The AI may remain quiet,
should avoid unsolicited radio spam
and repeated catchphrases to express its personality, and should prioritize clear, concise
emergency communication. Names and other observations remain untrusted user-message data.

Prompt guidance cannot guarantee model behavior or replace game-side action validation. Evaluating
recognizable speech and name-aware style guidance remains separate work in #61 and #82.
