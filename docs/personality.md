# Per-round personality profile

The agent creates one small, immutable personality profile when it first processes a tick for a
round. The bounded profile contains a profile ID, tone, formality, verbosity, humor level, and one
harmless stylistic quirk. Profiles do not grant actions, permissions, or authority and must never
override the current game-supplied AI laws.

## Selection and identity

Profile selection is deterministic for a service seed and `round_id`. AI and station names do not
influence profile selection: they are game-provided, potentially changing observations and must
remain data rather than instructions. Personality prompt integration may use the latest names as
flavor only; that work belongs to #57. The profile itself is session state and does not add a model
call or alter the protocol.

Production creates an unpredictable in-memory seed when the agent service starts. A service restart
clears sessions and chooses a new seed, so a round may get a different profile after restart;
conversation history is also lost on restart. Tests and replay tools can inject a fixed seed to
reproduce the selected profile for the same round ID. Within one process, targeted or global `/reset`
clears the session profile along with its history; recreating a session for the same round ID and
seed deterministically selects the same profile.

Profiles are immutable and may coincide across different rounds. Round isolation applies to profile
and conversation session state; it does not promise every round has a unique personality.

## Scope boundary

This document covers profile selection and lifecycle. #57 integrates the profile into model prompts
while preserving authoritative laws and untrusted-data boundaries. No personality text is included
in the model prompt until that separate integration is implemented.
