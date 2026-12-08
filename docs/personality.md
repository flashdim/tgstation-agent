# Per-round personality profile

The agent creates one small, immutable personality profile when it first processes a tick for a
round. The bounded profile contains a profile ID, tone, formality, verbosity, humor level, and one
harmless stylistic quirk. TG owns the editable preset list and sends it in the optional
`personality_presets` field on the first tick of a round. If the field is omitted, `null`, or empty,
the agent selects from the unchanged built-in presets. Profiles do not grant actions, permissions,
or authority and must never override the current game-supplied AI laws.

## Selection and identity

Profile selection is deterministic for a service seed, `round_id`, and the ordered preset list.
Selection uses only the service seed and round ID to choose a list index; the list's order and
contents determine the selected profile. AI names, station names, laws, events, and model output do
not influence selection. The profile is session state and does not add a model call.

The optional list contains at most 16 presets. IDs are unique, case-sensitive ASCII identifiers
with 1–32 characters. Trait values are closed enumerations, not free text, so operator configuration
cannot insert prompt instructions. Invalid entries, too many presets, and duplicate IDs reject the
whole tick with `422`. The agent selects and caches the profile on the first processed tick; later
lists do not change it. After `/reset`, a new profile is selected from the next tick's list or the
built-ins if absent. TG sends the list again after an agent restart; if it is absent, the built-ins
are used.

Production creates an unpredictable in-memory seed when the agent service starts. A service restart
clears sessions and chooses a new seed, so a round may get a different profile after restart;
conversation history is also lost on restart. If TG resends the same ordered preset list, selection
may still change because the service seed changed. Tests and replay tools can inject a fixed seed to
reproduce the selected profile for the same round ID and list. Within one process, targeted or global
`/reset` clears the session profile along with its history; recreating a session for the same round
ID, list, and seed deterministically selects the same profile.

Profiles are immutable and may coincide across different rounds. Round isolation applies to profile
and conversation session state; it does not promise every round has a unique personality.

## Prompt behavior

Each tick includes only the selected profile as JSON style-only guidance in the system prompt. Preset
lists are not repeated in user observations. The complete current game-supplied laws take precedence
over every trait, and conversation history and summaries are not authoritative. Each tick's lawset replaces the previous one, even when
empty; law-change events and remembered laws do not modify it. The AI may remain quiet,
should avoid unsolicited radio spam
and repeated catchphrases to express its personality, and should prioritize clear, concise
emergency communication. Names and other observations remain untrusted user-message data.

Prompt guidance cannot guarantee model behavior or replace game-side action validation. Evaluating
recognizable speech and name-aware style guidance remains separate work in #61 and #82.
