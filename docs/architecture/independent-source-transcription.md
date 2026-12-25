# Independent source transcription

Final meeting processing recognizes a saved microphone WAV and system WAV
separately when both are present and contain signal beside the recording.
This applies to native `.mov` recordings and dual-source `.wav` recordings.
Both foreground processing and background transcription use the same dispatch.

The previous mix was an intentional workaround for the macOS dual-track MOV
decoder duration bug (#234, #235), not a live-transcription optimization.
Recognizing the saved WAVs separately continues to avoid that decoder while
allowing quieter microphone speech to survive overlapping system speech (#1176).
Live capture, live draft transcription and optional consumers are unchanged.

The two recognition calls run sequentially to bound model memory. Per-source
word thresholds are disabled; the meeting-level threshold still applies after
combining results. Empty/no-speech source results can coexist with speech from
the other source. Decoder/model failures propagate; there is no mixed-audio
fallback that could silently discard one side's words.

Whisper preserves quiet intervals on this path, including a retry without VAD.
Compressing each source's silence independently would move words off the shared
recording clock. An exact digital-zero prefix can be omitted for recognition,
with its sample-exact offset restored to both structured segments and rendered
timestamps. Nonzero quiet samples are never removed by that adjustment.
Natural-pause chunks retain their original source offsets.
Merged lines are sorted stably by start time, using precise engine timings when
available and timestamped text otherwise. Meeting duration is the longer source
duration, not the sum of the two tracks.
These remain ASR timestamps, not forced alignment of individual words; noise
before an utterance and coarse engine segments can still limit their precision.

Before diarization, lines carry `MICROPHONE` or `SYSTEM` source labels. These
labels do not identify a person. Source-aware diarization may add existing
speaker labels only when an utterance has unambiguous coverage in the matching
source; otherwise the source label remains. Several voices inside the system
stream remain a diarization/recognition problem within that stream.

Final merging conservatively suppresses high-confidence microphone echoes of
system speech by default. A normalized microphone line must have at least four
words. System lines starting within that microphone span plus or minus 1.5 seconds
are concatenated in time order; their word-level longest common subsequence must
cover at least 85% of the microphone words with at most two unmatched words.
The first-to-last matched system-word span must contain no more than the
microphone word count plus two words, so scattered shared words do not count
as near-verbatim echo while small ASR insertions can still match.
The microphone span must also fit inside the span of the system lines that
actually matched, plus or minus 1.5 seconds. Only microphone lines are removed;
system lines, short replies such as "yes", untimed lines and uncertain matches
remain. Comparisons lowercase words and trim surrounding punctuation. Whole-second
chunk timestamps and inferred ends limit precision; this is a text heuristic,
not proof of acoustic echo. So the sound has a veto: when fewer than half of the
quarter seconds that can be heard in the microphone are a copy of the system
track, the line is the user's own and stays. That keeps a number that the user
reads back at once, and the same words said at the same time.

A line whose times do not fit is compared by sound. Whisper can start a line
seconds too early, and a system line can have extra words. The same share of the
microphone words must then be in the system lines that touch the microphone
line, and every quarter of a second that can be heard in the microphone must be
a copy of the system track at one steady delay of up to 500 ms (`echo_sound.rs`).
After a device change each track goes on in whole slots of 100 ms, so an echo can
also be up to 60 ms early. Then the microphone must also be much quieter than the
system track, because the user's own voice can come back from the other side. An
echo that is earlier than that stays: at the start of a Mac recording one side
can be up to 300 ms from its place. A word that the user adds has no match, so
the line stays.
The line also stays when the times of a line cover a sound of the user, when a
track cannot be read, or when the line is longer than two minutes. The sound has
a limit: a word of the user over an echo that is about as loud still matches.

Set `transcription.cross_source_echo_suppression = false` to retain all source
lines, including echo duplicates. The `cross_source_echo_suppressed` counter and
per-source diagnoses are logged during final merging. This does not perform
acoustic echo cancellation or separate voices already mixed within one source,
and cannot recover audio that was never recorded.

Single surviving stems retain the existing explicit recording-health warning.
If neither source track is usable but the original meeting WAV has a valid
decodable signal, preparation can recover that WAV with an explicit warning:
coverage of both sides cannot be verified and source labels are unavailable.
This recovery happens before recognition, never after a source decoder/model
failure. The original WAV and damaged source files remain preserved. MOV files
retain their strict source-recovery gate to avoid the dual-track duration bug;
unsafe/failed source-header repair also remains an error.
Ordinary single-source inputs and non-meeting processing retain their previous
routes. Descriptor/proof-authorized processing never discovers ambient sibling
files: those entry points continue to process only their exact authorized
capability. A recovery job authorized as one mixed capability remains one input.
Independent recognition there requires separately authorized source members;
it must not be enabled by pathname discovery or a caller-supplied token.
