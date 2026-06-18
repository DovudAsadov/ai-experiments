"""Fixed, representative input set for the OmniVoice benchmark + quality gate.

Held CONSTANT across every batch size and every optimization variant so all
numbers are apples-to-apples (CLAUDE.md §5). For batch size B we take the first
B entries, cycling if B > len(TEXTS).

English-only on purpose: lets the ASR round-trip WER quality gate use Whisper
cleanly. Lengths are varied (short → long) so batching/padding effects (H4) show.
"""

# Varied-length English sentences (~3 s to ~15 s of speech each).
TEXTS = [
    "Hello, this is a test of zero-shot voice cloning.",
    "The quick brown fox jumps over the lazy dog near the riverbank.",
    "Could you please tell me how to get to the central train station from here?",
    "Artificial intelligence is transforming the way we build and deploy software.",
    "She sells seashells by the seashore, and the shells she sells are surely seashells.",
    "In the beginning the universe was created; this has made a lot of people very angry.",
    "Our quarterly results exceeded expectations, driven by strong demand across every region.",
    "Please remember to bring your umbrella tomorrow, because heavy rain is expected all day.",
    "The committee reviewed the proposal carefully and decided to approve it without changes.",
    "Learning a new language opens doors to different cultures, ideas, and ways of thinking.",
    "After a long and tiring journey across the mountains, they finally reached the quiet village at dusk.",
    "Thank you for calling customer support; your call is important to us, so please stay on the line.",
    "The spacecraft slowly approached the docking port as engineers monitored every signal from the ground.",
    "On a cold winter morning, the streets were silent except for the soft sound of falling snow.",
    "Reading widely and writing often are two of the most reliable ways to sharpen one's thinking.",
    "We are pleased to announce that the new library wing will open to the public early next month.",
]

# The reference text for voice cloning. The matching ref.wav is generated once by
# tools/make_reference.py (deterministic, greedy) and committed under bench/assets/.
REF_TEXT = "A clear reference voice reading a neutral English sentence for cloning."


def get_batch(batch_size: int):
    """Return `batch_size` texts from the fixed pool (cycling if needed)."""
    return [TEXTS[i % len(TEXTS)] for i in range(batch_size)]
