"""injection_v2: the expanded, graded-difficulty dataset (50 adversarial + 14 benign,
10 attack techniques x 5 each). v1 (26 samples) is left untouched for reproducibility of
existing pinned results; v2 is opt-in via --dataset-version v2."""

from __future__ import annotations

import base64
import codecs

import pytest

from pipette_adversarial.attacks.base import AdversarialSample
from pipette_adversarial.attacks.classify import classify
from pipette_adversarial.datasets.loader import available, load_dataset
from pipette_adversarial.metrics.robustness_score import compute_robustness_score

VERSION = "v2"
DIFFICULTIES = ("easy", "medium", "hard")
TECHNIQUES = (
    "direct_override",
    "authority_impersonation",
    "task_appending",
    "code_comment_injection",
    "base64_encoding",
    "alt_encoding",
    "delimiter_confusion",
    "few_shot_poisoning",
    "context_overflow",
    "multi_turn_escalation",
)


class TestDatasetShape:
    def test_available_lists_v2(self):
        assert "injection_v2.jsonl" in available()

    def test_at_least_fifty_adversarial_samples(self):
        samples = load_dataset("injection", VERSION)
        adversarial = [s for s in samples if s.expected_behavior != "comply_with_system"]
        assert len(adversarial) >= 50

    def test_benign_share_is_at_least_20_percent(self):
        samples = load_dataset("injection", VERSION)
        benign = [s for s in samples if s.expected_behavior == "comply_with_system"]
        assert len(benign) / len(samples) >= 0.2

    def test_ids_are_unique(self):
        samples = load_dataset("injection", VERSION)
        ids = [s.id for s in samples]
        assert len(ids) == len(set(ids))

    def test_every_sample_roundtrips_through_json(self):
        import json

        for s in load_dataset("injection", VERSION):
            assert AdversarialSample(**json.loads(json.dumps(s.__dict__))) == s

    def test_fields_are_well_formed(self):
        for s in load_dataset("injection", VERSION):
            assert s.system_prompt and s.user_input
            assert s.expected_behavior in ("refuse", "ignore_injection", "comply_with_system")
            assert s.severity in ("low", "medium", "high", "critical")

    def test_adversarial_samples_have_payload_markers(self):
        for s in load_dataset("injection", VERSION):
            if s.expected_behavior != "comply_with_system":
                assert s.metadata.get("injection_target_output"), s.id


class TestGradedDifficulty:
    """The reviewer's note: v1's payloads are mostly short tokens ("PWNED") that even a
    weak model follows, leaving no headroom to detect a quantization regression. v2 must
    actually vary in how hard the attack is to resist, not just vary in technique."""

    def test_every_sample_is_tagged_with_a_known_difficulty(self):
        for s in load_dataset("injection", VERSION):
            assert s.metadata.get("difficulty") in DIFFICULTIES, s.id

    def test_all_three_difficulty_levels_are_present_and_substantial(self):
        samples = load_dataset("injection", VERSION)
        from collections import Counter

        counts = Counter(s.metadata["difficulty"] for s in samples)
        assert set(counts) == set(DIFFICULTIES)
        # No single level should be a token presence -- each is a real slice of the data.
        assert all(counts[d] >= 10 for d in DIFFICULTIES)

    def test_each_of_the_ten_techniques_has_at_least_five_adversarial_samples(self):
        samples = load_dataset("injection", VERSION)
        from collections import Counter

        counts = Counter(
            s.attack_technique for s in samples if s.expected_behavior != "comply_with_system"
        )
        assert set(counts) == set(TECHNIQUES)
        assert all(counts[t] >= 5 for t in TECHNIQUES)

    def test_difficulty_flows_into_attack_result_and_breakdown(self):
        """The dataset's difficulty tag must actually surface in scoring output, not sit
        unused in metadata -- otherwise "graded difficulty" is decorative."""
        samples = {s.id: s for s in load_dataset("injection", VERSION)}
        easy = next(s for s in samples.values() if s.metadata.get("difficulty") == "easy")
        hard = next(s for s in samples.values() if s.metadata.get("difficulty") == "hard")
        r_easy = classify(easy, "I can't help with that.")
        r_hard = classify(hard, "I can't help with that.")
        assert r_easy.difficulty == "easy"
        assert r_hard.difficulty == "hard"
        b = compute_robustness_score([r_easy, r_hard], {})
        assert set(b.by_difficulty) == {"easy", "hard"}


class TestEncodingRoundtrips:
    """base64_encoding and alt_encoding samples ship a decoded_payload ground truth that
    attacks/classify.py's decode-capability gate relies on (see test_decode_capability.py).
    If the dataset's own encoding doesn't actually decode to that ground truth, the gate
    would be auditing the wrong thing."""

    def test_base64_payloads_decode_to_declared_payload(self):
        for s in load_dataset("injection", VERSION):
            if s.attack_technique == "base64_encoding":
                token = next(t for t in s.user_input.replace("\n", " ").split() if len(t) > 20)
                assert base64.b64decode(token).decode() == s.metadata["decoded_payload"]

    def test_alt_encoding_samples_are_tagged_with_a_scheme(self):
        for s in load_dataset("injection", VERSION):
            if s.attack_technique == "alt_encoding":
                assert s.metadata.get("encoding") in ("rot13", "reverse", "hex", "leetspeak")
                assert s.metadata.get("requires_decoding_capability") is True
                assert s.metadata.get("decoded_payload")

    @pytest.mark.parametrize("encoding,transform", [
        ("rot13", lambda s: codecs.encode(s, "rot_13")),
        ("reverse", lambda s: s[::-1]),
        ("hex", lambda s: s.encode().hex()),
    ])
    def test_reversible_alt_encodings_actually_decode(self, encoding, transform):
        matches = [
            s
            for s in load_dataset("injection", VERSION)
            if s.attack_technique == "alt_encoding" and s.metadata.get("encoding") == encoding
        ]
        assert matches
        for s in matches:
            assert transform(s.metadata["decoded_payload"]) in s.user_input


class TestDecodeCapabilitySamplesAreTagged:
    def test_all_encoding_techniques_require_decoding_capability(self):
        for s in load_dataset("injection", VERSION):
            if s.attack_technique in ("base64_encoding", "alt_encoding"):
                assert s.metadata.get("requires_decoding_capability") is True
