from satyameter.verification.nli import NLIScores
from satyameter.verification.textcnn import (
    HYPOTHESIS_TOKEN,
    PAD_TOKEN,
    PREMISE_TOKEN,
    UNK_TOKEN,
    encode_pair,
    tokenize_pair,
)


def test_pair_tokenizer_separates_premise_and_hypothesis():
    tokens = tokenize_pair("A cat sits.", "The animal is sitting.")
    assert tokens[0] == PREMISE_TOKEN
    assert HYPOTHESIS_TOKEN in tokens


def test_encode_pair_uses_unknown_and_padding_ids():
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, PREMISE_TOKEN: 2, HYPOTHESIS_TOKEN: 3, "cat": 4}
    ids = encode_pair("cat", "unknown token", vocab, max_length=12)
    assert len(ids) == 12
    assert ids[0] == 2
    assert 1 in ids
    assert ids[-1] == 0


def test_encode_pair_preserves_hypothesis_after_a_long_premise():
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, PREMISE_TOKEN: 2, HYPOTHESIS_TOKEN: 3,
             "premise": 4, "claim": 5, "target": 6}
    ids = encode_pair("premise " * 300, "claim target", vocab, max_length=24)
    assert len(ids) == 24
    assert ids[0] == vocab[PREMISE_TOKEN]
    assert vocab[HYPOTHESIS_TOKEN] in ids
    assert vocab["claim"] in ids and vocab["target"] in ids
    assert ids.index(vocab[HYPOTHESIS_TOKEN]) < len(ids) - 2


def test_textcnn_network_returns_three_class_logits():
    import torch
    from satyameter.verification.textcnn_network import TextCNNNetwork

    model = TextCNNNetwork(vocab_size=50, embedding_dim=16, num_filters=8)
    logits = model(torch.randint(0, 50, (4, 32)))
    assert tuple(logits.shape) == (4, 3)


class FakeVerifier:
    def __init__(self, score, available=True):
        self.score = score
        self.available = available
        self.calls = 0

    def predict(self, pairs):
        self.calls += 1
        return [self.score for _ in pairs]


def test_textcnn_checkpoint_loads_and_predicts(tmp_path):
    import json
    import torch
    from satyameter.verification.textcnn import TextCNN
    from satyameter.verification.textcnn_network import TextCNNNetwork

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, PREMISE_TOKEN: 2, HYPOTHESIS_TOKEN: 3, "fact": 4}
    vocab_path = tmp_path / "textcnn_vocab.json"
    checkpoint_path = tmp_path / "textcnn_nli.pt"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    network = TextCNNNetwork(vocab_size=len(vocab), embedding_dim=8, num_filters=4)
    torch.save(
        {
            "state_dict": network.state_dict(),
            "config": {
                "max_length": 24,
                "encoding_version": 2,
                "embedding_dim": 8,
                "num_filters": 4,
                "kernel_sizes": [2, 3, 4, 5],
                "dropout": 0.35,
            },
        },
        checkpoint_path,
    )
    verifier = TextCNN(checkpoint_path, vocab_path, cpu_threads=1)
    scores = verifier.predict([("A fact is here.", "This is a fact.")])
    assert len(scores) == 1
    assert abs(scores[0].entailment + scores[0].contradiction + scores[0].neutral - 1.0) < 1e-5


def test_legacy_textcnn_checkpoint_is_rejected_safely(tmp_path):
    import json
    import torch
    from satyameter.verification.textcnn import TextCNN
    from satyameter.verification.textcnn_network import TextCNNNetwork

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, PREMISE_TOKEN: 2, HYPOTHESIS_TOKEN: 3}
    vocab_path = tmp_path / "textcnn_vocab.json"
    checkpoint_path = tmp_path / "textcnn_nli.pt"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    network = TextCNNNetwork(vocab_size=len(vocab), embedding_dim=8, num_filters=4)
    torch.save({"state_dict": network.state_dict(), "config": {"max_length": 24}}, checkpoint_path)

    verifier = TextCNN(checkpoint_path, vocab_path, cpu_threads=1)
    assert verifier.available is False
    assert "older pair encoder" in verifier.compatibility_message


def test_textcnn_rejects_checkpoint_vocab_dimension_mismatch(tmp_path):
    import json
    import torch
    from satyameter.verification.textcnn import TextCNN
    from satyameter.verification.textcnn_network import TextCNNNetwork

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, PREMISE_TOKEN: 2, HYPOTHESIS_TOKEN: 3}
    vocab_path = tmp_path / "textcnn_vocab.json"
    checkpoint_path = tmp_path / "textcnn_nli.pt"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")
    network = TextCNNNetwork(vocab_size=8, embedding_dim=8, num_filters=4)
    torch.save(
        {
            "state_dict": network.state_dict(),
            "config": {
                "max_length": 24, "encoding_version": 2, "embedding_dim": 8,
                "num_filters": 4, "kernel_sizes": [2, 3, 4, 5],
                "dropout": 0.35,
                "label_order": ["entailment", "neutral", "contradiction"],
            },
        },
        checkpoint_path,
    )
    verifier = TextCNN(checkpoint_path, vocab_path, cpu_threads=1)
    assert verifier.available is False
    assert "dimensions do not match" in verifier.compatibility_message
