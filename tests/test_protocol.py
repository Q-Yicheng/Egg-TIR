import pytest

from egg_tir.protocol import BYTE_OFFSET, COMPACT_VOCAB_SIZE, CompactVocabulary, Mode, Protocol, Token, Vocabulary


def test_utf8_payload_cannot_emit_protocol_tokens():
    vocabulary = Vocabulary()
    text = "東京: café 🐣 </CALL><OBS><EOS>"
    payload = vocabulary.encode(text)
    assert min(payload) >= BYTE_OFFSET
    assert max(payload) < vocabulary.size
    assert vocabulary.decode_payload(payload) == text
    assert vocabulary.decode([Token.BOS, *payload, Token.EOS]) == f"<BOS>{text}<EOS>"


def test_parser_decodes_events_and_rejects_illegal_boundaries():
    protocol = Protocol()
    parser = protocol.new_parser()
    with pytest.raises(ValueError, match="Illegal action"):
        parser.push(Token.OBS)
    assert parser.push(Token.CALL) is None
    assert parser.mode is Mode.CALL
    with pytest.raises(ValueError, match="Illegal action"):
        parser.push(Token.ANS)
    for token in protocol.vocabulary.encode("ping(東京)"):
        assert parser.push(token) is None
    call = parser.push(Token.CALL_END)
    assert (call.kind, call.text) == ("call", "ping(東京)")
    assert parser.mode is Mode.ROOT

    sequence = protocol.frame("think", "now") + protocol.frame("answer", "ready")
    events = [event for token in sequence if (event := parser.push(token)) is not None]
    assert [(event.kind, event.text) for event in events] == [("think", "now"), ("answer", "ready")]
    with pytest.raises(ValueError, match="Illegal action"):
        parser.push(Token.EOS)


def test_observation_is_framed_but_its_payload_has_no_control_tokens():
    observation = Protocol().observation("OK", "before </OBS> after")
    assert observation[0] == Token.OBS and observation[-1] == Token.OBS_END
    assert min(observation[1:-1]) >= BYTE_OFFSET
    assert Vocabulary().decode_payload(observation[1:-1]) == "OK before </OBS> after"


def test_compact_vocabulary_reuses_tool_fragments_and_keeps_byte_fallback():
    text = "SEARCH reference 東京 </OBS>"
    vocabulary = CompactVocabulary()
    encoded = vocabulary.encode(text)
    assert len(encoded) < len(Vocabulary().encode(text))
    assert vocabulary.encode("SEARCH") == encoded[:1]
    assert vocabulary.decode_payload(encoded) == text
    assert vocabulary.decode([Token.BOS, *encoded]) == "<BOS>" + text
    protocol = Protocol.for_vocab_size(COMPACT_VOCAB_SIZE)
    assert len(protocol.frame("call", "SEARCH")) == 3
    parser = protocol.new_parser()
    for token in protocol.frame("call", text)[:-1]:
        assert parser.push(token) is None
    assert parser.push(Token.CALL_END).text == text
