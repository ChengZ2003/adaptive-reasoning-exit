from dataclasses import asdict

import pytest
import torch
from transformers.generation.stopping_criteria import StoppingCriteriaList

from early_exit.candidates import find_candidates
from early_exit.config import CandidateConfig
from early_exit.io import read_jsonl, write_jsonl
from early_exit.modeling import extract_batch_features, extract_forward_features, model_dtype
from early_exit.prompting import build_prompt
from early_exit.rollout import (_AnswerBoxStoppingCriteria, _assemble_rollout, _force_batch,
                                _generate_batch, _raw_generation_row, answer_box_audit, collect_jsonl,
                                first_complete_box_token_count, trim_generated)

ITEM = dict(question_id="g0", question="How many?", answer="Natalia sold 48/2 = 24 clips.\n#### 72")


@pytest.mark.parametrize("cuda,native,expected", [(False, False, torch.float32),
                                                 (True, False, torch.float16),
                                                 (True, True, torch.bfloat16)])
def test_bfloat16_requires_native_support(monkeypatch, cuda, native, expected):
    def supports(*, including_emulation=True):
        assert cuda and including_emulation is False
        return native

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", supports)
    assert model_dtype("bfloat16") == expected
    assert model_dtype("float32") == torch.float32


def test_template_single_bos_and_exact_continuations(tok, cfg, scripted, tmp_path, monkeypatch):
    monkeypatch.setattr("early_exit.rollout.load_causal_lm", lambda g: (tok, scripted))
    source, out = tmp_path / "input", tmp_path / "cache"
    write_jsonl(source, [ITEM, {**ITEM, "question_id": "g1", "question": "no cues, longer prompt"}])
    assert collect_jsonl(source, out, cfg) == 2
    first, second = list(read_jsonl(out))
    assert first["prompt_token_ids"].count(tok.bos_token_id) == 1
    assert first["prompt_token_ids"] == scripted.calls[0][0]
    assert first["reference_answer"] == "72" and first["raw_reference"] == ITEM["answer"]
    assert first["full_correct"] and first["full_status"] == "correct"
    assert [x["correct"] for x in first["forced_answers"]] == [False, True]
    assert first["forced_answers"][1]["answer_text"] == "72}"
    assert len(scripted.calls[1]) == 4
    for context, point in zip(scripted.calls[1][:2], first["candidates"], strict=True):
        t = point["token_index"]
        assert context == first["prompt_token_ids"] + first["generated_token_ids"][:t] + first["suffix_token_ids"]
        assert tok.decode(first["generated_token_ids"][:t]) == first["reasoning"][:point["char_end"]]
        assert context.count(tok.bos_token_id) == 1
    assert second["candidates"] == [] and "Wait" in second["final_segment"]
    assert second["generated_length"] < first["generated_length"]
    assert first["full_short_correct"] and first["full_short_answer"] == "72"
    assert second["full_correct"] and second["full_short_status"] == "incorrect"
    for row, context in zip((first, second), scripted.calls[1][2:], strict=True):
        t = row["reasoning_token_count"]
        assert row["full_short_applicable"] and row["full_short_generated_length"] == 3
        assert row["full_short_raw_generated_length"] == 4
        assert context == row["prompt_token_ids"] + row["generated_token_ids"][:t] + row["suffix_token_ids"]
        assert tok.decode(context).count("</think>") == 1
        assert row["generated_length"] == row["reasoning_token_count"] + row["final_answer_token_count"] + 2
        assert row["termination_reason"] == "eos" and not row["truncated"]


def test_mixed_lengths_eos_pad_same_and_list(cfg, tiny, tok, monkeypatch):
    assert trim_generated([3, 4, 1, 1], 1, 4) == ([3, 4, 1], "eos")
    assert trim_generated([2, 3, 4], [4, 1], 3) == ([2, 3, 4], "eos")
    cfg.generation.max_new_tokens = 3
    tiny.generation_config.eos_token_id = [1, 9]

    def generate(input_ids, attention_mask, **kwargs):
        assert attention_mask.tolist() == [[0, 1], [1, 1]]
        return torch.cat([input_ids, torch.tensor([[7, 9, 1], [3, 6, 7]])], 1)

    monkeypatch.setattr(tiny, "generate", generate)
    assert _generate_batch(tiny, tok, [[3], [4, 5]], cfg) == [([7, 9], "eos"), ([3, 6, 7], "max_new_tokens")]


@pytest.mark.parametrize("termination", ["max_new_tokens", "eos"])
def test_no_final_region_never_grades_draft(termination, tok, cfg, scripted):
    prompt, ids = build_prompt("?", tok, cfg)
    output = tok.encode(r"draft: \boxed{72}")
    if termination == "eos":
        output.append(tok.eos_token_id)
    row = _assemble_rollout(ITEM, prompt, ids, (output, termination), tok, cfg)
    assert not row["full_correct"] and not row["full_answer"]
    assert row["full_status"] == ("truncated" if termination == "max_new_tokens" else "parse_failed")
    _force_batch([row], scripted, tok, cfg)
    assert not scripted.calls and not row["full_short_applicable"]
    assert row["full_short_answer"] is row["full_short_correct"] is row["full_short_status"] is None
    assert row["full_short_generated_length"] is None


def test_exact_budgets_share_only_coincident_generations(tok, cfg, scripted):
    prompt, ids = build_prompt("?", tok, cfg)
    output = tok.encode(" " * 252 + "Wait" + " " * 300 + "</think>72") + [tok.eos_token_id]
    row = _assemble_rollout(ITEM, prompt, ids, (output, "eos"), tok, cfg)
    _force_batch([row], scripted, tok, cfg)
    assert [x["token_index"] for x in row["fixed_answers"]] == [256, 512]
    assert [x["token_index"] for x in row["forced_answers"]] == [256]
    assert len(scripted.calls[0]) == 3


def test_full_short_shares_end_with_custom_budget_and_natural_candidate(tok, cfg, scripted):
    cfg.fixed_budgets = [4, 10]
    prompt, ids = build_prompt("?", tok, cfg)
    output = tok.encode("Wait</think> unfinished")
    row = _assemble_rollout(ITEM, prompt, ids, (output, "max_new_tokens"), tok, cfg)
    _force_batch([row], scripted, tok, cfg)
    assert row["truncated"] and row["full_short_applicable"] and row["fixed_budgets"] == [4, 10]
    assert scripted.calls == [[ids + output[:4] + row["suffix_token_ids"]]]
    fixed, = row["fixed_answers"]
    natural, = row["forced_answers"]
    assert fixed["budget"] == natural["token_index"] == 4
    assert fixed["generated_token_ids"] == natural["generated_token_ids"] == row["full_short_generated_token_ids"]


def test_immediate_close_is_applicable_without_any_candidates(tok, cfg, scripted):
    prompt, ids = build_prompt("?", tok, cfg)
    output = tok.encode("</think>72") + [tok.eos_token_id]
    row = _assemble_rollout(ITEM, prompt, ids, (output, "eos"), tok, cfg)
    _force_batch([row], scripted, tok, cfg)
    assert scripted.calls == [[ids + row["suffix_token_ids"]]]
    assert row["full_short_applicable"] and row["full_short_status"] == "incorrect"
    assert not row["forced_answers"] and not row["fixed_answers"]


def test_online_spacing_and_utf8(tok):
    text = "中 So so " + ("Wait! " * 220)
    ids = tok.encode(text)
    settings = asdict(CandidateConfig())
    points = find_candidates(text, tok, token_ids=ids, **settings)
    assert len(points) == 5 and points[0].token_index >= 96 and points[-1].token_index >= 1088
    for point in points:
        prefix_ids = ids[:point.token_index]
        assert find_candidates(tok.decode(prefix_ids), tok, token_ids=prefix_ids, **settings)[-1] == point


def test_forward_matches_prefix_next_token(tiny):
    ids = [3, 10, 2, 4, 5, 7, 8, 8, 9]
    positions = [3, 6]
    vectors, entropy = extract_forward_features(tiny, ids, positions)
    assert vectors.shape == (2, 4, 16) and vectors.dtype == torch.float16
    for k, pos in enumerate(positions):
        with torch.no_grad():
            ref = tiny(torch.tensor([ids[:pos + 1]]), output_hidden_states=True)
        target = torch.stack([h[0, -1] for h in ref.hidden_states[1:]])
        torch.testing.assert_close(vectors[k].float(), target, atol=1e-3, rtol=1e-3)
        expected = torch.distributions.Categorical(logits=ref.logits[0, -1]).entropy()
        assert entropy[k] == pytest.approx(expected.item(), abs=2e-6)


def test_batched_features_match_individual_mixed_length_forwards(tiny):
    inputs = [([3, 1, 9], [1]), ([3, 10, 2, 4, 5, 7, 8, 8, 9], [3, 6])]
    batch = extract_batch_features(tiny, inputs)
    for (vectors, entropy), (ids, positions) in zip(batch, inputs, strict=True):
        ref, expected = extract_forward_features(tiny, ids, positions)
        torch.testing.assert_close(vectors, ref, atol=1e-3, rtol=1e-3)
        assert vectors.untyped_storage().nbytes() == vectors.numel() * vectors.element_size()
        assert entropy == pytest.approx(expected, abs=2e-6)


def test_real_tiny_generate_batch_matches_single_and_seeded_resume(tmp_path, cfg, tok, tiny, monkeypatch):
    # Use actual transformers.generate, with the CPU random Qwen2 fixture.
    cfg.generation.max_new_tokens = 6
    cfg.generation.exit_max_new_tokens = 3
    prompts = [build_prompt(q, tok, cfg)[1] for q in ("?", "A longer question?")]
    batch = _generate_batch(tiny, tok, prompts, cfg)
    assert batch == [_generate_batch(tiny, tok, [p], cfg)[0] for p in prompts]
    cfg.generation.temperature = .6
    monkeypatch.setattr("early_exit.rollout.load_causal_lm", lambda g: (tok, tiny))
    source, first, resumed = [tmp_path / f"{name}.jsonl" for name in ("source", "first", "resumed")]
    write_jsonl(source, [ITEM, dict(ITEM, question_id="g1", question="longer")])
    collect_jsonl(source, first, cfg)
    collect_jsonl(source, resumed, cfg, limit=1)
    collect_jsonl(source, resumed, cfg)
    assert list(read_jsonl(first)) == list(read_jsonl(resumed))


def test_resume_checks_actual_dtype_before_writing_or_generating(tmp_path, cfg, tok, scripted, monkeypatch):
    monkeypatch.setattr("early_exit.rollout.load_causal_lm", lambda g: (tok, scripted))
    source, out = tmp_path / "source", tmp_path / "rollouts"
    config = tmp_path / "rollouts.config.json"
    write_jsonl(source, [ITEM, dict(ITEM, question_id="g1")])
    scripted.half()
    assert collect_jsonl(source, out, cfg, limit=1) == 1
    original = out.read_bytes(), config.read_bytes()
    scripted.calls.clear()
    scripted.bfloat16()
    cfg.probe.epochs += 1  # Same rollout key, but a premature config write would be visible.
    with pytest.raises(ValueError, match="dtype"):
        collect_jsonl(source, out, cfg)
    assert not scripted.calls and (out.read_bytes(), config.read_bytes()) == original
    scripted.half()
    assert collect_jsonl(source, out, cfg) == 1
    assert [row["model_dtype"] for row in read_jsonl(out)] == ["torch.float16"] * 2


@pytest.mark.parametrize("dtype", ["torch.bfloat16", None])
def test_resume_validates_every_cached_rollout(tmp_path, cfg, tok, scripted, monkeypatch, dtype):
    monkeypatch.setattr("early_exit.rollout.load_causal_lm", lambda g: (tok, scripted))
    source, out = tmp_path / "source", tmp_path / "rollouts"
    write_jsonl(source, [dict(ITEM, question_id=str(i)) for i in range(3)])
    collect_jsonl(source, out, cfg, limit=2)
    rows = list(read_jsonl(out))
    rows[1]["model_dtype"] = dtype
    write_jsonl(out, rows)
    before = out.read_bytes()
    scripted.calls.clear()
    with pytest.raises(ValueError, match="dtype"):
        collect_jsonl(source, out, cfg)
    assert not scripted.calls and out.read_bytes() == before


def test_truncated_forced_not_counted_correct(tok, cfg, scripted):
    prompt, ids = build_prompt("?", tok, cfg)
    output = tok.encode(r"Wait</think>\boxed{72}") + [tok.eos_token_id]
    row = _assemble_rollout(ITEM, prompt, ids, (output, "eos"), tok, cfg)
    cfg.generation.exit_max_new_tokens = 2
    _force_batch([row], scripted, tok, cfg)
    item = row["forced_answers"][0]
    assert item["truncated"] and not item["correct"] and item["status"] == "truncated"
    assert item["generated_length"] == 2 and item["answer_text"] == "71"
    assert row["full_short_status"] == "truncated" and not row["full_short_correct"]
    assert row["full_short_generated_token_ids"] == item["generated_token_ids"]


def test_answer_box_parser_handles_nested_and_escaped_braces(tok):
    examples = [
        (r"42}", 3),
        (r"\\frac{1}{2}}", None),
        (r"\\frac{1}{2}} trailing", None),
        (r"\{literal\} }", None),
        (r"\\{literal\\} }", None),
    ]
    for text, expected in examples:
        ids = tok.encode(text, add_special_tokens=False)
        count = first_complete_box_token_count(tok, ids)
        if expected is None:
            assert count is not None
            assert tok.decode(ids[:count], skip_special_tokens=False,
                              clean_up_tokenization_spaces=False).endswith("}")
        else:
            assert count == expected


def test_answer_box_audit_trims_cost_but_keeps_raw_generation(tok):
    ids = tok.encode(r"42}\n\nextra", add_special_tokens=False)
    audit = answer_box_audit(tok, ids, "max_new_tokens")
    assert audit["answer_box_closed"] and audit["generated_length"] < audit["raw_generated_length"]
    assert audit["truncated"] is False
    assert audit["raw_termination_reason"] == "max_new_tokens"
    assert audit["effective_termination_reason"] == "answer_box"


def test_unclosed_answer_box_within_forced_budget_stays_truncated(tok):
    ids = tok.encode("x" * 64, add_special_tokens=False)
    audit = answer_box_audit(tok, ids, "max_new_tokens")
    assert not audit["answer_box_closed"]
    assert audit["generated_length"] == audit["raw_generated_length"] == 64
    assert audit["effective_termination_reason"] == "max_new_tokens"
    assert audit["truncated"]


def test_raw_generation_keeps_eos_for_auditing_but_effective_cost_stops_at_box(tok):
    ids = tok.encode("42}", add_special_tokens=False) + [tok.eos_token_id]
    effective, reason = _raw_generation_row(ids, tok, tok.eos_token_id, 64, True)
    audit = answer_box_audit(tok, effective, reason)
    assert reason == "eos"
    assert audit["raw_generated_length"] == 4
    assert audit["generated_length"] == 3
    assert audit["effective_termination_reason"] == "answer_box"


def test_online_answer_box_stop_wins_over_immediate_pad_eos(tok):
    criterion = _AnswerBoxStoppingCriteria(tok, 2)
    closed = tok.encode("42}", add_special_tokens=False)
    row = torch.tensor([[0, 0] + closed + [tok.eos_token_id]])
    assert criterion(row, None).tolist() == [True]
    assert criterion.stop_lengths == {0: len(closed)}
    raw, reason = _raw_generation_row(row[0, 2:].tolist(), tok, tok.eos_token_id, 64, True,
                                      criterion.stop_lengths[0])
    assert raw == closed and reason == "answer_box"


def test_forced_generation_installs_per_sequence_stop_only_forced(tok, cfg, tiny, monkeypatch):
    calls = []

    def generate(input_ids, attention_mask, **kwargs):
        calls.append(kwargs)
        response = tok.encode("42}", add_special_tokens=False) + [tok.eos_token_id]
        return torch.cat([input_ids, torch.tensor([response] * input_ids.shape[0])], dim=1)

    monkeypatch.setattr(tiny, "generate", generate)
    prompt = [[tok.bos_token_id]]
    _generate_batch(tiny, tok, prompt, cfg, forced=False)
    _generate_batch(tiny, tok, prompt, cfg, forced=True, return_audit=True)
    assert "stopping_criteria" not in calls[0]
    assert isinstance(calls[1]["stopping_criteria"], StoppingCriteriaList)
    assert len(calls[1]["stopping_criteria"]) == 1


def test_answer_box_stopping_is_per_sequence(tok):
    criterion = _AnswerBoxStoppingCriteria(tok, 2)
    closed = tok.encode(r"42}", add_special_tokens=False)
    open_box = tok.encode(r"42", add_special_tokens=False)
    width = max(len(closed), len(open_box))
    rows = [[0, 0] + closed + [tok.pad_token_id] * (width - len(closed)),
            [0, 0] + open_box + [tok.pad_token_id] * (width - len(open_box))]
    result = criterion(torch.tensor(rows), None)
    assert result.tolist() == [True, False]
