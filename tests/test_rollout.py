from dataclasses import asdict

import pytest
import torch

from early_exit.candidates import find_candidates
from early_exit.config import CandidateConfig
from early_exit.io import read_jsonl, write_jsonl
from early_exit.modeling import extract_forward_features
from early_exit.prompting import build_prompt
from early_exit.rollout import (_assemble_rollout, _force_batch, _generate_batch,
                                collect_jsonl, trim_generated)

ITEM = dict(question_id="g0", question="How many?", answer="Natalia sold 48/2 = 24 clips.\n#### 72")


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
    assert len(scripted.calls[1]) == 2
    for context, point in zip(scripted.calls[1], first["candidates"], strict=True):
        t = point["token_index"]
        assert context == first["prompt_token_ids"] + first["generated_token_ids"][:t] + first["suffix_token_ids"]
        assert tok.decode(first["generated_token_ids"][:t]) == first["reasoning"][:point["char_end"]]
        assert context.count(tok.bos_token_id) == 1
    assert second["candidates"] == [] and "Wait" in second["final_segment"]
    assert second["generated_length"] < first["generated_length"]
    for row in (first, second):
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
def test_no_final_region_never_grades_draft(termination, tok, cfg):
    prompt, ids = build_prompt("?", tok, cfg)
    output = tok.encode(r"draft: \boxed{72}")
    if termination == "eos":
        output.append(tok.eos_token_id)
    row = _assemble_rollout(ITEM, prompt, ids, (output, termination), tok, cfg)
    assert not row["full_correct"] and not row["full_answer"]
    assert row["full_status"] == ("truncated" if termination == "max_new_tokens" else "parse_failed")


def test_exact_budgets_share_only_coincident_generations(tok, cfg, scripted):
    prompt, ids = build_prompt("?", tok, cfg)
    output = tok.encode(" " * 252 + "Wait" + " " * 300 + "</think>72") + [tok.eos_token_id]
    row = _assemble_rollout(ITEM, prompt, ids, (output, "eos"), tok, cfg)
    _force_batch([row], scripted, tok, cfg)
    assert [x["token_index"] for x in row["fixed_answers"]] == [256, 512]
    assert [x["token_index"] for x in row["forced_answers"]] == [256]
    assert len(scripted.calls[0]) == 2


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


def test_truncated_forced_not_counted_correct(tok, cfg, scripted):
    prompt, ids = build_prompt("?", tok, cfg)
    output = tok.encode(r"Wait</think>\boxed{72}") + [tok.eos_token_id]
    row = _assemble_rollout(ITEM, prompt, ids, (output, "eos"), tok, cfg)
    cfg.generation.exit_max_new_tokens = 2
    _force_batch([row], scripted, tok, cfg)
    item = row["forced_answers"][0]
    assert item["truncated"] and not item["correct"] and item["status"] == "truncated"
    assert item["generated_length"] == 2 and item["answer_text"] == "71"
