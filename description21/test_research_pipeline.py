"""CPU regression checks; no datasets or pretrained weights are downloaded.

Run: python -m unittest discover -s description21 -p test_research_pipeline.py -v
Optional real Qwen checks use a randomly initialized tiny Qwen2.5-VL, not 7B.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

import train_two_pass_grounded as T
from grounded_two_pass_framework import GroundedTwoPassCollaborativeFramework, DummyTokenizer
from research_modules import SetTransformerTagAggregator
from pass1_grounding import GroundingRecord
from fusion_framework import (DescriptionGuidedScoreRouter, CrossModalContrastiveAligner,
                              SketchFusionFramework, SGIN_ATTR_ORDER)

torch.set_num_threads(1)


class ChatBuilder:
    def __call__(self, summaries, prompts, targets):
        rows, masks, labels = [], [], []
        for i, prompt in enumerate(prompts):
            prefix = [2, 3] + [10 + ord(c) % 90 for c in prompt] + [4]
            answer = [] if targets is None else [20 + ord(c) % 80 for c in targets[i]] + [1]
            rows.append(prefix + answer)
            masks.append([1] * len(prefix) + [0] * len(answer))
            labels.append([-100] * len(prefix) + answer)
        length = max(map(len, rows))
        result = {"input_ids": torch.tensor([[0] * (length - len(r)) + r for r in rows]),
                  "attention_mask": torch.tensor([[0] * (length - len(r)) + [1] * len(r) for r in rows]),
                  "score_attention_mask": torch.tensor([[0] * (length - len(r)) + r for r in masks])}
        if targets is not None:
            result["labels"] = torch.tensor([[-100] * (length - len(r)) + r for r in labels])
        return result


class CausalVLM(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.embedding = nn.Embedding(257, width)
        self.dropout = nn.Dropout(.2)
        self.proj = nn.Linear(width, width)
        self.lm_head = nn.Linear(width, 257)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, attention_mask, labels=None, **kwargs):
        active = attention_mask.unsqueeze(-1).to(inputs_embeds.dtype)
        x = self.dropout(self.proj(inputs_embeds)) * active
        hidden = x.cumsum(1) / active.cumsum(1).clamp_min(1)
        logits = self.lm_head(hidden)
        loss = None if labels is None else F.cross_entropy(
            logits[:, :-1].reshape(-1, 257), labels[:, 1:].reshape(-1), ignore_index=-100)
        return SimpleNamespace(hidden_states=(hidden,), logits=logits, loss=loss)


class TinySGIN(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layer4 = nn.Conv2d(1, 8, 1)
        self.node_types = nn.Parameter(torch.randn(1, 6, 8))
        self.aag = nn.Identity()
        self.attrs = nn.ModuleDict({name: nn.Linear(8, 4) for name in SGIN_ATTR_ORDER})
        self.total = nn.Linear(8, 1)

    def forward(self, images):
        global_feature = self.backbone.layer4(images).mean((2, 3))
        nodes = self.aag(global_feature.unsqueeze(1) + self.node_types)
        attrs = {name: self.attrs[name](nodes[:, i + 1]) for i, name in enumerate(SGIN_ATTR_ORDER)}
        return 60 + 40 * self.total(nodes[:, 0]).sigmoid(), attrs


def make_model(**kwargs):
    return GroundedTwoPassCollaborativeFramework(
        vlm_model=CausalVLM(), tokenizer=DummyTokenizer(),
        d_sgin=8, d_vl=12, d_f4=16, num_prefix_tokens=2,
        adapter_hidden_dim=16, mil_attention_dim=8,
        set_hidden_dim=16, set_num_heads=4, set_num_inds=4,
        pass2_text_batch_builder=ChatBuilder(), **kwargs)


class ResearchPipelineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_official_source_integrity(self):
        root = Path(__file__).parent / "third_party" / "set_transformer"
        manifest = json.loads((root / "UPSTREAM.json").read_text())
        for name, entry in manifest["files"].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), entry["local_sha256"])
        self.assertEqual(manifest["files"]["modules.py"]["upstream_sha256"],
                         manifest["files"]["modules.py"]["local_sha256"])

    def test_ragged_set_is_permutation_invariant_and_image_isolated(self):
        model = SetTransformerTagAggregator(12, 16, 4, 4).eval()
        features = torch.randn(7, 12, requires_grad=True)
        indices = torch.tensor([0, 1, 0, 1, 0, 1, 1])
        output, weights = model(features, indices, 2)
        permutation = torch.tensor([6, 4, 2, 0, 5, 3, 1])
        reordered, reordered_weights = model(features[permutation], indices[permutation], 2)
        torch.testing.assert_close(output, reordered, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(weights[permutation], reordered_weights, atol=1e-6, rtol=1e-5)
        first, _ = model(features[indices == 0], torch.zeros(3, dtype=torch.long), 1)
        torch.testing.assert_close(output[:1], first)
        for index in range(2):
            torch.testing.assert_close(weights[indices == index].sum(0), torch.ones(6))
        (output * torch.randn_like(output)).sum().backward()
        self.assertTrue((features.grad.norm(dim=1) > 0).all())

    def test_set_grouping_rejects_invalid_images(self):
        model = SetTransformerTagAggregator(12, 16, 4, 4)
        for indices, count in [(torch.tensor([0, 2]), 2), (torch.tensor([0, 0]), 2)]:
            with self.assertRaises(ValueError):
                model(torch.randn(2, 12), indices, count)

    def test_answers_do_not_enter_scoring_features(self):
        model = make_model().eval()
        inputs = dict(T1_text=["summary"] * 2, tag_query=["tag"] * 2,
                      sgin_f4=torch.randn(2, 16, 7, 7), graph_nodes=torch.randn(2, 6, 8),
                      sgin_scores=torch.ones(2, 5) * 3, secondary_prompt=["short", "long prompt"])
        trained = model.forward_pass2(**inputs, target_text=["positive", "negative"])
        altered = model.forward_pass2(**inputs, target_text=["completely changed answer", "x"])
        inferred = model.forward_pass2(**inputs)
        torch.testing.assert_close(trained.tag_feature, altered.tag_feature)
        torch.testing.assert_close(trained.tag_feature, inferred.tag_feature)
        with self.assertRaises(ValueError):
            model.forward_pass2(**inputs, target_text=["a", "b"], generate_text=True)

    def test_all_ablation_combinations_backward_and_save(self):
        for context in ("none", "set_transformer"):
            for aggregator in ("attention", "set_transformer"):
                model = make_model(patch_context=context, tag_aggregator=aggregator)
                features = torch.randn(5, 12, requires_grad=True)
                loss, _, scores, total, _ = model.compute_image_score_loss(
                    features, torch.tensor([0, 0, 1, 1, 1]), 2,
                    torch.ones(2, 5) * 3, torch.tensor([70., 90.]), torch.ones(2, 5) * 3)
                loss.backward()
                self.assertEqual(tuple(scores.shape), (2, 5))
                self.assertEqual(tuple(total.shape), (2,))
                self.assertTrue(torch.isfinite(features.grad).all())
                self.assertGreater(features.grad.abs().sum().item(), 0)
                clone = make_model(patch_context=context, tag_aggregator=aggregator)
                clone.load_state_dict(model.state_dict(), strict=True)

    def test_replay_matches_full_graph_with_dropout_and_variable_answers(self):
        replay, reference = make_model(), None
        reference = copy.deepcopy(replay)
        samples = [{"image_name": f"image{i}.jpg", "image_key": f"image{i}",
                    "gt_scores": torch.tensor([2., 3., 4., 3., 2.]),
                    "gt_total_score": torch.tensor(75. + 10 * i),
                    "tag_rows": [{"dimension": "结构", "tag": f"tag{j}",
                                  "prompt": "p" * (j + i + 1),
                                  "target_text": "answer" * (j + 1), "has_defect": float(j % 2)}
                                 for j in range(3)]} for i in range(2)]
        batch = T.collate_two_pass_images(samples)
        plan = T.build_tag_plan(batch)
        evidence = {"pass1_texts": ["summary"] * 2, "f4": torch.randn(2, 16, 7, 7),
                    "graph_nodes": torch.randn(2, 6, 8), "sgin_scores": torch.ones(2, 5) * 3}
        weights = {f"tag{j}": 1. for j in range(3)}
        rng = torch.get_rng_state()
        ref_optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
        reference.train()
        features, losses = [], []
        for start in range(0, 6, 2):
            prepared = T.prepare_tag_microbatch(plan, evidence, start, start + 2,
                                                torch.device("cpu"), weights, True)
            out = T.forward_grounded_two_pass(reference, prepared, train=True)
            features.append(out.tag_feature)
            losses.append(out.loss / 3)
        image_loss, *_ = reference.compute_image_score_loss(
            torch.cat(features), plan["image_indices"], 2, plan["gt_scores"],
            plan["gt_total_scores"], evidence["sgin_scores"])
        (sum(losses) + image_loss).backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.)
        ref_optimizer.step()
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        optimizer = torch.optim.SGD(replay.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        with patch.object(T, "prepare_image_evidence", return_value=evidence):
            T.train_epoch(replay, [batch], {}, {}, optimizer, scheduler, torch.device("cpu"),
                          1, 1, 2, weights, "replay", 0, verify_replay=True)
        for (name, left), (_, right) in zip(reference.named_parameters(), replay.named_parameters()):
            torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-5, msg=name)
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))

    def test_split_protocol_splits_all_before_intersection(self):
        frame = pd.DataFrame({"image_key": [f"im{i}" for i in range(100)],
                              "overall_score": [60 + (i % 4) * 5 for i in range(100)]})
        all_keys = set(frame.image_key)
        subset = {key for i, key in enumerate(frame.image_key) if i % 3}
        for fold in range(5):
            full = T.select_fold_image_keys(frame, all_keys, fold, 42, False, 10)
            partial = T.select_fold_image_keys(frame, subset, fold, 42, False, 10)
            self.assertEqual(partial, (full[0] & subset, full[1] & subset))
            self.assertFalse(partial[0] & partial[1])

    def test_teacher_fold_matching(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = str(Path(tmp) / "cache.pt")
            for checkpoint, fold, accepted in [("x_Fold020260308_133317.pth", 0, True),
                                                ("x_Fold10_best.pth", 1, False),
                                                ("x_Fold1_best.pth", 1, True)]:
                Path(cache + ".manifest.json").write_text(json.dumps({"checkpoint": checkpoint}))
                if accepted:
                    T.validate_teacher_provenance(cache, fold, False)
                else:
                    with self.assertRaises(ValueError):
                        T.validate_teacher_provenance(cache, fold, False)

    def test_cache_validation_rejects_nonfinite_or_malformed_features(self):
        records = {"im": GroundingRecord("summary", ())}
        entry = {"F4": torch.randn(16, 7, 7), "graph_nodes": torch.randn(6, 8),
                 "attr_logits": torch.randn(5, 4)}
        T.ensure_dense_patch_cache_coverage(["im"], records, {"im": entry}, 16, 8)
        bad = {**entry, "F4": torch.full((16, 7, 7), float("nan"))}
        with self.assertRaises(ValueError):
            T.ensure_dense_patch_cache_coverage(["im"], records, {"im": bad}, 16, 8)
        with self.assertRaises(ValueError):
            T.ensure_dense_patch_cache_coverage(["im"], records, {"im": entry}, 16, 12)

    def test_router_starts_exactly_from_sgin(self):
        router = DescriptionGuidedScoreRouter(12, hidden_dim=16).eval()
        attrs, total = 1 + 4 * torch.rand(3, 5), torch.tensor([60., 80., 98.])
        out = router(torch.randn(3, 12), attrs, total)
        torch.testing.assert_close(out["calibrated_attr"], attrs, atol=0, rtol=0)
        torch.testing.assert_close(out["fused_total"], total, atol=0, rtol=0)

    def test_multi_positive_alignment_is_invariant_to_duplicate_order(self):
        model = CrossModalContrastiveAligner(8, 12, proj_dim=8)
        image = torch.randn(2, 8).repeat_interleave(2, 0)
        text = torch.randn(4, 12)
        groups = torch.tensor([0, 0, 1, 1])
        permutation = torch.tensor([1, 0, 3, 2])
        torch.testing.assert_close(model(image, text, groups), model(image, text[permutation], groups))

    def test_character_rouge_and_tag_macro(self):
        self.assertEqual(T.character_rouge_l("结构合理", "结构合理"), 1.)
        self.assertEqual(T.character_rouge_l("", "有缺陷"), 0.)
        metrics = T.calculate_validation_metrics(
            np.array([[2., 3., 4., 3., 2.], [4., 4., 3., 2., 3.]]),
            np.array([[2., 3., 4., 3., 2.], [4., 4., 3., 2., 3.]]),
            np.array([70., 90.]), np.array([70., 90.]),
            np.array([-3., 3., -3., 3.]), np.array([0., 1., 0., 1.]), ["a", "a", "b", "b"])
        self.assertEqual(metrics["Val_Tag_Macro_F1"], 1.)
        self.assertEqual(metrics["Val_Tag_Macro_AUROC"], 1.)

    def test_tiny_real_qwen_lora_forward_backward_and_generation(self):
        try:
            from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
            from peft import LoraConfig, get_peft_model
        except ImportError as error:
            self.skipTest(f"Real Qwen integration needs transformers>=4.49 and peft: {error}")
        config = Qwen2_5_VLConfig(
            vocab_size=257, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
            rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
            vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                           "num_heads": 4, "out_hidden_size": 32},
            image_token_id=5, video_token_id=6, vision_start_token_id=7,
            vision_end_token_id=8, pad_token_id=0, eos_token_id=1)
        vlm = get_peft_model(Qwen2_5_VLForConditionalGeneration(config), LoraConfig(
            r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        vlm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = GroundedTwoPassCollaborativeFramework(
            vlm, DummyTokenizer(), 8, 32, 2, d_f4=16, mil_attention_dim=8,
            adapter_hidden_dim=16, set_hidden_dim=16, set_num_heads=4, set_num_inds=4,
            pass2_text_batch_builder=ChatBuilder())
        inputs = dict(T1_text=["summary"], tag_query=["tag"],
                      sgin_f4=torch.randn(1, 16, 7, 7), graph_nodes=torch.randn(1, 6, 8),
                      sgin_scores=torch.ones(1, 5) * 3, secondary_prompt=["short prompt"])
        output = model.forward_pass2(**inputs, target_text=["reference"], has_defect=torch.ones(1))
        image_loss, *_ = model.compute_image_score_loss(
            output.tag_feature, torch.zeros(1, dtype=torch.long), 1, torch.ones(1, 5) * 3,
            torch.tensor([80.]), torch.ones(1, 5) * 3)
        (output.loss + image_loss).backward()
        self.assertGreater(model.soft_prompt_adapter.fc2.weight.grad.abs().sum().item(), 0.)
        lora_gradients = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
        self.assertTrue(any(g is not None and g.abs().sum() > 0 for g in lora_gradients))
        model.eval()
        with torch.no_grad():
            trained = model.forward_pass2(**inputs, target_text=["reference"])
            inferred = model.forward_pass2(**inputs, generate_text=True, max_new_tokens=2,
                                           generation_kwargs={"do_sample": False, "use_cache": True})
        torch.testing.assert_close(trained.tag_feature, inferred.tag_feature, atol=1e-5, rtol=1e-4)
        self.assertLessEqual(inferred.generated_ids.shape[1], 2)
        options = dict(fold=0, lora_rank=2, d_sgin=8, d_f4=16, mil_attention_dim=8,
                       adapter_hidden_dim=16, num_prefix_tokens=2, patch_context="set_transformer",
                       tag_aggregator="set_transformer", set_hidden_dim=16, set_num_heads=4, set_num_inds=4)
        args = SimpleNamespace(**options)
        optimizer = torch.optim.SGD(model.parameters(), lr=.01)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        snapshot = copy.deepcopy(model.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            T.save_checkpoint(directory, model, SimpleNamespace(save_pretrained=lambda _: None),
                              optimizer, scheduler, 1, {}, args)
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.requires_grad:
                        parameter.zero_()
            T.load_checkpoint_for_evaluation(model, directory, args)
            for name, value in snapshot.items():
                torch.testing.assert_close(model.state_dict()[name], value, msg=name)
            with self.assertRaises(ValueError):
                T.load_checkpoint_for_evaluation(model, directory, SimpleNamespace(**{**options, "fold": 1}))

    def test_fusion_real_qwen_cached_grid_and_answer_free_scores(self):
        try:
            from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
        except ImportError as error:
            self.skipTest(str(error))
        config = Qwen2_5_VLConfig(
            vocab_size=257, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2,
            rope_scaling={"type": "mrope", "mrope_section": [1, 1, 2]},
            vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64,
                           "num_heads": 4, "out_hidden_size": 32, "spatial_merge_size": 2},
            image_token_id=5, video_token_id=6, vision_start_token_id=7,
            vision_end_token_id=8, pad_token_id=0, eos_token_id=1)
        model = SketchFusionFramework(
            TinySGIN(), Qwen2_5_VLForConditionalGeneration(config), d_sgin=8, d_vl=32,
            image_pad_token_id=5, prefix_token_id=0, num_tags=2, tag_hidden_dim=8,
            router_hidden=16, desc_hidden=16, contrastive_dim=8, dropout=0.).eval()
        ids = torch.tensor([[2, 7, 5, 5, 8, 10, 11, 4, 22, 23, 1]])
        labels = ids.clone()
        labels[:, :8] = -100
        batch = dict(input_ids=ids, labels=labels, attention_mask=torch.ones_like(ids),
                     scores=torch.tensor([[80., 3., 3., 3., 3., 3., 1.]]),
                     sgin_images=torch.randn(1, 1, 7, 7),
                     vision_embeds=[torch.randn(2, 32)], vision_grid_thw=torch.tensor([[1, 2, 4]]),
                     lang_ids=torch.tensor([[20, 21]]), lang_mask=torch.ones(1, 2, dtype=torch.long),
                     dim_names=["结构"])
        trained = model(batch, compute_generation=True)
        tampered = {**batch, "input_ids": ids.clone()}
        tampered["input_ids"][:, 8:] = torch.tensor([31, 32, 1])
        changed = model(tampered, compute_generation=True)
        prompt_batch = {**batch, "input_ids": ids[:, :8],
                        "labels": labels[:, :8], "attention_mask": torch.ones_like(ids[:, :8])}
        inferred = model(prompt_batch, compute_generation=False)
        torch.testing.assert_close(trained["desc_embed"], changed["desc_embed"])
        torch.testing.assert_close(trained["desc_embed"], inferred["desc_embed"], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(trained["pred_total"], inferred["pred_total"])
        generated = model.generate(prompt_batch, max_new_tokens=2, use_cache=True)
        self.assertTrue(torch.isfinite(generated).all())
        with self.assertRaises(ValueError):
            model.generate(batch, max_new_tokens=2)


if __name__ == "__main__":
    unittest.main()
