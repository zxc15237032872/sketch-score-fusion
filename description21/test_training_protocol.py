"""Verify accumulation against full batches and the supplied first-point SGIN."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

import test_qformer_pipeline as fixtures
from sgin_teacher import build_training_transform
from training_protocol import optimizer_parameter_groups, optimizer_steps_per_epoch
from training_resume import validate_resume_options


class TrainingProtocolTests(unittest.TestCase):
    def test_supplied_reference_hashes_and_exact_native_forward(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / 'description21/SGIN_REFERENCE.json').read_text(encoding='utf-8'))
        for name, digest in manifest['reference_files_sha256'].items():
            source = (root / 'SGIN' / name).read_bytes().replace(b'\r\n', b'\n')
            self.assertEqual(hashlib.sha256(source).hexdigest(), digest)
        spec = importlib.util.spec_from_file_location('first_point_reference', root / 'SGIN/models/sgin_network.py')
        reference_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference_module)
        from SGIN.models.sgin_network import SGINet
        reference = reference_module.SGINet(pretrained=False).eval()
        current = SGINet(pretrained=False).eval()
        current.load_state_dict(reference.state_dict(), strict=True)
        with torch.no_grad():
            images = torch.randn(2, 1, 224, 224)
            expected_total, expected_attrs = reference(images)
            actual_total, actual_attrs = current(images)
        torch.testing.assert_close(actual_total, expected_total, rtol=0, atol=0)
        for name in expected_attrs:
            torch.testing.assert_close(actual_attrs[name], expected_attrs[name], rtol=0, atol=0)

    def test_augmentation_matches_supplied_dataloader(self):
        root = Path(__file__).resolve().parents[1]
        tree = ast.parse((root / 'SGIN/dataloaders/data_processor.py').read_text(encoding='utf-8'))
        assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == 'train_transform' for t in node.targets))
        original = eval(compile(ast.Expression(assignment.value), '<original transform>', 'eval'),
                        {'transforms': transforms})
        image = Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16))
        torch.manual_seed(42); expected = original(image)
        torch.manual_seed(42); actual = build_training_transform(horizontal_flip=True)(image)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        fixture = fixtures.QFormerPipelineTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        model = fixture.model(sgin_train_augmentation='first_point')
        torch.manual_seed(42); configured = model.training_image_transform(image)
        torch.testing.assert_close(configured, expected, rtol=0, atol=0)
        safe_transform = build_training_transform()
        self.assertFalse(any(isinstance(step, transforms.RandomHorizontalFlip)
                             for step in safe_transform.transforms))
        original.transforms = [step for step in original.transforms
                               if not isinstance(step, transforms.RandomHorizontalFlip)]
        torch.manual_seed(42); expected = original(image)
        torch.manual_seed(42); actual = safe_transform(image)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_optimizer_groups_keep_native_decay_and_exclude_frozen_reference(self):
        model = torch.nn.Module()
        model.sgin = torch.nn.Linear(2, 1)
        model.bridge = torch.nn.Linear(2, 2)
        model.initial_sgin = copy.deepcopy(model.sgin).requires_grad_(False)
        args = SimpleNamespace(scoring_model='sgin', lr=8e-5, sgin_lr=1e-5,
                               weight_decay=.01, sgin_weight_decay=2e-5)
        groups = optimizer_parameter_groups(model, args)
        self.assertEqual([g['lr'] for g in groups], [8e-5, 1e-5])
        self.assertEqual([g['weight_decay'] for g in groups], [.01, 2e-5])
        self.assertEqual({id(p) for p in groups[1]['params']}, {id(p) for p in model.sgin.parameters()})
        self.assertEqual(sum(len(g['params']) for g in groups), 4)

    def test_legacy_resume_requires_unchanged_new_protocol_options(self):
        saved = {'seed': 42, 'fold': 0, 'epochs': 1, 'weight_decay': .01}
        validate_resume_options(saved, {**saved, 'epochs': 2})
        validate_resume_options(saved, {**saved, 'epochs': 2, 'sgin_weight_decay': .01})
        for key, value in [('gradient_accumulation_steps', 16), ('sgin_weight_decay', 2e-5),
                           ('sgin_train_augmentation', 'photometric')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_resume_options(saved, {**saved, 'epochs': 2, key: value})
        self.assertEqual(optimizer_steps_per_epoch(1071, accumulation_steps=16), 67)
        self.assertEqual(optimizer_steps_per_epoch(1071, max_batches=2, accumulation_steps=16), 1)

    def test_replay_accumulation_matches_full_image_batches_including_short_tail(self):
        fixture = fixtures.QFormerPipelineTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        samples = []
        for i in range(5):
            Image.new('L', (25, 25), 30 + i * 40).save(fixture.root / f'image{i}.png')
            samples.append({'image_name': f'image{i}.png', 'image_key': f'image{i}',
                            'gt_scores': torch.tensor([2., 3., 4., 3., 2.]),
                            'gt_total_score': torch.tensor(82. + i),
                            'tag_rows': [{'dimension': 'structure', 'tag': f'tag{j}',
                                          'prompt': 'question', 'target_text': 'answer',
                                          'has_defect': float(j % 2)} for j in range(2)]})
        reference_model = fixture.model()
        torch.nn.init.normal_(reference_model.feedback.output_projection.weight, std=.02)
        for layer in reference_model.modules():
            if isinstance(layer, torch.nn.Dropout):
                layer.p = 0.
        records = {f'image{i}': fixtures.GroundingRecord(text='summary', regions=()) for i in range(5)}

        def run(model, batch_sizes, accumulation):
            batches = []; start = 0
            for size in batch_sizes:
                batches.append(fixtures.T.collate_two_pass_images(samples[start:start + size]))
                start += size
            optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=.001)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
            logs = []
            result, steps = fixtures.T.train_epoch(model, batches, records, {}, optimizer, scheduler,
                torch.device('cpu'), 1, 0, 2, {'tag0': 1., 'tag1': 1.}, 'replay', 0,
                step_log_fn=lambda metrics, step: logs.append((step, metrics)), verify_replay=True,
                gradient_accumulation_steps=accumulation)
            self.assertEqual(scheduler.last_epoch, steps)
            self.assertEqual(len(logs), steps)
            self.assertEqual(result['images_seen'], 5)
            return result, steps, logs

        for micro, accumulation, full in [([1, 1, 1, 1, 1], 2, [2, 2, 1]),
                                          ([2, 2, 1], 3, [5])]:
            with self.subTest(micro=micro, accumulation=accumulation):
                actual, expected = copy.deepcopy(reference_model), copy.deepcopy(reference_model)
                stats, steps, logs = run(actual, micro, accumulation)
                reference_stats, reference_steps, _ = run(expected, full, 1)
                self.assertEqual(steps, reference_steps)
                self.assertAlmostEqual(stats['loss_total'], reference_stats['loss_total'], places=4)
                self.assertEqual(logs[-1][1]['effective_batch_images'], full[-1])
                for name, tensor in actual.state_dict().items():
                    torch.testing.assert_close(tensor, expected.state_dict()[name], atol=2e-6, rtol=2e-5,
                                               msg=lambda msg, key=name: key + ': ' + msg)


if __name__ == '__main__':
    unittest.main()
