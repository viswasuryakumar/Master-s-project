import json
from pathlib import Path
import struct
import tempfile
import unittest

from evaluation.checkpoints import inspect_adapter, inspect_checkpoint, inspect_tensor_file


def tensor_file(path, rank=2, width=4):
    count = rank * width
    header = {
        'layer.lora_A.weight': {'dtype': 'F32', 'shape': [rank, width], 'data_offsets': [0, count * 4]},
        'layer.lora_B.weight': {'dtype': 'F32', 'shape': [width, rank], 'data_offsets': [count * 4, count * 8]},
    }
    encoded = json.dumps(header).encode()
    encoded += b' ' * (-len(encoded) % 8)
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + bytes(count * 8))


class CheckpointInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def adapter(self, name='Bert_ft'):
        folder = self.root / name
        folder.mkdir()
        (folder / 'adapter_config.json').write_text(json.dumps({'r': 2, 'peft_type': 'LORA', 'task_type': 'FEATURE_EXTRACTION'}))
        tensor_file(folder / 'adapter_model.safetensors')
        return folder

    def test_tensor_metadata_without_loading_weights(self):
        path = self.adapter() / 'adapter_model.safetensors'
        report = inspect_tensor_file(path)
        self.assertEqual(report['tensor_count'], 2)
        self.assertEqual(report['parameters'], 16)

    def test_valid_adapter(self):
        report = inspect_adapter(self.adapter(), expected_input_size=4)
        self.assertEqual(report['status'], 'structurally_valid')
        self.assertEqual(report['issues'], [])

    def test_wrong_base_dimension(self):
        report = inspect_adapter(self.adapter(), expected_input_size=8)
        self.assertEqual(report['status'], 'invalid')
        self.assertTrue(any('input size' in issue for issue in report['issues']))

    def test_wrong_rank(self):
        folder = self.adapter()
        (folder / 'adapter_config.json').write_text('{"r":3,"peft_type":"LORA"}')
        self.assertTrue(any('rank differs' in issue for issue in inspect_adapter(folder)['issues']))

    def test_missing_files_are_reported(self):
        report = inspect_checkpoint(self.root)
        self.assertEqual(report['status'], 'invalid')
        self.assertFalse(report['projector']['present'])
        self.assertFalse(report['model_loaded'])

    def test_complete_checkpoint_keeps_projector_limit_explicit(self):
        self.adapter('Bert_ft')
        self.adapter('Llama_ft')
        (self.root / 'projector.pt').write_bytes(b'not deserialized by inspection')
        report = inspect_checkpoint(self.root, 4, 4)
        self.assertEqual(report['status'], 'structurally_valid')
        self.assertFalse(report['projector']['contents_inspected'])
        self.assertTrue(report['limitations'])

    def test_corrupt_json_is_reported(self):
        folder = self.adapter()
        (folder / 'adapter_config.json').write_text('broken')
        self.assertEqual(inspect_adapter(folder)['status'], 'invalid')

    def test_truncated_header_and_payload(self):
        path = self.root / 'weights.safetensors'
        for content in [b'', b'1234', struct.pack('<Q', 100) + b'{}']:
            with self.subTest(content=content):
                path.write_bytes(content)
                with self.assertRaises(ValueError):
                    inspect_tensor_file(path)
        tensor_file(path)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            inspect_tensor_file(path)

    def test_trailing_payload_is_rejected(self):
        path = self.root / 'weights.safetensors'
        tensor_file(path)
        path.write_bytes(path.read_bytes() + b'junk')
        with self.assertRaisesRegex(ValueError, 'unreferenced'):
            inspect_tensor_file(path)


if __name__ == '__main__':
    unittest.main()
