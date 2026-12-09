"""Regression tests for the two official dataset ZIP layouts."""
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_crack_assets import extract_dataset


class DatasetArchive(unittest.TestCase):
    def make_archive(self, root, prefix='', extra=None):
        archive = root / 'dataset.zip'
        with zipfile.ZipFile(archive, 'w') as zipped:
            zipped.writestr(prefix + 'images/', '')
            zipped.writestr(prefix + 'images/train/example.jpg', b'image')
            zipped.writestr(prefix + 'labels/train/example.txt', '0 0 0 1 0 1 1')
            if extra:
                zipped.writestr(extra, 'bad')
        return archive

    def test_flat_and_prefixed_layouts(self):
        for prefix in ('', 'crack-seg/'):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                destination = root / 'crack-seg'
                extract_dataset(self.make_archive(root, prefix), destination)
                self.assertEqual((destination / 'images/train/example.jpg').read_bytes(), b'image')
                self.assertTrue((destination / 'labels/train/example.txt').is_file())
                self.assertFalse((destination / 'crack-seg').exists())

    def test_traversal_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / 'crack-seg'
            with self.assertRaisesRegex(ValueError, 'Unsafe archive entry'):
                extract_dataset(self.make_archive(root, extra='../escaped.txt'), destination)
            self.assertFalse(destination.exists())
            self.assertFalse((root / 'escaped.txt').exists())

    def test_existing_data_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / 'crack-seg'
            image = destination / 'images/train/example.jpg'
            image.parent.mkdir(parents=True)
            image.write_bytes(b'original')
            with self.assertRaises(FileExistsError):
                extract_dataset(self.make_archive(root), destination)
            self.assertEqual(image.read_bytes(), b'original')
            self.assertFalse((destination / 'labels').exists())


if __name__ == '__main__':
    unittest.main()
