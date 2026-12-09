"""Download the original COCO weights and optionally the official crack dataset."""
import argparse
import importlib.util
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
from urllib.request import urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WEIGHT_URL = ('https://github.com/MzeroMiko/VMamba/releases/download/'
              '%23v0det/vssmtiny_mask_rcnn_swin_fpn_coco_epoch_12.pth')
DATA_URL = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/crack-seg.zip'


def download(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.part')
    print(f'Downloading {url}', flush=True)
    with urlopen(url, timeout=120) as response, partial.open('wb') as output:
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
    partial.replace(destination)


def extract_dataset(archive, destination):
    """Accept flat and crack-seg-prefixed archives without escaping the data root."""
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        entries = []
        seen = set()
        for info in zipped.infolist():
            path = PurePosixPath(info.filename)
            if (path.is_absolute() or '..' in path.parts or '\\' in info.filename
                    or (path.parts and ':' in path.parts[0])):
                raise ValueError(f'Unsafe archive entry: {info.filename}')
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f'Archive symlinks are not supported: {info.filename}')
            if path.parts and path.parts[0] == 'crack-seg':
                path = PurePosixPath(*path.parts[1:])
            if not path.parts:
                continue
            target = (destination / str(path)).resolve()
            try:
                target.relative_to(destination)
            except ValueError:
                raise ValueError(f'Unsafe archive entry: {info.filename}') from None
            if target in seen:
                raise ValueError(f'Duplicate archive destination: {info.filename}')
            seen.add(target)
            if target.exists() and not (info.is_dir() and target.is_dir()):
                raise FileExistsError(f'Refusing to overwrite existing data: {target}')
            entries.append((info, path, target))
        top_levels = {path.parts[0] for _, path, _ in entries}
        if not {'images', 'labels'}.issubset(top_levels):
            raise ValueError('Dataset ZIP must contain images/ and labels/')
        # Validate all names and conflicts before writing the first file.
        for info, _, target in entries:
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(info) as source, target.open('xb') as output:
                    shutil.copyfileobj(source, output)
    print(f'Extracted dataset into {destination}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-data', action='store_true',
                        help='Download official data only if crack-seg/images is absent')
    args = parser.parse_args()
    if importlib.util.find_spec('torch') is None:
        raise SystemExit('PyTorch is not installed in this environment. First run:\n'
                         '  bash scripts/setup_linux.sh\n'
                         '  source scripts/activate_server.sh\n'
                         'Then rerun this command. Existing downloads will be reused.')
    weight = ROOT / 'checkpoints/vmamba_t_mask_rcnn_coco.pth'
    if not weight.exists():
        download(WEIGHT_URL, weight)
    # Validate architecture and discard class-dependent heads with the same tool
    # used for the local checkpoint. No pickle fallback to weights_only=False.
    subprocess.run([sys.executable, str(ROOT / 'detection/tools/prepare_crack_checkpoint.py')], check=True)
    if not (ROOT / 'crack-seg/images').exists():
        if not args.download_data:
            raise SystemExit('Copy your crack-seg folder here, or pass --download-data')
        archive = ROOT / '.bootstrap/crack-seg.zip'
        if not archive.exists():
            download(DATA_URL, archive)
        else:
            print(f'Reusing downloaded archive: {archive}')
        extract_dataset(archive, ROOT / 'crack-seg')
    subprocess.run([sys.executable, str(ROOT / 'detection/tools/convert_crack_to_coco.py')], check=True)
    print('Assets ready. Run: bash detection/tools/train_crack.sh')


if __name__ == '__main__':
    main()
