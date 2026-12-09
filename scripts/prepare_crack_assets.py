"""Download the original COCO weights and optionally the official crack dataset."""
import argparse
import importlib.util
from pathlib import Path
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
        download(DATA_URL, archive)
        with zipfile.ZipFile(archive) as zipped:
            for info in zipped.infolist():
                target = (ROOT / info.filename).resolve()
                if not target.is_relative_to((ROOT / 'crack-seg').resolve()):
                    raise ValueError(f'Unexpected archive entry: {info.filename}')
                if target.exists() and not info.is_dir():
                    raise FileExistsError(f'Refusing to overwrite existing data: {target}')
            zipped.extractall(ROOT)
    subprocess.run([sys.executable, str(ROOT / 'detection/tools/convert_crack_to_coco.py')], check=True)
    print('Assets ready. Run: bash detection/tools/train_crack.sh')


if __name__ == '__main__':
    main()
