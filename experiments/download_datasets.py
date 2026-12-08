"""Download and verify all 7 benchmark CSV datasets into data/."""
import hashlib
import urllib.request
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'

DATASETS = {
    'ETTh1.csv': {
        'url': 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv',
        'sha256': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
        'rows': 17420,
        'cols': 7,
    },
    'ETTh2.csv': {
        'url': 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh2.csv',
        'sha256': 'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b',
        'rows': 17420,
        'cols': 7,
    },
    'ETTm1.csv': {
        'url': 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTm1.csv',
        'sha256': '6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e',
        'rows': 69680,
        'cols': 7,
    },
    'ETTm2.csv': {
        'url': 'https://raw.githubusercontent.com/zhouhaoyi/ETDataset/1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTm2.csv',
        'sha256': 'db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd',
        'rows': 69680,
        'cols': 7,
    },
    'weather.csv': {
        'url': 'https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/weather/weather.csv',
        'sha256': '34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63',
        'rows': 52696,
        'cols': 21,
    },
    'exchange_rate.csv': {
        'url': 'https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/exchange_rate/exchange_rate.csv',
        'sha256': '48b4d9d3d508f5104162e85b9a6042e3557fde11aa9f2944eba8c0d0efc89842',
        'rows': 7588,
        'cols': 8,
    },
    'electricity.csv': {
        'url': 'https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/2b66e59ee19dac8f6f19fb5d4997f289fdfea357/electricity/electricity.csv',
        'sha256': '7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad',
        'rows': 26304,
        'cols': 321,
    },
}


def download_and_verify():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, meta in DATASETS.items():
        path = DATA_DIR / filename
        if path.exists():
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest == meta['sha256']:
                print(f'[OK cached] {filename} sha256={digest[:12]}...')
                continue
            print(f'[RE-DOWNLOAD] {filename} digest mismatch: {digest}')
        tmp = path.with_suffix('.part')
        print(f'[Downloading] {filename} from {meta["url"]} ...', flush=True)
        req = urllib.request.Request(meta['url'], headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open('wb') as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != meta['sha256']:
            raise ValueError(f'SHA-256 mismatch for {filename}: got {digest}, expected {meta["sha256"]}')
        tmp.replace(path)
        with path.open(encoding='utf-8', errors='replace') as f:
            header = f.readline().strip().split(',')[1:]
            arr = np.loadtxt(f, delimiter=',', usecols=range(1, meta['cols'] + 1), dtype=np.float32)
        if arr.shape != (meta['rows'], meta['cols']) or not np.isfinite(arr).all():
            raise ValueError(f'Shape/finite validation failed for {filename}: {arr.shape}')
        print(f'[Verified] {filename}: shape={arr.shape}, cols={len(header)}, sha256={digest[:12]}...')


if __name__ == '__main__':
    download_and_verify()
