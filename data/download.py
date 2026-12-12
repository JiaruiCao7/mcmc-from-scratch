"""Check both NHANES files against the pinned checksums before saving either download."""
from urllib.request import urlopen
from src.bayesian_logistic import ROOT, FILES
import hashlib

BASE = "https://raw.githubusercontent.com/JiaruiCao7/nhanes-undiagnosed-diabetes-2021-2023/705279d8cf47c42a861b1ab28ee2943d63a9ad26/"


def main():
    pending = {}
    for folder, name in zip(['data/', 'results/aim1/'], FILES):
        path = ROOT / 'data' / name
        if path.exists():
            content = path.read_bytes()
        else:
            with urlopen(BASE + folder + name, timeout=90) as response:
                content = response.read()
            pending[path] = content
        digest = hashlib.sha256(content.replace(b'\r\n', b'\n')).hexdigest()
        if digest != FILES[name]:
            raise ValueError(f'Unexpected content for {path}')
    for path, content in pending.items():
        temp = path.with_suffix('.csv.part')
        temp.write_bytes(content)
        temp.replace(path)


if __name__ == '__main__':
    main()
