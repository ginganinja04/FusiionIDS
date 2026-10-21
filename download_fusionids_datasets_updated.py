"""Download and prepare the three FusionIDS tabular datasets.

Install: pip install kagglehub pandas numpy scikit-learn
Run:     python download_fusionids_datasets.py

CIC-IDS2017: exactly 250,000 stratified rows across eligible attack labels
(excluding classes with fewer than 10 original records, and ensuring at least
10 sampled records per retained class),
then a stratified 70/30 train/test split. Saves only train/test CSVs and
removes the CIC KaggleHub dataset-version cache after successful processing. Uses chunked CSV processing.
UNSW-NB15: download only the official pre-defined train and test CSVs.
NSL-KDD: download the complete Kaggle dataset without modifying it.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent / 'data'
CIC_N = 250_000
MIN_CIC_CLASS_SIZE = 10
TEST_SIZE = 0.30
SEED = 42
CHUNK_SIZE = 100_000


def find_cic_csvs(folder: Path) -> list[Path]:
    files = sorted(p for p in folder.rglob('*.csv') if p.is_file())
    # The Kaggle mirror contains day-based network-flow CSV files.
    files = [p for p in files if 'workinghours' in p.name.lower()]
    if not files:
        raise FileNotFoundError(f'No CIC-IDS2017 day-based CSV files found in {folder}')
    return files


def read_cic_chunks(files: list[Path]):
    for path in files:
        for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE, low_memory=False):
            chunk.columns = chunk.columns.str.strip()
            if 'Label' not in chunk.columns:
                raise ValueError(f'Missing Label column in {path}')
            chunk['Label'] = chunk['Label'].astype(str).str.strip()
            yield chunk


def class_quotas(counts: pd.Series, total: int) -> dict[str, int]:
    """Proportional quotas with exact total and no class exceeding availability."""
    if counts.sum() < total:
        raise ValueError(f'Only {counts.sum():,} CIC rows found; need {total:,}.')
    expected = counts.astype(float) * (total / counts.sum())
    quotas = np.floor(expected).astype(int)
    # Every retained class must have at least 10 sampled rows.
    if total < MIN_CIC_CLASS_SIZE * len(counts):
        raise ValueError("Requested subset is too small for minimum class quotas.")
    quotas = quotas.clip(lower=MIN_CIC_CLASS_SIZE)
    quotas = quotas.clip(upper=counts)
    diff = total - int(quotas.sum())
    if diff > 0:
        for label in (expected - quotas).sort_values(ascending=False).index:
            if diff == 0:
                break
            capacity = int(counts[label] - quotas[label])
            add = min(capacity, diff)
            quotas[label] += add
            diff -= add
    elif diff < 0:
        minimum = MIN_CIC_CLASS_SIZE
        for label in (quotas - expected).sort_values(ascending=False).index:
            if diff == 0:
                break
            remove = min(int(quotas[label]) - minimum, -diff)
            quotas[label] -= remove
            diff += remove
    if diff:
        raise RuntimeError('Could not allocate stratified sample quotas.')
    return quotas.to_dict()



def remove_cic_cache(source: Path) -> None:
    """Remove only the downloaded CIC dataset version after successful processing.

    Refuse to delete any directory outside KaggleHub's expected cache layout.
    """
    resolved = source.resolve()
    parts = resolved.parts
    expected_tail = ('datasets', 'chethuhn', 'network-intrusion-dataset', 'versions')
    valid = (len(parts) >= 6 and tuple(parts[-5:-1]) == expected_tail
             and parts[-1].isdigit() and resolved.is_dir())
    if not valid:
        print(f'WARNING: CIC download at {resolved} is not a recognized KaggleHub '
              'dataset-version cache path; leaving it untouched.')
        return
    print(f'Removing downloaded CIC dataset cache: {resolved}')
    shutil.rmtree(resolved)
    print('CIC cached source files removed. Only the train/test CSVs remain in data/cic_ids2017.')


def prepare_cic() -> None:
    output = ROOT / 'cic_ids2017'
    output.mkdir(parents=True, exist_ok=True)
    print('\n[CIC-IDS2017] Downloading Kaggle dataset...')
    source = Path(kagglehub.dataset_download('chethuhn/network-intrusion-dataset'))
    files = find_cic_csvs(source)
    print(f'Found {len(files)} network-flow CSV files.')

    print('First pass: counting original attack labels...')
    counts: dict[str, int] = {}
    for chunk in read_cic_chunks(files):
        for label, count in chunk['Label'].value_counts().items():
            counts[label] = counts.get(label, 0) + int(count)
    counts_series = pd.Series(counts).sort_index()
    eligible_counts = counts_series[counts_series >= MIN_CIC_CLASS_SIZE]
    excluded_counts = counts_series[counts_series < MIN_CIC_CLASS_SIZE]
    if not excluded_counts.empty:
        print("Excluding original CIC classes with fewer than 10 rows:\n", excluded_counts.to_string())
    quotas = class_quotas(eligible_counts, CIC_N)
    print('Original class counts:\n', counts_series.to_string())
    print('Subset quotas:\n', pd.Series(quotas).to_string())

    # Sequential multivariate-hypergeometric selection: exact sample size per
    # class, uniform random sampling without replacement over all source rows.
    remaining_population = counts.copy()
    remaining_pick = quotas.copy()
    rng = np.random.default_rng(SEED)
    pieces: list[pd.DataFrame] = []
    print('Second pass: selecting stratified records...')
    for chunk in read_cic_chunks(files):
        selected_parts = []
        for label, group in chunk.groupby('Label', sort=False):
            if label not in quotas:
                continue
            population = remaining_population[label]
            wanted = remaining_pick[label]
            take = int(rng.hypergeometric(wanted, population - wanted, len(group)))
            if take:
                # Use a deterministic seed from the same RNG for reproducibility.
                selected_parts.append(group.sample(n=take, random_state=int(rng.integers(0, 2**32 - 1))))
            remaining_population[label] -= len(group)
            remaining_pick[label] -= take
        if selected_parts:
            pieces.append(pd.concat(selected_parts, ignore_index=True))
    if any(remaining_pick.values()):
        raise RuntimeError(f'Unfulfilled CIC sample quotas: {remaining_pick}')

    subset = pd.concat(pieces, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
    if len(subset) != CIC_N:
        raise RuntimeError(f'Expected {CIC_N:,} rows, got {len(subset):,}.')

    if (subset["Label"].value_counts() < MIN_CIC_CLASS_SIZE).any():
        raise RuntimeError("CIC subset contains a class with fewer than 10 records.")

    # Stratify by attack type, not only benign/malicious, so the two splits
    # retain representation from the original attack categories.
    train, test = train_test_split(subset, test_size=TEST_SIZE, stratify=subset['Label'], random_state=SEED)
    train.to_csv(output / 'cic_ids2017_train.csv', index=False)
    test.to_csv(output / 'cic_ids2017_test.csv', index=False)
    # Remove an old redundant subset CSV from earlier versions, if present.
    old_subset = output / 'cic_ids2017_subset_250000.csv'
    if old_subset.exists():
        old_subset.unlink()

    print(f'Saved CIC: {len(subset):,} total, {len(train):,} train, {len(test):,} test -> {output}')
    print('Train label counts:\n', train['Label'].value_counts().to_string())
    print('Test label counts:\n', test['Label'].value_counts().to_string())
    del train, test, subset, pieces
    remove_cic_cache(source)


def prepare_unsw() -> None:
    output = ROOT / 'unsw_nb15'
    output.mkdir(parents=True, exist_ok=True)
    print('\n[UNSW-NB15] Downloading predefined CSV splits only...')
    handle = 'mrwellsdavid/unsw-nb15'
    for filename in ('UNSW_NB15_training-set.csv', 'UNSW_NB15_testing-set.csv'):
        try:
            source = Path(kagglehub.dataset_download(handle, path=filename))
        except Exception as exc:
            raise RuntimeError(f'Could not download {filename} from {handle}. Check the Kaggle file listing.') from exc
        destination = output / filename
        # kagglehub returns a local file path when path= points to a file.
        import shutil
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        print(f'Saved {filename} -> {destination}')


def prepare_nsl() -> None:
    print('\n[NSL-KDD] Downloading complete Kaggle dataset...')
    source = Path(kagglehub.dataset_download('hassan06/nslkdd'))
    output = ROOT / 'nsl_kdd'
    output.mkdir(parents=True, exist_ok=True)
    import shutil
    for file in source.rglob('*'):
        if file.is_file():
            destination = output / file.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if file.resolve() != destination.resolve():
                shutil.copy2(file, destination)
    print(f'Saved unmodified NSL-KDD files -> {output}')
    for file in sorted(output.rglob('*')):
        if file.is_file():
            print(' ', file.relative_to(output))


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    prepare_cic()
    prepare_unsw()
    prepare_nsl()
    print('\nDone. Datasets are under:', ROOT)


if __name__ == '__main__':
    main()
