import logging
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import requests

logger = logging.getLogger(__name__)

UEA_URL = 'https://timeseriesclassification.com/aeon-toolkit'
UEA_DATASETS = (
    'ArticularyWordRecognition', 'AtrialFibrillation', 'BasicMotions',
    'CharacterTrajectories', 'Cricket', 'DuckDuckGeese', 'EigenWorms', 'Epilepsy',
    'ERing', 'EthanolConcentration', 'FaceDetection', 'FingerMovements',
    'HandMovementDirection', 'Handwriting', 'Heartbeat', 'InsectWingbeat',
    'JapaneseVowels', 'Libras', 'LSST', 'MotorImagery', 'NATOPS', 'PEMS-SF',
    'PenDigits', 'PhonemeSpectra', 'RacketSports', 'SelfRegulationSCP1',
    'SelfRegulationSCP2', 'SpokenArabicDigits', 'StandWalkJump', 'UWaveGestureLibrary',
)


def _split_filenames(dataset):
    return f'{dataset}_TRAIN.ts', f'{dataset}_TEST.ts'


def _dataset_ready(directory, require_sources):
    has_cache = not require_sources and (directory / f'{directory.name}.npy').is_file()
    return has_cache or all(
        (directory / filename).is_file() for filename in _split_filenames(directory.name)
    )


def ensure_datasets(data_path, dataset=None, *, require_sources=False):
    """Return local paths to the selected dataset or all 30 UEA datasets."""
    if dataset is not None and (not dataset or Path(dataset).name != dataset or dataset == '..'):
        raise ValueError(f'Invalid UEA dataset name: {dataset!r}')

    archive_root = data_path / 'Multivariate_ts'
    names = UEA_DATASETS if dataset is None else (dataset,)
    dataset_paths = {}
    missing = []
    for name in names:
        canonical_path = archive_root / name
        direct_path = data_path / name
        for directory in (canonical_path, direct_path):
            if _dataset_ready(directory, require_sources):
                break
        else:
            if name not in UEA_DATASETS:
                raise ValueError(f'Unknown UEA dataset: {name!r}. Check the dataset name.')
            directory = canonical_path
            if not canonical_path.is_dir() and direct_path.is_dir():
                directory = direct_path
            missing.append(directory)
        dataset_paths[name] = directory

    if missing:
        _download(data_path, missing)
    return dataset_paths


def _download(data_path, missing):
    archive_name = (
        f'{missing[0].name}.zip' if len(missing) == 1 else 'Archives/Multivariate2018_ts.zip'
    )
    url = f'{UEA_URL}/{archive_name}'
    logger.info('Downloading UEA data from %s', url)
    try:
        data_path.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=data_path, prefix='.uea-download-') as temp_dir:
            staging = Path(temp_dir)
            zip_path = staging / 'archive.zip'
            with requests.get(url, stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                with zip_path.open('wb') as downloaded_file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        downloaded_file.write(chunk)

            with ZipFile(zip_path) as archive:
                members = {
                    Path(member.filename).name: member
                    for member in archive.infolist() if not member.is_dir()
                }
                files = [
                    directory / filename for directory in missing
                    for filename in _split_filenames(directory.name)
                ]
                for destination in files:
                    if destination.is_file():
                        continue
                    member = members.get(destination.name)
                    if member is None or member.file_size == 0:
                        raise ValueError(f'Archive is missing {destination.name}')
                    with archive.open(member) as source, (staging / destination.name).open('wb') as target:
                        copyfileobj(source, target)

            for destination in files:
                staged_file = staging / destination.name
                if staged_file.is_file():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        os.link(staged_file, destination)
                    except FileExistsError:
                        if not destination.is_file():
                            raise
    except (OSError, ValueError, BadZipFile) as error:
        raise RuntimeError(f'Could not prepare UEA data from {url}: {error}') from error

    logger.info('UEA data is ready in %s', data_path)
