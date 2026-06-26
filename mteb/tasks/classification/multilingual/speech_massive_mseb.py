"""MSEB Speech-MASSIVE classification tasks (intent, speaker gender).

Ported from Google MSEB (github.com/google-research/mseb). For now these load from
the locally staged Speech-MASSIVE snapshot on the CLSP grid (set $MSEB_DATA to
override); switch `dataset.path` to an HF repo once the data is re-hosted.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from datasets import Audio, DatasetDict, load_dataset

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

# Speech-MASSIVE test locales -> MTEB language codes
_LANGS = {
    "ar-SA": ["arb-Arab"],
    "de-DE": ["deu-Latn"],
    "es-ES": ["spa-Latn"],
    "fr-FR": ["fra-Latn"],
    "hu-HU": ["hun-Latn"],
    "ko-KR": ["kor-Kore"],
    "nl-NL": ["nld-Latn"],
    "pl-PL": ["pol-Latn"],
    "pt-PT": ["por-Latn"],
    "ru-RU": ["rus-Cyrl"],
    "tr-TR": ["tur-Latn"],
    "vi-VN": ["vie-Latn"],
}

_MSEB_DATA = Path(os.environ.get("MSEB_DATA", "/export/jsalt26/omnienc/evals/mseb/data"))
_SM_DIR = _MSEB_DATA / "speech_massive"

_CITATION = r"""
@article{lee2024speech,
  title={Speech-MASSIVE: A Multilingual Speech Dataset for SLU and Beyond},
  author={Lee, Beomseok and Gaido, Marco and Calapodescu, Ioan and Besacier, Laurent and Negri, Matteo},
  journal={arXiv preprint arXiv:2408.03900},
  year={2024}
}
"""


def _load_local(label_column: str, num_proc: int | None) -> dict[str, DatasetDict]:
    """Load each locale's local test parquet, decode audio, keep [audio, label]."""
    out: dict[str, DatasetDict] = {}
    for locale in _LANGS:
        ds = load_dataset(
            "parquet",
            data_files=str(_SM_DIR / locale / "test-*.parquet"),
            split="train",  # the single split materialized from the files
            num_proc=num_proc,
        )
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        keep = ["audio", label_column]
        ds = ds.remove_columns([c for c in ds.column_names if c not in keep])
        if label_column != "label":
            ds = ds.rename_column(label_column, "label")
        out[locale] = DatasetDict({"train": ds})  # CV uses the train_split
    return out


class SpeechMassiveIntentClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="SpeechMassiveIntentClassification",
        description="Intent classification of multilingual spoken utterances (Speech-MASSIVE), as used in MSEB.",
        reference="https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test",
        dataset={
            "path": "FBK-MT/Speech-MASSIVE-test",
            "revision": "local",  # local staged data used via custom load_data
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["train"],
        eval_langs=_LANGS,
        main_score="accuracy",
        date=("2024-01-01", "2024-08-01"),
        domains=["Spoken"],
        task_subtypes=["Intent classification"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="created",
        bibtex_citation=_CITATION,
    )

    input_column_name: str = "audio"
    label_column_name: str = "label"
    is_cross_validation: bool = True

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_local("intent_str", num_proc)
        self.data_loaded = True


class SpeechMassiveGenderClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="SpeechMassiveGenderClassification",
        description="Speaker gender classification of multilingual spoken utterances (Speech-MASSIVE), as used in MSEB.",
        reference="https://huggingface.co/datasets/FBK-MT/Speech-MASSIVE-test",
        dataset={
            "path": "FBK-MT/Speech-MASSIVE-test",
            "revision": "local",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["train"],
        eval_langs=_LANGS,
        main_score="accuracy",
        date=("2024-01-01", "2024-08-01"),
        domains=["Spoken"],
        task_subtypes=["Gender Classification"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="created",
        bibtex_citation=_CITATION,
    )

    input_column_name: str = "audio"
    label_column_name: str = "label"
    is_cross_validation: bool = True

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_local("speaker_sex", num_proc)
        self.data_loaded = True
