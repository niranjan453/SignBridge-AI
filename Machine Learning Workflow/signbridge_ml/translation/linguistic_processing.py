"""Conservative phrase lookup and uncertainty-preserving sign-sequence display.

This module does not infer ISL grammar. Exact catalogue matches return the
catalogue's existing paired sentence; other sequences remain literal and
untranslated.
"""
from __future__ import annotations

import csv
import hashlib
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SignCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    token: str = Field(min_length=1, max_length=100)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)


class SignObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    status: Literal["recognized", "unknown", "missing"]
    candidates: list[SignCandidate] = Field(default_factory=list, max_length=10)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    start_frame: int | None = Field(default=None, ge=0)
    end_frame: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_status_and_interval(self):
        if self.status == "recognized" and not self.candidates:
            raise ValueError("recognized observations require at least one candidate")
        if self.status != "recognized" and self.candidates:
            raise ValueError("unknown or missing observations cannot carry sign candidates")
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError("end_ms must not precede start_ms")
        if self.start_frame is not None and self.end_frame is not None and self.end_frame < self.start_frame:
            raise ValueError("end_frame must not precede start_frame")
        return self


class RecognitionSequence(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    sequence_id: str = Field(min_length=1, max_length=100)
    target_language: Literal["en", "en-IN", "mr", "mr-IN"]
    observations: list[SignObservation] = Field(default_factory=list, max_length=100)
    context_hint: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_order(self):
        indices = [observation.index for observation in self.observations]
        if any(right <= left for left, right in zip(indices, indices[1:])):
            raise ValueError("observation indices must be strictly increasing")
        return self


class LinguisticProcessingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence_id: str
    target_language: Literal["en", "en-IN", "mr", "mr-IN"]
    recognition_sequence: RecognitionSequence
    reconstruction_status: Literal[
        "catalogue_exact_match", "unsupported_sequence", "ambiguous_input", "incomplete_input", "empty_input",
    ]
    candidate_text: str | None
    literal_gloss_display: str
    output_kind: Literal["catalogue_phrase_retrieval", "literal_sequence_display", "none"]
    uncertainty: dict
    provenance: dict
    warnings: list[str]


@dataclass(frozen=True)
class CatalogueEntry:
    key: str
    gloss: str
    english_text: str
    marathi_text: str
    sample_id: str
    serial_id: str
    retrieval_status: str


def canonical_gloss(value: str) -> str:
    """Normalize Unicode, case, and whitespace; preserve punctuation and order."""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class GlossPhraseCatalogue:
    """Read-only exact phrase index from the prepared ISLVT retrieval catalogue."""

    def __init__(self, entries: list[CatalogueEntry], source_path: Path, source_sha256: str):
        by_key: dict[str, CatalogueEntry] = {}
        ambiguous: set[str] = set()
        for entry in entries:
            if entry.key in by_key:
                ambiguous.add(entry.key)
            else:
                by_key[entry.key] = entry
        for key in ambiguous:
            by_key.pop(key, None)
        self._by_key = by_key
        self.ambiguous_keys = frozenset(ambiguous)
        self.source_path = str(source_path)
        self.source_sha256 = source_sha256
        self.row_count = len(entries)

    @classmethod
    def from_csv(cls, path: str | Path) -> "GlossPhraseCatalogue":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"local gloss phrase catalogue not found: {path}")
        entries = []
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"sample_id", "serial_id", "isl_gloss", "english_text", "marathi_text", "retrieval_status"}
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("catalogue is missing required ISLVT phrase fields")
            for row in reader:
                gloss = row["isl_gloss"].strip()
                key = canonical_gloss(gloss)
                if not key:
                    continue
                status = row["retrieval_status"].strip()
                if not status.startswith("retrieval_only"):
                    raise ValueError("catalogue entry lacks retrieval-only provenance")
                entries.append(CatalogueEntry(
                    key=key,
                    gloss=gloss,
                    english_text=row["english_text"].strip(),
                    marathi_text=row["marathi_text"].strip(),
                    sample_id=row["sample_id"].strip(),
                    serial_id=row["serial_id"].strip(),
                    retrieval_status=status,
                ))
        return cls(entries, path, _file_sha256(path))

    def exact_match(self, gloss_sequence: str) -> CatalogueEntry | None:
        key = canonical_gloss(gloss_sequence)
        if not key or key in self.ambiguous_keys:
            return None
        return self._by_key.get(key)


class ConservativeLinguisticProcessor:
    """Exact phrase retrieval, otherwise preserve the observed sequence literally."""

    def __init__(self, catalogue: GlossPhraseCatalogue):
        self.catalogue = catalogue

    @staticmethod
    def _display(observations: list[SignObservation]) -> str:
        parts = []
        for item in observations:
            if item.status == "unknown":
                parts.append(f"[UNKNOWN_SIGN_{item.index}]")
            elif item.status == "missing":
                parts.append(f"[MISSING_SIGN_{item.index}]")
            elif len(item.candidates) == 1:
                parts.append(item.candidates[0].token)
            else:
                options = " | ".join(candidate.token for candidate in item.candidates)
                parts.append(f"[{options}]")
        return " ".join(parts)

    def process(self, sequence: RecognitionSequence) -> LinguisticProcessingResult:
        observations = sequence.observations
        display = self._display(observations)
        unknown = [item.index for item in observations if item.status == "unknown"]
        missing = [item.index for item in observations if item.status == "missing"]
        ambiguous = [item.index for item in observations if item.status == "recognized" and len(item.candidates) > 1]
        unscored = [item.index for item in observations if item.status == "recognized"
                    and any(candidate.confidence is None for candidate in item.candidates)]
        has_score = any(candidate.confidence is not None for item in observations for candidate in item.candidates)
        warnings = [
            "ISLVT entries are catalogue pairs; exact lookup is not general ISL translation.",
            "Gloss sequences are a lossy intermediate representation and do not encode all simultaneous/non-manual meaning.",
        ]
        entry = None
        if not observations:
            status = "empty_input"
        elif unknown or missing:
            status = "incomplete_input"
        elif ambiguous:
            status = "ambiguous_input"
        else:
            query = " ".join(item.candidates[0].token for item in observations)
            entry = self.catalogue.exact_match(query)
            status = "catalogue_exact_match" if entry else "unsupported_sequence"

        if sequence.context_hint:
            warnings.append("Context was preserved as metadata but not used to infer or reorder signs.")
        candidate_text = None
        output_kind: Literal["catalogue_phrase_retrieval", "literal_sequence_display", "none"] = "none"
        source = None
        if entry is not None:
            candidate_text = entry.english_text if sequence.target_language.startswith("en") else entry.marathi_text
            if not candidate_text:
                status = "unsupported_sequence"
                entry = None
                candidate_text = None
            else:
                output_kind = "catalogue_phrase_retrieval"
                source = {
                    "sample_id": entry.sample_id,
                    "serial_id": entry.serial_id,
                    "retrieval_status": entry.retrieval_status,
                }
        if entry is None and observations:
            output_kind = "literal_sequence_display"
            warnings.append("No validated grammar-based reconstruction was attempted; literal sign order is retained.")
        if ambiguous:
            warnings.append("Multiple sign candidates were preserved; no candidate was selected for phrase lookup.")
        if unknown or missing:
            warnings.append("Unknown or missing observations were retained as explicit markers.")
        if has_score:
            warnings.append("Recognizer confidence values are propagated unchanged and are not calibrated here.")

        return LinguisticProcessingResult(
            sequence_id=sequence.sequence_id,
            target_language=sequence.target_language,
            recognition_sequence=sequence,
            reconstruction_status=status,
            candidate_text=candidate_text,
            literal_gloss_display=display,
            output_kind=output_kind,
            uncertainty={
                "unknown_indices": unknown,
                "missing_indices": missing,
                "ambiguous_indices": ambiguous,
                "confidence_missing_indices": unscored,
                "confidence_values_uncalibrated": has_score,
                "confidence_for_candidate_text": None,
            },
            provenance={
                "module": "ConservativeLinguisticProcessor",
                "method": "exact phrase catalogue lookup; otherwise order-preserving literal display",
                "catalogue_path": self.catalogue.source_path,
                "catalogue_sha256": self.catalogue.source_sha256,
                "catalogue_rows": self.catalogue.row_count,
                "matched_catalogue_record": source,
                "external_service_used": False,
            },
            warnings=warnings,
        )
