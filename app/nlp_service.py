from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Optional

import spacy
from spacy.language import Language
from spacy.tokens import Doc, Span, Token

from app.models import (
    ChunkInput,
    CorefClusterOut,
    MentionOut,
    MentionRefInput,
    MentionType,
)

TITLE_MAP = {
    "mr": "Mr",
    "mr.": "Mr",
    "mrs": "Mrs",
    "mrs.": "Mrs",
    "miss": "Miss",
    "dr": "Dr",
    "dr.": "Dr",
    "prof": "Professor",
    "prof.": "Professor",
    "professor": "Professor",
    "capt": "Captain",
    "capt.": "Captain",
    "captain": "Captain",
}

PRONOUN_GENDER = {
    "he": "MALE",
    "him": "MALE",
    "his": "MALE",
    "she": "FEMALE",
    "her": "FEMALE",
    "hers": "FEMALE",
    "they": "UNKNOWN",
    "them": "UNKNOWN",
    "their": "UNKNOWN",
    "theirs": "UNKNOWN",
}

KINSHIP_TO_HINT = {
    "wife": "wife_of",
    "husband": "husband_of",
    "son": "son_of",
    "daughter": "daughter_of",
    "mother": "mother_of",
    "father": "father_of",
    "brother": "brother_of",
    "sister": "sister_of",
}

RELATION_GENDER = {
    "wife_of": "FEMALE",
    "mother_of": "FEMALE",
    "daughter_of": "FEMALE",
    "sister_of": "FEMALE",
    "husband_of": "MALE",
    "father_of": "MALE",
    "son_of": "MALE",
    "brother_of": "MALE",
}

NOMINAL_LEMMAS = {
    "doctor",
    "professor",
    "captain",
    "man",
    "woman",
    "boy",
    "girl",
    "gentleman",
    "lady",
}

TITLE_PATTERN_WORDS = sorted(TITLE_MAP.keys(), key=len, reverse=True)
TITLE_PATTERN = re.compile(rf"^(?:{'|'.join(re.escape(w) for w in TITLE_PATTERN_WORDS)})\b\.?", re.IGNORECASE)


@dataclass
class ExtractedMention:
    span: Span
    mention_type: MentionType
    confidence: float
    title: Optional[str] = None
    relation_hint: Optional[str] = None


class NlpService:
    def __init__(self, model_name: str = "en_core_web_sm") -> None:
        self.nlp = self._build_pipeline(model_name)
        self._has_coref_component = any(
            name in self.nlp.pipe_names
            for name in ("coref", "coref_resolver", "experimental_coref", "span_resolver")
        )

    def _build_pipeline(self, model_name: str) -> Language:
        nlp = spacy.load(model_name)
        if "entity_ruler" not in nlp.pipe_names:
            ruler = nlp.add_pipe("entity_ruler", before="ner")
        else:
            ruler = nlp.get_pipe("entity_ruler")

        patterns = []
        for raw in TITLE_MAP.keys():
            base = raw.replace(".", "")
            patterns.append(
                {
                    "label": "PERSON",
                    "pattern": [{"LOWER": {"IN": [raw, base]}}, {"IS_TITLE": True}],
                }
            )
        ruler.add_patterns(patterns)
        return nlp

    def extract_mentions(self, chunks: list[ChunkInput]) -> list[MentionOut]:
        all_mentions: list[MentionOut] = []
        for chunk in chunks:
            doc = self.nlp(chunk.text)
            mentions = self._extract_chunk_mentions(doc)
            for mention in mentions:
                span = mention.span
                head = span.root
                first_name, last_name = (None, None)
                if mention.mention_type == MentionType.NAMED:
                    first_name, last_name = self._parse_name_parts(span.text)
                mention_out = MentionOut(
                    chunkId=chunk.chunkId,
                    text=span.text,
                    normalizedText=self._normalize_mention(span.text),
                    mentionType=mention.mention_type,
                    startChar=span.start_char,
                    endChar=span.end_char,
                    sentenceIndex=self._sentence_index(doc, span),
                    title=mention.title or self._extract_title(span.text),
                    firstName=first_name,
                    lastName=last_name,
                    genderGuess=self._gender_guess(mention, span),
                    numberGuess=self._number_guess(span),
                    headLemma=head.lemma_.lower() if head.lemma_ else head.text.lower(),
                    relationHint=mention.relation_hint,
                    anchorMentionId=None,
                    confidence=mention.confidence,
                )
                all_mentions.append(mention_out)
        return all_mentions

    def cluster_coref(self, chunks: list[ChunkInput], mentions: list[MentionRefInput]) -> list[CorefClusterOut]:
        if self._has_coref_component:
            return self._cluster_with_spacy_coref(chunks, mentions) or self._heuristic_coref(chunks, mentions)
        return self._heuristic_coref(chunks, mentions)

    def _extract_chunk_mentions(self, doc: Doc) -> list[ExtractedMention]:
        candidates: list[ExtractedMention] = []
        seen: set[tuple[int, int, MentionType]] = set()

        def add_candidate(span: Span, mention_type: MentionType, confidence: float, title: Optional[str] = None, relation_hint: Optional[str] = None) -> None:
            key = (span.start_char, span.end_char, mention_type)
            if key in seen:
                return
            seen.add(key)
            candidates.append(
                ExtractedMention(
                    span=span,
                    mention_type=mention_type,
                    confidence=confidence,
                    title=title,
                    relation_hint=relation_hint,
                )
            )

        for ent in doc.ents:
            if ent.label_ == "PERSON":
                mention_type = MentionType.NAMED if any(t.pos_ == "PROPN" for t in ent) else MentionType.NOMINAL
                add_candidate(ent, mention_type, confidence=0.95 if mention_type == MentionType.NAMED else 0.8, title=self._extract_title(ent.text))

        for token in doc:
            lower = token.text.lower()
            if token.pos_ == "PRON" and lower in PRONOUN_GENDER:
                add_candidate(doc[token.i : token.i + 1], MentionType.PRONOUN, confidence=0.9)

            if lower == "the" and token.i + 1 < len(doc):
                nxt = doc[token.i + 1]
                if nxt.lemma_.lower() in NOMINAL_LEMMAS and nxt.pos_ in ("NOUN", "PROPN"):
                    add_candidate(doc[token.i : nxt.i + 1], MentionType.NOMINAL, confidence=0.78)

        for token in doc:
            lemma = token.lemma_.lower()
            if lemma not in KINSHIP_TO_HINT or token.pos_ not in ("NOUN", "PROPN"):
                continue
            poss = next((c for c in token.children if c.dep_ == "poss" and c.text.lower() in PRONOUN_GENDER), None)
            if poss is None and token.i > 0 and doc[token.i - 1].text.lower() in PRONOUN_GENDER:
                prev = doc[token.i - 1]
                if prev.dep_ in ("poss", "det", "nmod:poss"):
                    poss = prev
            if poss is None:
                continue
            start_i = min(poss.i, token.i)
            end_i = max(poss.i, token.i)
            span = doc[start_i : end_i + 1]
            add_candidate(span, MentionType.RELATIONAL, confidence=0.88, relation_hint=KINSHIP_TO_HINT[lemma])

        candidates.sort(key=lambda c: (c.span.start_char, c.span.end_char))
        return candidates

    def _cluster_with_spacy_coref(self, chunks: list[ChunkInput], mentions: list[MentionRefInput]) -> list[CorefClusterOut]:
        if not mentions:
            return []
        chunk_map = {chunk.chunkId: chunk for chunk in chunks}
        refs_by_chunk: dict[int, list[MentionRefInput]] = defaultdict(list)
        for mention in mentions:
            refs_by_chunk[mention.chunkId].append(mention)

        clusters: list[CorefClusterOut] = []
        cluster_count = 1
        for chunk_id, chunk_mentions in refs_by_chunk.items():
            chunk = chunk_map.get(chunk_id)
            if not chunk:
                continue
            doc = self.nlp(chunk.text)
            span_groups = getattr(doc, "spans", {})
            coref_groups: Iterable[list[Span]] = []
            if "coref_clusters" in span_groups:
                coref_groups = span_groups["coref_clusters"]
            elif "coref" in span_groups:
                coref_groups = span_groups["coref"]
            else:
                continue

            for group in coref_groups:
                mention_refs = self._align_group_to_mention_refs(group, chunk_mentions)
                if len(mention_refs) < 2:
                    continue
                clusters.append(
                    CorefClusterOut(
                        clusterId=f"c{cluster_count}",
                        mentionRefs=sorted(set(mention_refs)),
                        confidence=0.8,
                    )
                )
                cluster_count += 1
        return clusters

    @staticmethod
    def _align_group_to_mention_refs(group: Iterable[Span], mentions: list[MentionRefInput]) -> list[int]:
        refs: list[int] = []
        for span in group:
            for mention in mentions:
                if mention.startChar == span.start_char and mention.endChar == span.end_char:
                    refs.append(mention.mentionRef)
        return refs

    def _heuristic_coref(self, chunks: list[ChunkInput], mentions: list[MentionRefInput]) -> list[CorefClusterOut]:
        if not mentions:
            mentions = self._build_mention_refs_from_extraction(chunks)
        refs_by_chunk: dict[int, list[MentionRefInput]] = defaultdict(list)
        for mention in mentions:
            refs_by_chunk[mention.chunkId].append(mention)

        clusters: list[CorefClusterOut] = []
        cluster_count = 1

        for chunk in chunks:
            chunk_mentions = sorted(refs_by_chunk.get(chunk.chunkId, []), key=lambda m: m.startChar)
            if not chunk_mentions:
                continue

            named_buckets: dict[tuple[str, str], list[int]] = defaultdict(list)
            unknown_named_by_norm: dict[str, list[int]] = defaultdict(list)
            leader_for_gender: dict[str, int] = {}
            for mention in chunk_mentions:
                mention_type = mention.mentionType or self._infer_mention_type(mention.text or "")
                text = mention.text or ""
                normalized = mention.normalizedText or self._normalize_mention(text)
                if mention_type == MentionType.NAMED and normalized:
                    gender = mention.genderGuess or self._guess_gender_from_text(text, mention_type, None)
                    if gender in ("MALE", "FEMALE"):
                        named_buckets[(normalized, gender)].append(mention.mentionRef)
                    else:
                        unknown_named_by_norm[normalized].append(mention.mentionRef)
                    if gender in ("MALE", "FEMALE") and gender not in leader_for_gender:
                        leader_for_gender[gender] = mention.mentionRef
                elif mention_type == MentionType.RELATIONAL:
                    relation_hint = self._relation_hint_from_text(text)
                    gender = mention.genderGuess or self._guess_gender_from_text(text, mention_type, relation_hint)
                    if gender in ("MALE", "FEMALE") and gender not in leader_for_gender:
                        leader_for_gender[gender] = mention.mentionRef

            for norm, refs in unknown_named_by_norm.items():
                male_key = (norm, "MALE")
                female_key = (norm, "FEMALE")
                if male_key in named_buckets and female_key not in named_buckets:
                    named_buckets[male_key].extend(refs)
                elif female_key in named_buckets and male_key not in named_buckets:
                    named_buckets[female_key].extend(refs)
                else:
                    named_buckets[(norm, "UNKNOWN")].extend(refs)

            for refs in named_buckets.values():
                if len(refs) >= 2:
                    clusters.append(CorefClusterOut(clusterId=f"c{cluster_count}", mentionRefs=sorted(set(refs)), confidence=0.9))
                    cluster_count += 1

            mention_to_cluster: dict[int, int] = {}
            for i, cluster in enumerate(clusters):
                for ref in cluster.mentionRefs:
                    mention_to_cluster[ref] = i

            for mention in chunk_mentions:
                mention_type = mention.mentionType or self._infer_mention_type(mention.text or "")
                if mention_type != MentionType.PRONOUN:
                    continue
                pronoun_gender = (mention.genderGuess or self._guess_gender_from_text(mention.text or "", mention_type, None)) or "UNKNOWN"
                anchor_ref = leader_for_gender.get(pronoun_gender)
                if anchor_ref is None and pronoun_gender == "UNKNOWN":
                    anchor_ref = next(iter(leader_for_gender.values()), None)
                if anchor_ref is None:
                    continue
                if anchor_ref in mention_to_cluster:
                    cluster = clusters[mention_to_cluster[anchor_ref]]
                    cluster.mentionRefs.append(mention.mentionRef)
                    cluster.mentionRefs = sorted(set(cluster.mentionRefs))
                else:
                    clusters.append(
                        CorefClusterOut(
                            clusterId=f"c{cluster_count}",
                            mentionRefs=sorted({anchor_ref, mention.mentionRef}),
                            confidence=0.65,
                        )
                    )
                    mention_to_cluster[anchor_ref] = len(clusters) - 1
                    mention_to_cluster[mention.mentionRef] = len(clusters) - 1
                    cluster_count += 1

            relation_buckets: dict[str, list[int]] = defaultdict(list)
            for mention in chunk_mentions:
                mention_type = mention.mentionType or self._infer_mention_type(mention.text or "")
                if mention_type != MentionType.RELATIONAL:
                    continue
                key = mention.normalizedText or self._normalize_mention(mention.text or "")
                if key:
                    relation_buckets[key].append(mention.mentionRef)
            for refs in relation_buckets.values():
                if len(refs) >= 2:
                    clusters.append(CorefClusterOut(clusterId=f"c{cluster_count}", mentionRefs=sorted(set(refs)), confidence=0.74))
                    cluster_count += 1

        return clusters

    def _build_mention_refs_from_extraction(self, chunks: list[ChunkInput]) -> list[MentionRefInput]:
        extracted = self.extract_mentions(chunks)
        refs: list[MentionRefInput] = []
        for idx, mention in enumerate(extracted, start=1):
            refs.append(
                MentionRefInput(
                    mentionRef=idx,
                    chunkId=mention.chunkId,
                    startChar=mention.startChar,
                    endChar=mention.endChar,
                    text=mention.text,
                    mentionType=mention.mentionType,
                    normalizedText=mention.normalizedText,
                    genderGuess=mention.genderGuess,
                )
            )
        return refs

    @staticmethod
    def _extract_title(text: str) -> Optional[str]:
        stripped = text.strip()
        if not stripped:
            return None
        first = stripped.split()[0].lower()
        return TITLE_MAP.get(first)

    def _parse_name_parts(self, text: str) -> tuple[Optional[str], Optional[str]]:
        words = [w for w in re.sub(r"[^\w\s'-]", " ", text).split() if w]
        if not words:
            return None, None
        if words[0].lower() in TITLE_MAP:
            words = words[1:]
        if not words:
            return None, None
        if len(words) == 1:
            return None, words[0]
        return words[0], words[-1]

    def _gender_guess(self, mention: ExtractedMention, span: Span) -> Optional[str]:
        return self._guess_gender_from_text(span.text, mention.mention_type, mention.relation_hint)

    def _guess_gender_from_text(self, text: str, mention_type: MentionType, relation_hint: Optional[str]) -> Optional[str]:
        lower = text.lower()
        if relation_hint and relation_hint in RELATION_GENDER:
            return RELATION_GENDER[relation_hint]
        if mention_type == MentionType.PRONOUN:
            for pronoun, gender in PRONOUN_GENDER.items():
                if lower == pronoun:
                    return gender
        if "mrs" in lower or "miss" in lower:
            return "FEMALE"
        if re.search(r"\b(mr|dr|capt|captain|prof|professor)\b", lower):
            return "MALE"
        return None

    @staticmethod
    def _number_guess(span: Span) -> Optional[str]:
        if span.root.tag_ in ("NNS", "NNPS"):
            return "PLURAL"
        if span.root.tag_ in ("NN", "NNP", "PRP"):
            return "SINGULAR"
        return None

    @staticmethod
    def _sentence_index(doc: Doc, span: Span) -> Optional[int]:
        if not doc.has_annotation("SENT_START"):
            return None
        for idx, sent in enumerate(doc.sents):
            if sent.start <= span.start < sent.end:
                return idx
        return None

    def _normalize_mention(self, text: str) -> str:
        lowered = text.lower().strip()
        lowered = TITLE_PATTERN.sub("", lowered).strip()
        lowered = re.sub(r"'s$", "", lowered)
        lowered = re.sub(r"[^\w\s]", " ", lowered)
        lowered = re.sub(r"\s+", " ", lowered).strip()
        stop = {"the", "a", "an"}
        parts = [p for p in lowered.split() if p not in stop]
        return " ".join(parts)

    def _infer_mention_type(self, text: str) -> MentionType:
        low = text.lower().strip()
        if low in PRONOUN_GENDER:
            return MentionType.PRONOUN
        if any(low.startswith(f"{p} ") for p in ("his", "her", "their")) and any(k in low for k in KINSHIP_TO_HINT):
            return MentionType.RELATIONAL
        if any(t in low.split()[:1] for t in TITLE_MAP):
            return MentionType.NAMED
        if low.startswith("the "):
            return MentionType.NOMINAL
        return MentionType.NAMED

    @staticmethod
    def _relation_hint_from_text(text: str) -> Optional[str]:
        low = text.lower()
        for kinship, hint in KINSHIP_TO_HINT.items():
            if kinship in low:
                return hint
        return None
