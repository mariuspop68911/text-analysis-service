from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class MentionType(str, Enum):
    NAMED = "NAMED"
    PRONOUN = "PRONOUN"
    NOMINAL = "NOMINAL"
    RELATIONAL = "RELATIONAL"


class ChunkInput(BaseModel):
    chunkId: int
    chapterIndex: int = 0
    sceneIndex: Optional[int] = None
    text: str


class MentionsRequest(BaseModel):
    bookId: int
    chunks: list[ChunkInput] = Field(default_factory=list)


class MentionOut(BaseModel):
    chunkId: int
    text: str
    normalizedText: str
    mentionType: MentionType
    startChar: int
    endChar: int
    sentenceIndex: Optional[int] = None
    title: Optional[str] = None
    firstName: Optional[str] = None
    lastName: Optional[str] = None
    genderGuess: Optional[str] = None
    numberGuess: Optional[str] = None
    headLemma: Optional[str] = None
    relationHint: Optional[str] = None
    anchorMentionId: Optional[int] = None
    confidence: float


class MentionsResponse(BaseModel):
    mentions: list[MentionOut]


class MentionRefInput(BaseModel):
    mentionRef: int
    chunkId: int
    startChar: int
    endChar: int
    text: Optional[str] = None
    mentionType: Optional[MentionType] = None
    normalizedText: Optional[str] = None
    genderGuess: Optional[str] = None


class CorefRequest(BaseModel):
    bookId: int
    chunks: list[ChunkInput] = Field(default_factory=list)
    mentions: list[MentionRefInput] = Field(default_factory=list)


class CorefClusterOut(BaseModel):
    clusterId: str
    mentionRefs: list[int]
    confidence: Optional[float] = None


class CorefResponse(BaseModel):
    clusters: list[CorefClusterOut]

