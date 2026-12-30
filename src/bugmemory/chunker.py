"""Split stored SQLite issues and comments into bounded, traceable text chunks."""

from pathlib import Path
import re

from bugmemory.db import connect, list_issues
from bugmemory.schemas import Chunk, Issue

_BLANK_LINES_RE = re.compile(r"\n{3,}")

# Pure low-signal acknowledgement / bump comments with no technical value.
_NOISE_COMMENT_RE = re.compile(
    r"^(?:"
    r"\+1|plus\s*one|same(?:\s+here)?|me\s+too|bump|following|subscribed|"
    r"any\s+updates?(?:\s+on\s+this)?|still\s+(?:happening|an\s+issue|broken)|"
    r"thanks?(?:\s+(?:you|a\s+lot))?|thank\s+you|lgtm|ping|up|ditto|agreed|"
    r"i\s+(?:have|am\s+having|encountered)\s+(?:this|the\s+same)\s+(?:issue|problem|error)"
    r")[\s!.?🙏👍🙌🎉🚀❤️🔥]*$",
    re.IGNORECASE,
)

# Common conversational bump/status phrases in 30-80 char comments with no tech signal.
_MEDIUM_NOISE_PHRASE_RE = re.compile(
    r"(?:"
    r"^\s*\+1\b|"
    r"\bany\s+updates?\b|"
    r"\bany\s+workarounds?\b|"
    r"\bany\s+progress\b|"
    r"\bany\s+news\b|"
    r"\bany\s+plans?\s+to\s+fix\b|"
    r"\bfacing\s+the\s+same\s+(?:issue|problem|bug|error)\b|"
    r"\bhaving\s+the\s+same\s+(?:issue|problem|bug|error)\b|"
    r"\bexperiencing\s+the\s+same\s+(?:issue|problem|bug|error)\b|"
    r"\bencountering\s+the\s+same\s+(?:issue|problem|bug|error)\b|"
    r"\brunning\s+into\s+the\s+same\s+(?:issue|problem|bug|error)\b|"
    r"\bstill\s+(?:an\s+issue|happening|reproducible|broken|waiting|open)\b|"
    r"\bhas\s+this\s+been\s+(?:fixed|resolved|addressed)\b|"
    r"\bis\s+there\s+(?:a|any)\s+(?:fix|workaround|update|solution|eta)\b"
    r")",
    re.IGNORECASE,
)

# Signals that a short/medium comment carries useful technical information.
_TECHNICAL_SIGNAL_RE = re.compile(
    r"`|```|\(\)|::|->|https?://|#\d+|"
    r"\b(?:error|exception|traceback|fix|fixed|bug|patch|pr|sql|query|session|"
    r"type|field|model|column|table|schema|null|none|true|false|v\d+\.\d+)\b|"
    r"\w+\.\w+",
    re.IGNORECASE,
)


def is_low_signal_comment(body: str, *, min_chars: int = 30, max_noise_chars: int = 80) -> bool:
    """Return True if a GitHub comment is low-signal noise (e.g., '+1', 'bump').

    - Empty comments and pure acknowledgement patterns are always dropped.
    - Comments shorter than ``min_chars`` are dropped unless they contain a
      code snippet or technical signal.
    - Comments between ``min_chars`` and ``max_noise_chars`` matching common
      bump/me-too phrases (e.g., 'any updates?', 'facing the same issue',
      'any workarounds?') are dropped unless they contain code/technical tokens.
    """
    normalized = normalize_text(body)
    if not normalized:
        return True
    if _NOISE_COMMENT_RE.match(normalized):
        return True
    has_tech_signal = bool(_TECHNICAL_SIGNAL_RE.search(normalized))
    if len(normalized) < min_chars and not has_tech_signal:
        return True
    if len(normalized) <= max_noise_chars and not has_tech_signal:
        if _MEDIUM_NOISE_PHRASE_RE.search(normalized):
            return True
    return False


def normalize_text(text: str) -> str:
    """Clean raw GitHub markdown text while preserving paragraph structure."""
    cleaned = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _BLANK_LINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def split_text(
    text: str,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[str]:
    """Split text into bounded chunks preferring natural boundaries with overlap."""
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be non-negative")
    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")

    normalized = normalize_text(text)
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    chunks: list[str] = []
    start = 0
    total = len(normalized)

    while start < total:
        end = min(start + max_chars, total)
        if end < total:
            # Prefer paragraph, line, sentence, or space boundaries within the window.
            split_at = -1
            min_boundary = start + max(1, max_chars // 2)
            for separator in ("\n\n", "\n", ". ", " "):
                candidate = normalized.rfind(separator, min_boundary, end)
                if candidate != -1:
                    split_at = candidate + len(separator.rstrip())
                    break
            if split_at > start:
                end = split_at

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break

        next_start = max(end - overlap_chars, start + 1)
        # Avoid cutting the start of the next window mid-word when possible.
        if next_start > start and next_start < total and not normalized[next_start - 1].isspace():
            space_pos = normalized.find(" ", next_start, end)
            if space_pos != -1:
                next_start = space_pos + 1
        start = next_start

    return chunks


def _build_prefixed_chunks(
    *,
    prefix: str,
    body: str,
    chunk_id_base: str,
    issue: Issue,
    source_type: str,
    comment_id: int | None,
    url: str,
    max_chars: int,
    overlap_chars: int,
) -> list[Chunk]:
    header = normalize_text(prefix)
    cleaned_body = normalize_text(body)

    if not cleaned_body:
        full_text = header[:max_chars]
        if not full_text:
            return []
        return [
            Chunk(
                chunk_id=f"{chunk_id_base}-0",
                issue_id=issue.id,
                issue_number=issue.number,
                source_type=source_type,  # type: ignore[arg-type]
                comment_id=comment_id,
                url=url,
                title=issue.title,
                text=full_text,
            )
        ]

    # Reserve room so header + separator + body slice stay within max_chars.
    separator = "\n\n"
    reserved = len(header) + len(separator)
    if reserved >= max_chars:
        combined = f"{header}{separator}{cleaned_body}"
        slices = split_text(combined, max_chars=max_chars, overlap_chars=overlap_chars)
        return [
            Chunk(
                chunk_id=f"{chunk_id_base}-{idx}",
                issue_id=issue.id,
                issue_number=issue.number,
                source_type=source_type,  # type: ignore[arg-type]
                comment_id=comment_id,
                url=url,
                title=issue.title,
                text=piece,
            )
            for idx, piece in enumerate(slices)
        ]

    body_budget = max_chars - reserved
    body_overlap = min(overlap_chars, body_budget - 1)
    body_slices = split_text(
        cleaned_body,
        max_chars=body_budget,
        overlap_chars=body_overlap,
    )
    return [
        Chunk(
            chunk_id=f"{chunk_id_base}-{idx}",
            issue_id=issue.id,
            issue_number=issue.number,
            source_type=source_type,  # type: ignore[arg-type]
            comment_id=comment_id,
            url=url,
            title=issue.title,
            text=f"{header}{separator}{piece}",
        )
        for idx, piece in enumerate(body_slices)
    ]


def chunk_issue(
    issue: Issue,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Convert a single Issue and its comments into bounded Chunk objects."""
    labels_str = f"\nLabels: {', '.join(issue.labels)}" if issue.labels else ""
    issue_prefix = f"[Issue #{issue.number}] {issue.title}{labels_str}"
    chunks = _build_prefixed_chunks(
        prefix=issue_prefix,
        body=issue.body,
        chunk_id_base=f"issue-{issue.id}",
        issue=issue,
        source_type="issue",
        comment_id=None,
        url=issue.url,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )

    for comment in issue.comments:
        if is_low_signal_comment(comment.body):
            continue
        comment_prefix = f"[Issue #{issue.number} comment by @{comment.author}]"
        chunks.extend(
            _build_prefixed_chunks(
                prefix=comment_prefix,
                body=comment.body,
                chunk_id_base=f"comment-{comment.id}",
                issue=issue,
                source_type="comment",
                comment_id=comment.id,
                url=comment.url or issue.url,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )

    return chunks


def build_chunks_from_db(
    db_path: Path,
    max_chars: int = 1200,
    overlap_chars: int = 150,
    repo: str | None = None,
) -> tuple[int, list[Chunk]]:
    """Load issues from SQLite and return `(issues_read, chunks)`."""
    conn = connect(db_path)
    try:
        issues = list_issues(conn, repo=repo)
    finally:
        conn.close()

    chunks: list[Chunk] = []
    for issue in issues:
        chunks.extend(
            chunk_issue(issue, max_chars=max_chars, overlap_chars=overlap_chars)
        )
    return len(issues), chunks
