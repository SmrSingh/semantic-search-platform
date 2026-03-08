"""
dataset_loader.py
-----------------
Downloads, cleans, and persists the 20 Newsgroups dataset for the semantic
search pipeline.

Output document schema::

    {
        "id":             int,   # 0-based sequential index
        "text":           str,   # cleaned document body
        "original_label": str    # e.g. "rec.sport.hockey"
    }

Design decisions
----------------
Source
  ``sklearn.datasets.fetch_20newsgroups`` is the canonical, versioned source.
  No manual download is needed; sklearn caches the data under
  ``~/scikit_learn_data/`` after the first call.

First-pass removal via sklearn
  Passing ``remove=("headers", "footers", "quotes")`` to sklearn handles the
  most obvious noise cheaply and in bulk before any regex work:
  - *headers*: ``From:``, ``Subject:``, ``NNTP-Posting-Host:``, etc.
  - *footers*: boilerplate appended by newsreader software.
  - *quotes*: lines starting with ``>`` that relay a previous message.
  Sklearn's removal is heuristic but covers ~95 % of cases; the regex layer
  catches the remainder.

Second-pass regex cleaning
  Residual header-style lines are matched by a pattern covering common
  RFC 2822 / NNTP field names.  These survive sklearn's pass when they appear
  mid-document rather than in the standard header block.

  Quoted reply lines (``> text``) that sklearn missed — e.g. inside a
  paragraph — are stripped by a dedicated pattern.

  Email signatures delimited by ``\\n-- \\n`` (RFC 3676 standard separator)
  are removed because they repeat names, URLs, and contact details across
  tens of thousands of posts, artificially inflating inter-document similarity.

  Multiple consecutive spaces/tabs are collapsed to a single space to
  normalise indentation artefacts common in plain-text newsgroup posts.

  Three or more consecutive newlines are reduced to two.  This preserves
  intentional paragraph breaks while removing large areas of vertical
  whitespace that pad document embeddings with nothing.

Minimum token filter
  Documents with fewer than ``DEFAULT_MIN_TOKENS`` whitespace-split tokens
  after cleaning are discarded.  Such posts are typically "me too" replies,
  auto-responses, or posts that consisted entirely of quoted content — they
  carry insufficient semantic signal for reliable embedding and would skew
  cluster centroids.

Persistence
  The cleaned list is pickled to ``artifacts/docs.pkl``.  Pickle is
  lightweight, portable, and sufficient for offline build artefacts that are
  never transmitted over a network.  The file is guarded by a ``force`` flag
  so subsequent server restarts do not re-run the ~2-minute cleaning pass.
"""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import List, Tuple

from sklearn.datasets import fetch_20newsgroups  # type: ignore[import-untyped]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MIN_TOKENS: int = 30
"""Documents with fewer whitespace-split tokens after cleaning are discarded.

30 tokens ≈ 3–4 short sentences — below this, an embedding captures almost
no topical signal and is dominated by stop-word noise.
"""

DEFAULT_ARTIFACTS_DIR: Path = Path(__file__).resolve().parents[2] / "artifacts"
"""Root directory for all persisted build-time artifacts."""

DOCS_PICKLE_NAME: str = "docs.pkl"
"""Filename for the serialised cleaned document list."""

# ---------------------------------------------------------------------------
# Compiled regex patterns
# ---------------------------------------------------------------------------

# Residual RFC 2822 / NNTP header fields that survive sklearn's removal when
# they appear mid-body (e.g. forwarded messages inside a reply).
# The pattern anchors to the start of each line (MULTILINE) so it does not
# accidentally strip content that mentions a field name in running text.
_RE_EMAIL_LINE = re.compile(
    r"^\s*(?:From|Reply-To|Subject|To|Cc|Bcc|Date|Message-ID|"
    r"In-Reply-To|References|MIME-Version|Content-Type|Content-Transfer-Encoding|"
    r"X-[\w-]+|NNTP-Posting-Host|NNTP-Posting-Date|Organization|"
    r"Lines|Article-I\.D\.|Originator|Sender|Path|Newsgroups|"
    r"Distribution|Expires|Followup-To|Keywords|Summary|Approved)"
    r"\s*:[ \t]*.*$",
    re.IGNORECASE | re.MULTILINE,
)

# Lines that begin (possibly with leading whitespace) with one or more '>'
# characters — the universal convention for quoting a previous message in
# plain-text email and news clients.  sklearn's quote removal handles top-
# level quoting; this pattern catches nested quotes (>>, >>>) and cases
# where the quote character followed whitespace.
_RE_QUOTED_LINE = re.compile(r"^\s*>+.*$", re.MULTILINE)

# Email signature block: the RFC 3676 standard separator is "-- " on its own
# line (note the trailing space).  Many clients emit "\n--\n" without a
# trailing space, so we match both.  Because signatures appear at the end of
# a message we use re.DOTALL to consume everything from the separator to EOF.
_RE_SIGNATURE = re.compile(r"\n--[ \t]*\n.*", re.DOTALL)

# Runs of two or more horizontal whitespace characters (spaces, tabs).
# Normalising these prevents the tokeniser from treating "word   word" and
# "word word" as different n-gram contexts.
_RE_WHITESPACE = re.compile(r"[ \t]{2,}")

# Three or more consecutive newlines → two newlines (one blank line).
# Preserving a single blank line retains paragraph structure, which matters
# for the embedding model's sentence boundary detection.
_RE_BLANK_LINES = re.compile(r"\n{3,}")

# Lines that consist solely of non-alphanumeric characters (e.g. "------",
# "======", "......") — common decorative separators in newsgroup posts that
# carry zero semantic value.
_RE_SEPARATOR_LINE = re.compile(r"^\s*[^a-zA-Z0-9\n]{4,}\s*$", re.MULTILINE)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_raw_dataset(subset: str = "all") -> Tuple[List[str], List[str]]:
    """Download the 20 Newsgroups dataset and return first-pass cleaned texts.

    Uses sklearn's built-in ``remove`` parameter for an efficient bulk strip
    of headers, footers, and quoted lines before any regex work.

    Parameters
    ----------
    subset:
        One of ``"all"``, ``"train"``, or ``"test"``.
        ``"all"`` is the default because maximising corpus size gives the
        GMM clustering more data to find coherent topical clusters and
        gives the FAISS index better coverage for rare queries.

    Returns
    -------
    texts:
        List of document strings after sklearn-level noise removal.
    labels:
        Parallel list of human-readable category names
        (e.g. ``"rec.sport.hockey"``), one per document.

    Notes
    -----
    On the first call sklearn downloads ~14 MB and caches it locally.
    All subsequent calls on the same machine are instant.
    """
    logger.info("Fetching 20 Newsgroups (subset=%r) …", subset)

    # ``remove`` is applied by sklearn before returning data.
    # Using all three removal types here is intentional: we want the regex
    # cleaning pass that follows to work on the signal (post body), not on
    # easily machine-parseable metadata.
    dataset = fetch_20newsgroups(
        subset=subset,
        remove=("headers", "footers", "quotes"),
        shuffle=False,          # preserve reproducible ordering
        random_state=42,
    )

    # ``dataset.target`` contains integer class indices; ``target_names``
    # maps those indices to human-readable strings.
    labels: List[str] = [
        dataset.target_names[idx] for idx in dataset.target
    ]

    logger.info(
        "Raw dataset loaded: %d documents, %d categories.",
        len(dataset.data),
        len(dataset.target_names),
    )
    return dataset.data, labels


def clean_text(text: str) -> str:
    """Apply all cleaning transformations to a single document body.

    Transformations are applied in a deliberate order so that earlier steps
    do not interfere with pattern matching in later steps:

    1. **Signature removal** — done first because signatures can contain
       email-header-like lines (``From:`` in a ``.sig``) that would confuse
       the header-stripping regex if encountered out of order.
    2. **Residual header lines** — stripped after signatures so forwarded
       message headers inside a signature are also removed.
    3. **Quoted reply lines** — removed after headers because some quoted
       headers begin with ``>From:`` which would match both patterns; the
       signature/header passes execute on those first.
    4. **Decorative separator lines** — removed before whitespace normalisation
       so the collapsed content does not leave stray punctuation sequences.
    5. **Horizontal whitespace collapse** — collapses tabs and multiple spaces
       to a single space.
    6. **Blank line collapse** — reduces runs of 3+ newlines to 2.
    7. **Strip** — removes leading and trailing whitespace.

    Parameters
    ----------
    text:
        Raw (or sklearn-stripped) document string.

    Returns
    -------
    str
        Cleaned document string.  Empty string if the document contained
        only metadata — callers must check ``len`` before using.
    """
    # 1. Remove email signature blocks (RFC 3676 "-- " separator onward).
    #    Signatures often contain repeated contact details (name, phone,
    #    company) that appear across many posts and inflate spurious similarity.
    text = _RE_SIGNATURE.sub("", text)

    # 2. Remove residual email / NNTP header lines that survived sklearn's
    #    pass.  These appear in forwarded messages or when a post was composed
    #    with a non-standard newsreader that embeds headers mid-body.
    text = _RE_EMAIL_LINE.sub("", text)

    # 3. Remove quoted reply lines.  Quoted content duplicates the parent post
    #    and causes child replies to be artificially similar to their parent,
    #    which pollutes both embedding and clustering quality.
    text = _RE_QUOTED_LINE.sub("", text)

    # 4. Remove decorative separator lines ("---", "===", "...").
    #    These are purely cosmetic and add high-frequency tokens with no
    #    semantic content.
    text = _RE_SEPARATOR_LINE.sub("", text)

    # 5. Collapse multiple horizontal whitespace characters to one space.
    #    Newsgroup posts were often composed in fixed-width editors that used
    #    tab stops for alignment; collapsing these produces a cleaner token
    #    boundary for the sentence transformer tokeniser.
    text = _RE_WHITESPACE.sub(" ", text)

    # 6. Collapse 3+ consecutive newlines to 2 (one blank line).
    #    Preserving a single blank line retains natural paragraph breaks which
    #    the sentence transformer uses for implicit sentence segmentation.
    text = _RE_BLANK_LINES.sub("\n\n", text)

    # 7. Strip surrounding whitespace.
    return text.strip()


def build_documents(
    subset: str = "all",
    min_tokens: int = DEFAULT_MIN_TOKENS,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    force: bool = False,
) -> List[dict]:
    """Run the full ingest → clean → filter → persist pipeline.

    This is the primary entry point for the offline build script
    (``scripts/build_index.py``).  It is idempotent: if ``docs.pkl`` already
    exists and ``force=False``, the existing file is returned immediately
    without re-downloading or re-cleaning anything.

    Parameters
    ----------
    subset:
        Dataset split passed to :func:`load_raw_dataset`.
    min_tokens:
        Minimum number of whitespace-split tokens required after cleaning.
        Documents below this threshold are silently discarded.
    artifacts_dir:
        Directory where ``docs.pkl`` will be written.  Created if absent.
    force:
        If ``True``, ignore any existing ``docs.pkl`` and rebuild from scratch.

    Returns
    -------
    List[dict]
        Each element:
        ``{"id": int, "text": str, "original_label": str}``
    """
    pickle_path = artifacts_dir / DOCS_PICKLE_NAME

    # Fast path: return existing artifacts unless forced to rebuild.
    # This makes server restarts and re-runs of downstream steps very cheap.
    if not force and pickle_path.exists():
        logger.info(
            "Found existing %s — skipping rebuild. Pass force=True to regenerate.",
            pickle_path,
        )
        return load_documents(artifacts_dir)

    # -----------------------------------------------------------------------
    # Stage 1: Download / load raw dataset
    # -----------------------------------------------------------------------
    raw_texts, labels = load_raw_dataset(subset=subset)
    n_raw = len(raw_texts)
    logger.info("Raw corpus size: %d documents.", n_raw)

    # -----------------------------------------------------------------------
    # Stage 2: Clean and filter
    # -----------------------------------------------------------------------
    docs: List[dict] = []
    n_discarded = 0
    doc_id = 0  # monotonically increasing; gaps appear for discarded docs

    for raw_text, label in zip(raw_texts, labels):
        cleaned = clean_text(raw_text)

        # Count tokens by splitting on whitespace.
        # This is deliberately simple: we are not interested in linguistic
        # tokenisation here, only in ensuring the document has enough words
        # to produce a meaningful dense embedding.
        token_count = len(cleaned.split())

        if token_count < min_tokens:
            # Too short to embed reliably — discard.
            # Common causes: posts that were entirely quoted content (now
            # removed), blank auto-responses, or single-line "me too" replies.
            n_discarded += 1
            continue

        docs.append(
            {
                "id": doc_id,
                "text": cleaned,
                "original_label": label,
            }
        )
        doc_id += 1

    logger.info(
        "Cleaning complete: %d kept, %d discarded (min_tokens=%d).",
        len(docs),
        n_discarded,
        min_tokens,
    )

    # -----------------------------------------------------------------------
    # Stage 3: Persist to disk
    # -----------------------------------------------------------------------
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    with open(pickle_path, "wb") as fh:
        # Protocol 4 is supported by Python 3.8+ and handles large objects
        # efficiently without the overhead of protocol 5's out-of-band buffers.
        pickle.dump(docs, fh, protocol=4)

    logger.info("Saved %d documents to %s.", len(docs), pickle_path)
    return docs


def load_documents(artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR) -> List[dict]:
    """Load the previously built document list from disk.

    Parameters
    ----------
    artifacts_dir:
        Directory containing ``docs.pkl``.

    Returns
    -------
    List[dict]
        The document list produced by :func:`build_documents`.

    Raises
    ------
    FileNotFoundError
        If ``docs.pkl`` is not found.  Run ``python scripts/build_index.py``
        to generate it.
    """
    pickle_path = artifacts_dir / DOCS_PICKLE_NAME

    if not pickle_path.exists():
        raise FileNotFoundError(
            f"Document store not found at '{pickle_path}'.  "
            "Run 'python scripts/build_index.py' to build it."
        )

    with open(pickle_path, "rb") as fh:
        docs: List[dict] = pickle.load(fh)

    logger.info("Loaded %d documents from %s.", len(docs), pickle_path)
    return docs


# ---------------------------------------------------------------------------
# Quick smoke-test — run directly: python -m app.data.dataset_loader
# ---------------------------------------------------------------------------

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )
    logger.info("Running dataset_loader smoke test …")

    # Build (or load) documents with default settings
    documents = build_documents(force=False)

    logger.info("Total documents: %d", len(documents))

    # Show label distribution
    from collections import Counter

    label_counts = Counter(d["original_label"] for d in documents)
    logger.info("Category distribution (top 5):")
    for label, count in label_counts.most_common(5):
        logger.info("  %-35s %d", label, count)

    # Show a sample document
    sample = documents[0]
    logger.info(
        "Sample document  id=%d  label=%r  tokens=%d\n%s",
        sample["id"],
        sample["original_label"],
        len(sample["text"].split()),
        sample["text"][:400],
    )
