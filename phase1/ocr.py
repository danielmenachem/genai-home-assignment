import logging
import os
from pathlib import Path

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeResult
from azure.core.credentials import AzureKeyCredential

logger = logging.getLogger(__name__)


def analyze_document(file_path: str | Path) -> AnalyzeResult:
    client = DocumentIntelligenceClient(
        endpoint=os.environ["AZURE_DI_ENDPOINT"],
        credential=AzureKeyCredential(os.environ["AZURE_DI_KEY"])
    )

    logger.info("OCR request started")
    try:
        with Path(file_path).open("rb") as document:
            poller = client.begin_analyze_document(
                model_id="prebuilt-layout",
                body=document,
                content_type="application/octet-stream"
            )
            result = poller.result()
    except Exception:
        logger.error("OCR request failed")
        raise

    logger.info("OCR request completed")
    return result


def selected_labels(result: AnalyzeResult) -> list[str]:
    labels = []

    for page in result.pages or []:
        for mark in page.selection_marks or []:
            if mark.state != "selected" or not mark.polygon:
                continue

            mark_left = min(mark.polygon[::2])
            mark_top = min(mark.polygon[1::2])
            mark_bottom = max(mark.polygon[1::2])
            max_gap = 2 * (mark_bottom - mark_top)
            candidates = []

            for word in page.words or []:
                if not word.polygon:
                    continue

                word_right = max(word.polygon[::2])
                word_y = word.polygon[1::2]
                word_middle_y = (min(word_y) + max(word_y)) / 2
                gap = mark_left - word_right

                if mark_top <= word_middle_y <= mark_bottom and 0 <= gap <= max_gap:
                    candidates.append((gap, word.content))
            
            if candidates:
                _, label = min(candidates)
                labels.append(label)
            
    return labels
