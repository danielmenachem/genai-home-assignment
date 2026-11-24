import os
from pathlib import Path

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeResult
from azure.core.credentials import AzureKeyCredential

def analyze_document(file_path: str | Path) -> AnalyzeResult:
    client = DocumentIntelligenceClient(
        endpoint=os.environ["AZURE_DI_ENDPOINT"],
        credential=AzureKeyCredential(os.environ["AZURE_DI_KEY"])
    )

    with Path(file_path).open("rb") as document:
        poller = client.begin_analyze_document(
            model_id="prebuilt-layout",
            body=document,
            content_type="application/octet-stream"
        )
    
        return poller.result()