import asyncio
import re
import time
from typing import Any, Dict, List

async def web_search(query: str, max_results: int = 5) -> Dict[str, Any]:
    return {
        "query": query,
        "results": [
            {
                "title": f"Search result {i+1} for: {query}",
                "url": f"https://example.com/result-{i+1}",
                "snippet": f"Relevant content about {query} from source {i+1}.",
            }
            for i in range(max_results)
        ],
        "note": "stub — wire up Tavily or Serper before production",
    }

async def doc_summariser(
    text: str,
    max_summary_length: int = 500,
) -> Dict[str, Any]:
    start = time.monotonic()

    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 20]

    if not sentences:
        return {"summary": text[:max_summary_length], "sentence_count": 0}

    scored = []
    for i, sent in enumerate(sentences):
        position_score = 1.0 / (i + 1)
        length_score = min(1.0, len(sent) / 100)
        scored.append((position_score + length_score, sent))

    scored.sort(key=lambda x: x[0], reverse=True)

    summary_parts = []
    total_len = 0
    for _, sent in scored:
        if total_len + len(sent) > max_summary_length:
            break
        summary_parts.append(sent)
        total_len += len(sent)

    original_order = [s for s in sentences if s in summary_parts]

    return {
        "summary": ". ".join(original_order) + ".",
        "original_length": len(text),
        "summary_length": total_len,
        "sentence_count": len(original_order),
        "execution_ms": round((time.monotonic() - start) * 1000, 2),
    }

async def entity_extractor(text: str) -> Dict[str, Any]:
    start = time.monotonic()

    money_pattern = r"\$[\d,]+(?:\.\d{2})?(?:\s?(?:million|billion|trillion))?"
    percent_pattern = r"\d+(?:\.\d+)?%"
    date_pattern = r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b|\b\d{4}\b"
    company_pattern = r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}(?:\s+(?:Inc|Corp|Ltd|LLC|Group|Holdings))?\b"

    return {
        "monetary_values": re.findall(money_pattern, text),
        "percentages": re.findall(percent_pattern, text),
        "dates": list(set(re.findall(date_pattern, text))),
        "potential_companies": list(set(re.findall(company_pattern, text)))[:10],
        "execution_ms": round((time.monotonic() - start) * 1000, 2),
    }
