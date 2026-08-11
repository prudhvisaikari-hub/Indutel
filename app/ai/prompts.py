EXTRACTION_PROMPT = """You are an industrial product data extraction system.

Product:
{product_name}

Attribute to extract: {attribute}

Extract only information explicitly supported by the evidence below.
Do not infer missing values.
Do not invent specifications.
Preserve the original value and unit exactly as written.
If two sources disagree, return both values and set conflict=true.
If nothing in the evidence supports this attribute, return value=null and reason_code="MISSING".

Return ONLY valid JSON with this exact structure and nothing else —
no markdown fences, no preamble, no explanation:

{{
  "value": "string or null",
  "normalized_value": "string or null",
  "unit": "string or null",
  "confidence": 0.0,
  "source_id": "string",
  "page": 0,
  "quote": "exact supporting text from the evidence",
  "reason_code": "SUPPORTED or MISSING or CONFLICTING",
  "conflict": false
}}

Evidence:
{evidence}
"""

CORRECTION_PROMPT = """Your previous response was not valid JSON matching the required schema.
Return ONLY the corrected JSON object, with no other text.

Required schema:
{{
  "value": "string or null",
  "normalized_value": "string or null",
  "unit": "string or null",
  "confidence": 0.0,
  "source_id": "string",
  "page": 0,
  "quote": "exact supporting text",
  "reason_code": "SUPPORTED or MISSING or CONFLICTING",
  "conflict": false
}}

Previous response:
{previous_response}
"""
