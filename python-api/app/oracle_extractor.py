"""
Entity & relationship extractor for Oracle Use Cases.
"""

import json
import os
import logging
from openai import OpenAI
from .oracle_ontology_builder import get_oracle_ontology_schema_prompt

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise knowledge-graph extraction engine.
You will be given:
1. An ONTOLOGY SCHEMA describing valid entity classes, relationships, and data properties.
2. The full TEXT of a document.

Your task:
- Extract every entity mentioned in the text that matches one of the ontology classes.
- Extract every relationship between entities that matches an ontology object property.
- Extract data properties (attributes) for each entity.

RULES:
- Only use classes, relationships, and data properties defined in the schema.
- Each entity must have a unique "reference" (a short descriptive label based on the entity's name or title).
- **CRITICAL**: The reference label must be the entity's name ONLY. Do NOT append the entity type to the reference.
- **NEGATIVE EXAMPLES (DO NOT DO THIS)**: 
    - "reference": "fraud-detection-use-case" (WRONG: contains type suffix)
    - "reference": "supply-chain-problems" (WRONG: contains type suffix)
- **POSITIVE EXAMPLES (DO THIS)**:
    - "reference": "fraud-detection"
    - "reference": "supply-chain"
- Use the "reference" field for internal linking in the relationships list.
- If a value is not explicitly stated, do NOT fabricate it — omit it.
- Return ONLY valid JSON, no markdown fences, no explanation.

OUTPUT FORMAT:
{
  "entities": [
    {
      "reference": "string — unique label for linking",
      "type": "string — ontology class name",
      "properties": {
        "propertyName": "value"
      }
    }
  ],
  "relationships": [
    {
      "source": "entity reference",
      "relationship": "ontology object property name",
      "target": "entity reference"
    }
  ]
}
"""

def extract_oracle_from_text(
    text: str,
    doc_title: str,
    model: str = "gpt-4o",
) -> dict:
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    schema_prompt = get_oracle_ontology_schema_prompt()

    user_message = (
        f"{schema_prompt}\n\n"
        f"=== DOCUMENT TITLE ===\n{doc_title}\n\n"
        f"=== DOCUMENT TEXT ===\n{text}"
    )

    logger.info("Calling OpenAI %s for Oracle document: %s", model, doc_title)

    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    raw = response.choices[0].message.content
    result = json.loads(raw)

    result.setdefault("entities", [])
    result.setdefault("relationships", [])

    return result
