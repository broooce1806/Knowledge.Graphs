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
- Each entity must have a unique "id" (a short slug, e.g. "use-case-fraud") and a "type" matching an ontology class.
- Each relationship must reference source and target entity ids using the exact relationship name from the schema.
- If a value is not explicitly stated, do NOT fabricate it — omit it.
- Return ONLY valid JSON, no markdown fences, no explanation.

OUTPUT FORMAT:
{
  "entities": [
    {
      "id": "string — unique slug",
      "type": "string — ontology class name",
      "properties": {
        "propertyName": "value"
      }
    }
  ],
  "relationships": [
    {
      "source": "entity id",
      "relationship": "ontology object property name",
      "target": "entity id"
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
