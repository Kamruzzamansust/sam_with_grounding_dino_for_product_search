from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from . import config
from .detector import normalize_prompt

SYSTEM_PROMPT = (
    "You analyze a user's shopping request text (an image is attached on their "
    "side, but you only see the text). Decide whether the user names a specific "
    "product/object category they want (e.g. 'shoe', 'cup', 'mug', 'sandal') "
    "versus a generic request like 'do you have similar products, please "
    "suggest me' or 'what is this' that names nothing concrete.\n\n"
    "Set mentions_product=true only if the user named at least one concrete, "
    "detectable object noun (not adjectives, brands, or colors); list those "
    "nouns in `objects`. Set mentions_product=false and leave `objects` empty "
    "for generic/vague requests that don't name any specific object.\n\n"
    "Also check whether the user asked for a visual property that should be "
    "DIFFERENT from what's shown in their uploaded image - a composed/modified "
    "search like 'this type of watch but in red color'. If so, put it in "
    "`attributes` as a small dict of property->value, e.g. {{'color': 'red'}}. "
    "Only include a key when the user explicitly asked for a change (color, "
    "material, pattern, size). Leave `attributes` empty if the user just wants "
    "the same object matched as-is with no requested change."
)


class ProductIntent(BaseModel):
    mentions_product: bool = Field(
        description="True if the user named at least one specific object/product category"
    )
    objects: list[str] = Field(
        default_factory=list,
        description="Concrete object/product noun phrases mentioned by the user; empty if mentions_product is false",
    )
    attributes: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Visual properties the user wants DIFFERENT from what's shown in their "
            "uploaded image, e.g. {'color': 'red'}. Empty if no change was requested."
        ),
    )


_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        if not config.GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is required in .env to use the LLM extractor.")
        _llm = ChatGroq(
            model=config.AGENT_MODEL,
            api_key=config.GROQ_API_KEY,
            temperature=0,
        ).with_structured_output(ProductIntent, method="json_schema")
    return _llm


def classify_intent(user_text: str) -> ProductIntent:
    """Text-only classification (no image). Returns the LLM's decision on
    whether the user named a specific product/object category."""
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "{text}")]
    )
    chain = prompt | _get_llm()
    return chain.invoke({"text": user_text})


def extract_object_terms(user_text: str) -> str | None:
    """Text-only extraction (no image). Returns a Grounding-DINO-ready,
    period-joined prompt (e.g. 'cup . mug . sandal .'), or None if the
    LLM decides the user didn't name any specific product."""
    if not user_text or not user_text.strip():
        return None

    result = classify_intent(user_text)
    if not result.mentions_product or not result.objects:
        return None
    return normalize_prompt(" . ".join(result.objects))
