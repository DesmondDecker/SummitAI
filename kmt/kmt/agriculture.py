"""Safety-first agricultural knowledge helpers for Summit."""
from __future__ import annotations

import re


AGRICULTURE_TERMS = {
    "soil", "fertilizer", "manure", "compost", "seed", "crop", "farm", "farming",
    "irrigation", "pest", "disease", "leaf", "rice", "cassava", "maize",
    "corn", "cocoa", "planting", "harvest", "weeds", "fertilise", "fertilize",
}

KRIO_TERMS = {
    "fam", "fam wok", "grɔn", "sid", "crop", "fɔd", "planti", "plent", "kassa va",
    "kassava", "kasava", "ɔl", "wit", "wek", "pest", "diziz", "lid", "wat a",
}

PLANT_KNOWLEDGE = {
    "rice": {
        "key": "rice",
        "soil": "Rice needs level, well-prepared land and dependable water. Test soil or ask an agricultural officer for local fertilizer and seed guidance.",
        "planting": "Use clean certified seed, plant at the recommended local spacing, and keep fields weed-free during early growth.",
        "water": "Maintain shallow, controlled water only where the variety and bunds support it. Drain fields promptly if waterlogging or disease appears.",
        "pests": "Inspect leaves and stems weekly. Remove badly damaged plants and identify the pest before applying treatment.",
    },
    "cassava": {
        "key": "cassava",
        "soil": "Cassava grows on many soils but performs poorly in waterlogged land. Add organic matter and avoid excessive nitrogen fertilizer.",
        "planting": "Use healthy, clean stem cuttings from a known variety. Place cuttings with guidance from a local farmer or extension officer.",
        "pests": "Look for wilting, mosaic patterns, stunted growth, white insects, or soft stem damage. Do not diagnose solely from one symptom.",
        "harvest": "Harvest when tubers reach the intended size and handle them carefully to reduce rot.",
    },
    "maize": {
        "key": "maize",
        "soil": "Maize needs good drainage and moderate fertility. Avoid planting in compacted or constantly wet soil.",
        "planting": "Use certified seed suited to the rainfall season and follow local spacing recommendations.",
        "pests": "Scout for caterpillars, stem damage, and unusual leaf loss. Use approved integrated pest methods and follow label safety directions.",
    },
    "cocoa": {
        "key": "cocoa",
        "soil": "Cocoa needs deep, well-drained soil and moderate shade while establishing young trees.",
        "pests": "Black pods, leaf spots, borer damage, or dieback need field inspection. Treatment varies by disease and crop stage.",
    },
}


def is_agriculture_question(text: str) -> bool:
    lowered = (text or "").lower()
    words = set(re.findall(r"[a-zA-Z]+", lowered))
    return bool(words & AGRICULTURE_TERMS) or bool(words & KRIO_TERMS) or any(
        phrase in lowered for phrase in ("crop disease", "soil fertility", "plant care", "leaf spots")
    )


def answer_agriculture(text: str, lang: str = "en") -> str:
    """Return cautious, locally useful guidance; never present a pesticide or crop diagnosis as certain."""
    lowered = (text or "").lower()

    plant = None
    for name, knowledge in PLANT_KNOWLEDGE.items():
        if name in lowered:
            plant = knowledge
            break
    if plant is None and "corn" in lowered:
        plant = PLANT_KNOWLEDGE["maize"]

    topic = "pests" if any(word in lowered for word in ("pest", "insect", "worm", "bug", "disease", "leaf", "spots")) else None
    if topic is None:
        topic = "water" if any(word in lowered for word in ("water", "irrigation", "rain", "dry")) else None
    if topic is None:
        topic = "planting" if any(word in lowered for word in ("plant", "seed", "spacing", "sow")) else None
    if topic is None:
        topic = "soil" if any(word in lowered for word in ("soil", "fertilizer", "manure", "compost", "ground")) else None
    if topic is None:
        topic = "harvest" if any(word in lowered for word in ("harvest", "ripe", "mature")) else None

    if plant:
        advice = plant.get(topic)
        if advice:
            body = advice
        else:
            body = plant.get("soil") or "Use local crop advice for this plant and confirm the exact variety, stage, and field conditions."
    elif "compost" in lowered or "manure" in lowered:
        body = "Compost or well-rotted manure can improve soil organic matter. Avoid fresh manure, excessive application, and contact with edible leaves before local guidance says it is safe."
    elif "water" in lowered or "irrigation" in lowered:
        body = "Check soil moisture before watering. Avoid standing water and overwatering; drain excess water and use a schedule suited to the crop and local rainfall."
    elif "pest" in lowered or "disease" in lowered or "leaf" in lowered:
        body = "Inspect several plants and affected leaves, stems, roots, and recent weather. Remove damaged parts safely and contact the local agricultural extension officer before using a pesticide."
    elif "soil" in lowered:
        body = "Improve drainage and soil structure with organic matter where appropriate. A soil test or local extension recommendation is safer than guessing fertilizer amounts."
    else:
        body = "Use the crop name, growth stage, soil, recent weather, and a clear symptom description. I can help organize the information, but field diagnosis needs local agricultural expertise."

    if str(lang).lower().startswith("kr"):
        prefix = "Agrikultura advays:"
        warning = "Dis nɔto dɔktɔ / chemist advis; tɔk to yu lokal agrikɔltyɔ ɛkstɛnshɔn ɔfisa bifo yu yuz kemikal."
    else:
        prefix = "Agricultural guidance:"
        warning = "This is general guidance, not a confirmed diagnosis. Consult your local agricultural extension officer before applying pesticide or other restricted chemicals."
    return f"{prefix} {body}\n{warning}"
