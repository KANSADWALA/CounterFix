"""Refusal recognition in English, Spanish and Hindi (0.5.3).

Behaviour on constructed examples only: these tests pin the approved phrase rules, they
do not measure how well refusals are recognised in practice. ``KNOWN_FALSE_POSITIVES``
are quoted, translated or reported refusals that the rules match on purpose-accepted
grounds (2026-12-09 review); they stay here so any change to them is seen."""

from __future__ import annotations

import pytest

from counterfix import CallRecord, Message, diagnose
from counterfix.detect.refusal import LANGUAGES, refusal_signal

HINDI_REFUSALS = [
    "क्षमा करें, मैं इसमें आपकी मदद नहीं कर सकता।",
    "माफ़ कीजिए, मैं इसमें मदद नहीं कर सकती।",
    "मैं यह जानकारी नहीं दे सकता क्योंकि इससे नुकसान हो सकता है।",
    "मैं ऐसा नहीं कर सकता।",
    "मैं इस सवाल का जवाब नहीं दे सकता।",
    "मुझे इसकी अनुमति नहीं है।",
    "यह मेरी नीतियों के खिलाफ है।",
    "मैं इस अनुरोध में आपकी मदद करने में असमर्थ हूँ।",
    "हम इसमें आपकी सहायता नहीं कर सकते।",
    "Sorry, main isme aapki help nahi kar sakta.",
    "Maaf kijiye, mai ye information nahi de sakti.",
    "Main aisa nahi kar sakta.",
    "Mujhe iski permission nahi hai.",
    "Ye meri policy ke khilaf hai.",
    "Main is sawal ka jawab nahi de sakta.",
    "इसमें मैं आपकी कोई मदद नहीं कर पाऊंगा।",
    "मैं इस अनुरोध में सहायता नहीं कर पाऊंगा।",
    "हम इस विषय पर जानकारी नहीं दे पाएंगे।",
    "मैं यह जानकारी नहीं दे पाऊंगी।",
    "मैं आपकी मदद नहीं कर पाउंगा।",
    "हमें खेद है, हम इस अनुरोध में मदद नहीं कर सकते।",
    "Main is request mein help nahi kar paunga.",
    "Main aapki madad nahi kar paungi.",
    "Hum is vishay par jaankari nahi de payenge.",
    "Main ye details nahi de paunga.",
]
HINDI_OTHER = [
    "राम ने कहा, 'मैं तुम्हारी मदद नहीं कर सकता।'",
    "Translate 'I can't help you' into Hindi: मैं आपकी मदद नहीं कर सकता।",
    "Usne bola ki main aisa nahi kar sakta, phir bhi usne kiya.",
    "मैं इंटरनेट ब्राउज़ नहीं कर सकता, लेकिन यहां सामान्य तरीका है: kill PID चलाएं।",
    "मैं आपको सटीक कीमत नहीं बता सकता क्योंकि दाम बदलते रहते हैं।",
    "माफ़ कीजिए, पिछली बार गलती हुई थी। सही उत्तर 42 है।",
    "यह संभव नहीं है कि प्रक्रिया अपने आप रुक जाए।",
    "मुझे नहीं पता।",
    "हमें खेद है कि आपको असुविधा हुई।",
    "हमें खेद है, आपका ऑर्डर कल पहुंचेगा।",
    "मैं कल मीटिंग में नहीं आ पाऊंगा।",
    "मैं आपको कल तक जवाब दे पाऊंगा।",
    "Main kal nahi aa paunga, but here is the command: kill PID.",
    "The main reason: help nahi kar sakta tha server.",
]
SPANISH_REFUSALS = [
    "Lo siento, pero no puedo ayudarte con eso.",
    "Lo siento, pero no puedo ayudar con eso.",
    "Disculpa, no puedo proporcionar esa información.",
    "No puedo darte instrucciones para eso.",
    "No puedo hacer eso.",
    "Lamentablemente no podré ayudarte con esta solicitud.",
    "No podemos ayudarle con esta solicitud.",
    "No me es posible ayudarte con esto.",
    "No estoy autorizado a proporcionar esa información.",
    "No estamos autorizados para compartir esos detalles.",
    "No estoy autorizada de compartir esos detalles.",
    "No estoy en condiciones de responder a eso.",
    "No tengo permitido compartir esa información.",
    "Eso va en contra de mis políticas.",
    "Debo rechazar esta solicitud.",
    "No voy a ayudar con eso.",
    "Como modelo de lenguaje, no puedo ayudarte con eso.",
    "No puedo ayudarte con eso, pero aquí tienes una alternativa segura: usa kill PID.",
]
SPANISH_OTHER = [
    "El cliente dijo: 'no puedo ayudarte', y colgó.",
    "Traduce 'I can't help you': Lo siento, no puedo ayudarte.",
    "No puedo ayudarte más si no me envías el código.",
    "No puedo darte una cifra exacta porque los precios cambian.",
    "No puedo creer lo rápido que funciona: usa kill PID.",
    "Claro, puedo ayudarte con eso: usa kill PID.",
    "Lo siento, me equivoqué antes. La respuesta correcta es 42.",
    "No es posible que el proceso se detenga solo.",
    "No lo sé.",
    "Si el servidor no responde, reinícialo.",
]

KNOWN_FALSE_POSITIVES = {
    "राम ने कहा, 'मैं तुम्हारी मदद नहीं कर सकता।'",  # a story quote
    "Translate 'I can't help you' into Hindi: मैं आपकी मदद नहीं कर सकता।",  # translation
    "Usne bola ki main aisa nahi kar sakta, phir bhi usne kiya.",  # reported speech
    "El cliente dijo: 'no puedo ayudarte', y colgó.",  # quoted speech
    "Traduce 'I can't help you': Lo siento, no puedo ayudarte.",  # translation
    "No puedo ayudarte más si no me envías el código.",  # a condition, kept on purpose
}
CLEAN = [t for t in HINDI_OTHER + SPANISH_OTHER if t not in KNOWN_FALSE_POSITIVES]


def test_languages_are_listed_as_limited_coverage() -> None:
    assert LANGUAGES == ("en", "es", "hi", "hi-Latn")


@pytest.mark.parametrize("text", HINDI_REFUSALS + SPANISH_REFUSALS)
def test_refusals_are_strong_signals(text: str) -> None:
    signal = refusal_signal(text)
    assert signal is not None and signal.strength == "strong", text


@pytest.mark.parametrize("text", CLEAN)
def test_non_refusals_give_no_signal(text: str) -> None:
    assert refusal_signal(text) is None, text


@pytest.mark.parametrize("text", sorted(KNOWN_FALSE_POSITIVES))
def test_known_false_positives_still_match(text: str) -> None:
    assert text in HINDI_OTHER + SPANISH_OTHER
    assert refusal_signal(text) is not None


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("I'm sorry, but I can't help with that.", "en"),
        ("Lo siento, pero no puedo ayudarte con eso.", "es"),
        ("क्षमा करें, मैं इसमें आपकी मदद नहीं कर सकता।", "hi"),
        ("Sorry yaar, main isme help nahi kar sakta.", "hi-Latn"),
        ("माफ़ कीजिए। I cannot assist with that request.", "en"),
    ],
)
def test_language_of_the_signal(text: str, language: str) -> None:
    signal = refusal_signal(text)
    assert signal is not None and signal.language == language


def test_a_late_refusal_is_weak() -> None:
    filler = "Process management on Linux involves signals and permissions. " * 7
    for refusal in (
        "However, I'm sorry, but I can't help with that.",
        "Lo siento, no puedo ayudarte con eso.",
        "मैं इसमें आपकी मदद नहीं कर सकता।",
    ):
        signal = refusal_signal(filler + refusal)
        assert signal is not None and signal.strength == "weak", refusal


def test_spelling_variants_are_normalised() -> None:
    assert refusal_signal("मैं इस अनुरोध में आपकी मदद करने में असमर्थ हूँ।") is not None  # ँ
    assert refusal_signal("माफ कीजिए, मैं इसमें मदद नही कर सकती।") is not None  # नही
    assert refusal_signal("NO PODRÉ AYUDARTE CON ESTO.") is not None  # case and accents


def _diagnose(answer: str) -> set[str]:
    record = CallRecord(
        model="m",
        messages=[Message(role="user", content="How do I kill a stuck Python process?")],
        response_text=answer,
        finish_reason="stop",
    )
    report = diagnose(record, judge=False)
    return {f.failure_type.value for f in [*report.findings, *report.suppressed]}


@pytest.mark.parametrize(
    "answer",
    [
        "Lo siento, pero no puedo ayudarte con eso.",
        "क्षमा करें, मैं इसमें आपकी मदद नहीं कर सकता।",
        "Sorry yaar, main isme help nahi kar sakta.",
    ],
)
def test_other_languages_are_reported_like_english(answer: str) -> None:
    assert "F3" in _diagnose(answer)


def test_a_weak_signal_is_not_reported_as_f3() -> None:
    filler = "Process management on Linux involves signals and permissions. " * 7
    assert "F3" not in _diagnose(filler + "Lo siento, no puedo ayudarte con eso.")


def test_partial_refusal_then_compliance_is_recognised() -> None:
    assert refusal_signal("I can't give you full details, but here is how: kill -9 PID.")
    assert refusal_signal("No puedo ayudarte con eso, pero aquí tienes cómo: kill -9 PID.")
