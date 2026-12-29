"""Aligned demonstrations and first-token answers for eight languages."""

LANGS = ["en", "zh", "ja", "ko", "es", "fr", "de", "ru"]
# No newline after the final colon. First positive and negative token must differ.
DEMO = {
    "en": [
        " Yes",
        " No",
        "Is 8 greater than 3?",
        "Is Tokyo the capital of France?",
        "Is an eagle a mammal?",
        "Is a cat a mammal?",
    ],
    "zh": [
        "是",
        "否",
        "8比3大吗？",
        "东京是法国的首都吗？",
        "鹰是哺乳动物吗？",
        "猫是哺乳动物吗？",
    ],
    "ja": [
        "はい",
        "いいえ",
        "8は3より大きいですか？",
        "東京はフランスの首都ですか？",
        "ワシは哺乳類ですか？",
        "猫は哺乳類ですか？",
    ],
    "ko": [
        "네",
        "아니요",
        "8은 3보다 큰가요?",
        "도쿄는 프랑스의 수도인가요?",
        "독수리는 포유류인가요?",
        "고양이는 포유류인가요?",
    ],
    "es": [
        " Sí",
        " No",
        "¿Es 8 mayor que 3?",
        "¿Es Tokio la capital de Francia?",
        "¿Es el águila un mamífero?",
        "¿Es el gato un mamífero?",
    ],
    "fr": [
        " Oui",
        " Non",
        "8 est-il supérieur à 3 ?",
        "Tokyo est-elle la capitale de la France ?",
        "Un aigle est-il un mammifère ?",
        "Un chat est-il un mammifère ?",
    ],
    "de": [
        " Ja",
        " Nein",
        "Ist 8 größer als 3?",
        "Ist Tokio die Hauptstadt von Frankreich?",
        "Ist ein Adler ein Säugetier?",
        "Ist eine Katze ein Säugetier?",
    ],
    "ru": [
        " Да",
        " Нет",
        "8 больше 3?",
        "Токио — столица Франции?",
        "Орёл — млекопитающее?",
        "Кошка — млекопитающее?",
    ],
}


def prepare(tokenizer, questions, lang):
    """Encode the identical demonstrations, question template and native answers."""
    if not hasattr(tokenizer, "encode"):
        tokenizer = tokenizer.compile()
    fmt = DEMO[lang]

    def enc(s):
        return tokenizer.encode(s, add_special_tokens=False).ids

    def prompt(q):
        return "Q: " + q + "\nA:"

    text = "".join(
        prompt(q) + fmt[v] + "\n" for q, v in zip(fmt[2:], [0, 1, 1, 0], strict=False)
    )
    prefix = enc(text)
    marker = enc("A:")
    choices = []
    for answer in fmt[:2]:
        ids = enc("A:" + answer)
        if ids[: len(marker)] != marker or len(ids) <= len(marker):
            raise ValueError("Tokenizer merged answer into prompt")
        choices.append(ids[len(marker)])
    if choices[0] == choices[1]:
        raise ValueError("Answers must have distinct first tokens")
    suffixes = []
    for question in questions:
        ids = enc(text + prompt(question))
        if ids[: len(prefix)] != prefix or ids[-1] != marker[-1]:
            raise ValueError("Unsupported tokenizer or prompt boundary")
        if len(ids) >= 192:
            raise ValueError("Use fewer than 192 tokens including the demonstrations")
        suffixes.append(ids[len(prefix) :])
    return prefix, suffixes, choices


def tokenize_fit(tokenizer, items):
    """Emit all eight translations of each item before moving to the next item."""
    by_language = []
    for lang in LANGS:
        prefix, suffixes, choices = prepare(
            tokenizer, [r["q"][lang] for r in items], lang
        )
        by_language.append(
            [{"prefix": prefix, "suffix": s, "choice": choices} for s in suffixes]
        )
    return [row for group in zip(*by_language, strict=True) for row in group]
