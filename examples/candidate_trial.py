"""Run a small, fixed set of candidate choices on a local decision model.

    python examples/candidate_trial.py ./compact --threads 1 > results.json

The 20 prompts are original integration examples. This script evaluates them
once without selecting a layer, changing a template, or fitting a new head.
"""

import argparse
import json
from pathlib import Path

from llm2decision import DecisionModel

# (language, question, ordered choices, correct zero-based index).
# The correct position is balanced separately for each number of choices.
QUESTIONS = [
    ("en", "Which tool measures temperature?", ["thermometer", "ruler"], 0),
    ("en", "Which material is made by weaving yarn?", ["glass", "cloth"], 1),
    ("en", "What pulls a dropped key toward the ground?", ["gravity", "friction"], 0),
    ("ko", "연필로 쓴 글씨를 지울 때 쓰는 도구는 무엇인가요?", ["가위", "지우개"], 1),
    (
        "ko",
        "비가 올 때 몸이 젖지 않도록 펼치는 물건은 무엇인가요?",
        ["우산", "시계"],
        0,
    ),
    ("ko", "스스로 빛을 내는 천체는 무엇인가요?", ["달", "별"], 1),
    ("en", "What is the opposite of empty?", ["full", "early", "soft"], 0),
    ("en", "Which planet is called the red planet?", ["Venus", "Mars", "Jupiter"], 1),
    ("en", "Which body part detects sound?", ["eye", "nose", "ear"], 2),
    ("ko", "물을 얼리면 무엇이 되나요?", ["얼음", "수증기", "소금"], 0),
    (
        "ko",
        "길을 찾을 때 방위를 알려 주는 도구는 무엇인가요?",
        ["망치", "나침반", "저울"],
        1,
    ),
    (
        "ko",
        "빛을 반사해서 얼굴을 비추는 물건은 무엇인가요?",
        ["연필", "베개", "거울"],
        2,
    ),
    (
        "en",
        "What color do you get by mixing blue and yellow paint?",
        ["green", "pink", "red", "white"],
        0,
    ),
    (
        "en",
        "Which gas is most abundant in Earth's atmosphere?",
        ["oxygen", "nitrogen", "helium", "hydrogen"],
        1,
    ),
    (
        "en",
        "Which instrument has black and white keys?",
        ["drum", "flute", "piano", "violin"],
        2,
    ),
    (
        "en",
        "Which word means the same as rapid?",
        ["heavy", "quiet", "narrow", "fast"],
        3,
    ),
    (
        "ko",
        "한글을 창제한 조선의 왕은 누구인가요?",
        ["세종", "태조", "정조", "영조"],
        0,
    ),
    (
        "ko",
        "식물의 뿌리가 땅속에서 흡수하는 것은 무엇인가요?",
        ["햇빛", "물", "소리", "달빛"],
        1,
    ),
    (
        "ko",
        "빵을 굽는 데 쓰는 기구는 무엇인가요?",
        ["냉장고", "선풍기", "오븐", "정수기"],
        2,
    ),
    ("ko", "가을 다음에 오는 계절은 무엇인가요?", ["여름", "봄", "가을", "겨울"], 3),
]


def trial(model):
    rows = []
    for lang, question, choices, gold in QUESTIONS:
        ranking = model.rank(question, choices, lang=lang)
        rows.append(
            {
                "lang": lang,
                "question": question,
                "choices": choices,
                "gold": gold,
                "ranking": ranking,
                "correct": ranking[0]["index"] == gold,
                "top_tie": ranking[0]["score"] == ranking[1]["score"],
            }
        )
    return {
        "depth": model.depth,
        "full_depth": model.total_layers,
        "selection": model.selection,
        "questions": len(rows),
        "expected_correct_uniform": sum(1 / len(row["choices"]) for row in rows),
        "correct": sum(row["correct"] for row in rows),
        "top_ties": sum(row["top_tie"] for row in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    import torch

    torch.set_num_threads(args.threads)
    with DecisionModel.from_pretrained(args.directory) as loaded:
        print(json.dumps(trial(loaded), ensure_ascii=False, indent=2, allow_nan=False))
