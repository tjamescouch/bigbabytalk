#!/usr/bin/env python3
"""Audit verbatim training-corpus provenance on `r2_08` chat transcripts and
render the empirical study figures under `results/`:
  - `results/epochs/epochs.png`              (TinyStories: 22.5 MB 45.2x vs. 400 MB 2.41x curves)
  - `results/epochs/valid_provenance.png`    (TinyStories valid 45.2x REPL verbatim span & splice map)
  - `results/epochs/train400_provenance.png` (TinyStories train 400 MB 2.41x REPL verbatim span & splice map)
  - `results/oasst2/oasst2.png`              (100% human OpenAssistant OASST2 4.20M-param 1-hr curve)
  - `results/oasst2/oasst2_provenance.png`   (100% human OpenAssistant OASST2 REPL provenance map)
  - `results/plays/plays.png`                (CC0 Standard Ebooks Drama 113 plays 4.20M-param 20-min curve)
  - `results/plays/plays_provenance.png`     (CC0 Standard Ebooks Drama REPL verbatim span & splice map)

Usage:
  python3 experiments/trace_provenance.py
  python3 experiments/trace_provenance.py --oasst2-only
  python3 experiments/trace_provenance.py --plays-only
  python3 experiments/trace_provenance.py --markdown
  python3 experiments/trace_provenance.py --text "Once upon a time, ..."
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bigbabytalk.bpe import BPETokenizer  # noqa: E402
from bigbabytalk.provenance import (  # noqa: E402
    ProvenanceFactor,
    ProvenanceReport,
    flatten_training_whitespace,
    format_provenance_markdown,
    format_provenance_terminal,
    trace_text_provenance,
)

# Unedited first 6-turn interactive REPL session on 22.5 MB valid split (45.2 passes, step 50,049)
# (weights sha256: d01487275333171e33ea0a1d3209d463269fc3bd843551feb6d604319dc5b810)
UNEDITED_REPL_TURNS: tuple[tuple[str, str], ...] = (
    (
        "Hi",
        'Once upon a time, there was a little boy named Tim. He loved to play outside and find new things. '
        'One day, he found a big hole in the ground. Tim was curious about what was inside the hole. He went '
        'into the hole and saw a small bug. The bug was very patient. Tim wanted to see if the bug could open '
        'any door he could do. So, he asked the bug, "What are you?" The bug said, "I am going on a trip with '
        'my family." Tim smiled and said, "You are a good friend." They walked down the hill together. When '
        'they reached the hole, the bug found out it was not a big hole anymore. Tim was happy and played near '
        'the hole all day long.',
    ),
    (
        "Who are you?",
        'Hey is a very honest boy. He likes to play with his friends and read books together. One day, he found '
        'an old power in the attic. It was a small motor that could sing for their team. The motor was soft and '
        'smelled nice. Tim wanted to taste it. So, he asked his friends to show them the pretty picture. They '
        'all looked at the picture and laughed. After they finished, Tim felt very hungry. He went back to bed '
        'and dream of his fun day with his new toy.',
    ),
    (
        "My name is James",
        'Caterpillars," Mommy said, pointing to the entrance. "What\'s inside?" James asked, looking at each '
        'other. "That\'s a perfect toy!" he shouted. "I\'m a regular toy," said Lily. "Let\'s go home and play '
        'with it." The two of them left their owners and went home with a big smile on their faces.',
    ),
    (
        "Can you tell me what's going on here?",
        "That was the best part of him! The end.",
    ),
    (
        "You're very funny.",
        'Now, I wonder how it would rise and make friends." Tom was so happy that he could understand why '
        'everyone was looking at his regular parts of his life. And every time he looked around, he knew that '
        'he could always find a way to get them there.',
    ),
    (
        "This has been real",
        'Every day he would go on his secret world. One morning he went to the park with his mom and his mom. '
        'She was very proud of him for being a good boy. When they arrived at the park, Tom saw a big slide. '
        'He wanted to try it but his mom said, "No, Tom! Don\'t touch that slide!" But Tom did not listen. He '
        'wanted to climb the slide. So he ran to the slide and tried to stretch again. This time, he did not '
        'see a man who was very intelligent. The man saw what Tom was doing and came over. He looked at the '
        'boy\'s hand and the girl laughed. He thought it was funny. He said, "I told you to be careful when I '
        'can get the slide!" But the boy didn\'t listen. Instead, something unexpected happened! A big dog '
        'jumped out of the slide and took the slide back to Tom. The boy caught the',
    ),
)

# Unedited interactive REPL session on 400 MB train slice (2.41 passes, step 48,899)
# (weights sha256: 7d91cba06e3c15ee81593f5eeb2d1862187b8b7b90f5906033ead11a59b1ecb4)
UNEDITED_REPL_TURNS_400MB: tuple[tuple[str, str], ...] = (
    (
        "Hi I'm James.",
        'Once upon a time, there was an adorable little boy named Tim. He loved to play with his toy cars and '
        'trucks in the park. One day, he found a big red ball in his yard. Tim thought it would be fun to use '
        'the red ball to play with. Tim started to push the ball around and catch it. Suddenly, the ball went '
        'into the hole! It hit a tall tree and broke a window. The window fell down and it broke into many '
        'pieces. Tim was very sad. He tried to fix the broken window, but it did not work. His mom saw him and '
        'came over. She saw the broken window and said, "Tim, you need to fix your hand. You must be more '
        'careful next time." Tim nodded and promised to be more careful with his toys.',
    ),
    (
        "Are you alright little one?",
        'Here he woke up in the morning. The sky was blue and it was a happy day for the sun. But then, '
        'something unexpected happened! A big wind came and took her back to the ground. She ran back to her '
        'house and started to climb. Inside, she found many pretty things. The sun shined on the walls, and '
        'soon the door was full of bright colors. The sun smiled and said, "Thank you, wind!" Now, the sun had '
        'two friends who loved the sky. They played together every day in the sky.',
    ),
)

# Unedited 5-turn interactive REPL session on 100% human OpenAssistant OASST2 (Apache-2.0)
# (preset=large, 4,201,816 params, L=256, V=2048, 45.24 passes, step 27,826)
# (weights sha256: f176cba30a75d7eed797d38421565aedc5099e5950058728ac2c8fcd973d2d2e)
UNEDITED_REPL_TURNS_OASST2: tuple[tuple[str, str], ...] = (
    (
        "Hi. I'm James.",
        "Hey there, what is a weight of people who are you interested in?",
    ),
    (
        "Around 150lbs usually.",
        "Okay! Thank you for the comments that you did Note: YouTube.com "
        "https://www.urls.googleapis.com/beginners-the-Fi-MBSD - Drazmabloy.goating or a 250d girl is a "
        "highly individualized training method, and it's important to consider the following biases: - "
        "**Use a variety of unique and genetic makeup (pecific modifications)** - **Elect** (Attack on Bern "
        'English): The most common Industries are familiar with the Honkapsos in February 17th John Wayne. '
        '"The Lottery" by Richard David Guard Muslin Trazma (1916): This classic tendencies includes the '
        "Carnatic anim",
    ),
    (
        "Are you OK little one?",
        'Okay, let me try to write a poem! "Thorras", I needed to stop at the ground and gave me some time. '
        "The last thing sounds is delighted to her. It wasn't easy, but it wasn't easily underwater. You "
        'won\'t be out here, you remember that we can hide for the rest of your way." But no longer got '
        "there, so much.",
    ),
    (
        "Say goodnight!",
        "You are welcome, thank you",
    ),
    (
        "Bye.",
        "No problem! If my friend! Can you please provide me with a list of numbers and for some example "
        "sentences? Thank you! I hope these more eligible to understand below.",
    ),
)

# Unedited 3-turn interactive REPL session on CC0 Standard Ebooks Drama (113 prose plays, CC0-1.0)
# (preset=large, 4,201,816 params, L=256, V=2048, 14.77 passes, step 9,358)
# (weights sha256: df8d3ee1323d2588260c2c8630a91213d739d9db86ad06b0df4e5a940859f952)
UNEDITED_REPL_TURNS_PLAYS: tuple[tuple[str, str], ...] = (
    (
        "How are you Baby?",
        "Oh, my poor head! I wish I were dead!",
    ),
    (
        "Oh?",
        "The life of this house is like a stock. It's real to be known as the sun in a cage, and a peasant, "
        "or a saint. There's no living creature in it, and no one knows what human beings are with them. "
        "You are the best you take.",
    ),
    (
        "My name is James",
        "Stephen: you're making fun of me. You are the best I simply will not think of when your voices. "
        "Take care: if one has nothing else to do, let him see what can be allowed. But it must be born for "
        "country. Besides, they don't exist, why are they not? Because the latest centurions, or the stage "
        "of death, have you any more wife than her own than the veil of another?",
    ),
)

FALLBACK_CURVE_HISTORY: list[dict] = [
    {"elapsed_s": 8.0, "step": 16, "phase": "pretrain", "lr": 4.63e-4, "train_nats_per_char": 1.7774, "val_tail_nats_per_char": 1.7971, "chat_val_tail_nats_per_char": 1.9065},
    {"elapsed_s": 16.0, "step": 84, "phase": "pretrain", "lr": 9.31e-4, "train_nats_per_char": 1.1722, "val_tail_nats_per_char": 1.1617, "chat_val_tail_nats_per_char": 1.9065},
    {"elapsed_s": 27.0, "step": 292, "phase": "pretrain", "lr": 1.01e-3, "train_nats_per_char": 0.8944, "val_tail_nats_per_char": 0.8606, "chat_val_tail_nats_per_char": 1.0503},
    {"elapsed_s": 69.0, "step": 1106, "phase": "pretrain", "lr": 1.58e-3, "train_nats_per_char": 0.7076, "val_tail_nats_per_char": 0.6540, "chat_val_tail_nats_per_char": 1.0503},
    {"elapsed_s": 95.0, "step": 1641, "phase": "pretrain", "lr": 1.96e-3, "train_nats_per_char": 0.6598, "val_tail_nats_per_char": 0.6216, "chat_val_tail_nats_per_char": 0.8271},
    {"elapsed_s": 185.0, "step": 3487, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.6227, "val_tail_nats_per_char": 0.5823, "chat_val_tail_nats_per_char": 0.8150},
    {"elapsed_s": 286.0, "step": 5476, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5525, "val_tail_nats_per_char": 0.5681, "chat_val_tail_nats_per_char": 0.7937},
    {"elapsed_s": 396.0, "step": 7371, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5531, "val_tail_nats_per_char": 0.5458, "chat_val_tail_nats_per_char": 0.7829},
    {"elapsed_s": 504.0, "step": 9080, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5450, "val_tail_nats_per_char": 0.5306, "chat_val_tail_nats_per_char": 0.7963},
    {"elapsed_s": 605.0, "step": 10689, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5255, "val_tail_nats_per_char": 0.5274, "chat_val_tail_nats_per_char": 0.7839},
    {"elapsed_s": 739.0, "step": 12829, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5225, "val_tail_nats_per_char": 0.5162, "chat_val_tail_nats_per_char": 0.7875},
    {"elapsed_s": 897.0, "step": 15666, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5170, "val_tail_nats_per_char": 0.5109, "chat_val_tail_nats_per_char": 0.7760},
    {"elapsed_s": 1097.0, "step": 19218, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5102, "val_tail_nats_per_char": 0.5001, "chat_val_tail_nats_per_char": 0.7778},
    {"elapsed_s": 1296.0, "step": 22775, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5002, "val_tail_nats_per_char": 0.5000, "chat_val_tail_nats_per_char": 0.7950},
    {"elapsed_s": 1595.0, "step": 28238, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5086, "val_tail_nats_per_char": 0.4931, "chat_val_tail_nats_per_char": 0.7994},
    {"elapsed_s": 1800.0, "step": 31834, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4956, "val_tail_nats_per_char": 0.4946, "chat_val_tail_nats_per_char": 0.7973},
    {"elapsed_s": 2050.0, "step": 34599, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4679, "val_tail_nats_per_char": 0.4937, "chat_val_tail_nats_per_char": 0.8014},
    {"elapsed_s": 2291.0, "step": 37102, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4972, "val_tail_nats_per_char": 0.4934, "chat_val_tail_nats_per_char": 0.8060},
    {"elapsed_s": 2325.0, "step": 37457, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4718, "val_tail_nats_per_char": 0.4825, "chat_val_tail_nats_per_char": 0.8060},
    {"elapsed_s": 2495.0, "step": 39177, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4552, "val_tail_nats_per_char": 0.4793, "chat_val_tail_nats_per_char": 0.8003},
    {"elapsed_s": 2660.0, "step": 40886, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4396, "val_tail_nats_per_char": 0.4833, "chat_val_tail_nats_per_char": 0.8125},
    {"elapsed_s": 2861.0, "step": 42938, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4424, "val_tail_nats_per_char": 0.4824, "chat_val_tail_nats_per_char": 0.8095},
    {"elapsed_s": 2896.0, "step": 43275, "phase": "chat_sft", "lr": 6.60e-4, "train_nats_per_char": 0.4771, "val_tail_nats_per_char": 0.5472, "chat_val_tail_nats_per_char": 0.5103},
    {"elapsed_s": 2968.0, "step": 43956, "phase": "chat_sft", "lr": 6.47e-4, "train_nats_per_char": 0.4407, "val_tail_nats_per_char": 0.5486, "chat_val_tail_nats_per_char": 0.4959},
    {"elapsed_s": 3180.0, "step": 46045, "phase": "chat_sft", "lr": 4.78e-4, "train_nats_per_char": 0.4540, "val_tail_nats_per_char": 0.5533, "chat_val_tail_nats_per_char": 0.4824},
    {"elapsed_s": 3472.0, "step": 48829, "phase": "chat_sft", "lr": 1.72e-4, "train_nats_per_char": 0.4314, "val_tail_nats_per_char": 0.5540, "chat_val_tail_nats_per_char": 0.4773},
    {"elapsed_s": 3598.0, "step": 50049, "phase": "chat_sft", "lr": 1.20e-4, "train_nats_per_char": 0.4334, "val_tail_nats_per_char": 0.5549, "chat_val_tail_nats_per_char": 0.4784},
]

FALLBACK_CURVE_400MB_HISTORY: list[dict] = [
    {"elapsed_s": 8.0, "step": 16, "phase": "pretrain", "lr": 4.63e-4, "train_nats_per_char": 1.9019, "val_tail_nats_per_char": 1.7896, "chat_val_tail_nats_per_char": 1.8590},
    {"elapsed_s": 34.0, "step": 229, "phase": "pretrain", "lr": 1.06e-3, "train_nats_per_char": 0.8298, "val_tail_nats_per_char": 0.8971, "chat_val_tail_nats_per_char": 1.0990},
    {"elapsed_s": 108.0, "step": 964, "phase": "pretrain", "lr": 2.18e-3, "train_nats_per_char": 0.5766, "val_tail_nats_per_char": 0.6567, "chat_val_tail_nats_per_char": 0.9064},
    {"elapsed_s": 198.0, "step": 1916, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5436, "val_tail_nats_per_char": 0.5944, "chat_val_tail_nats_per_char": 0.8633},
    {"elapsed_s": 297.0, "step": 2950, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.7905, "val_tail_nats_per_char": 0.5697, "chat_val_tail_nats_per_char": 0.8358},
    {"elapsed_s": 398.0, "step": 3979, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4681, "val_tail_nats_per_char": 0.5499, "chat_val_tail_nats_per_char": 0.8290},
    {"elapsed_s": 496.0, "step": 5011, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5418, "val_tail_nats_per_char": 0.5351, "chat_val_tail_nats_per_char": 0.8045},
    {"elapsed_s": 596.0, "step": 6053, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.6083, "val_tail_nats_per_char": 0.5223, "chat_val_tail_nats_per_char": 0.7993},
    {"elapsed_s": 768.0, "step": 7760, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4198, "val_tail_nats_per_char": 0.5103, "chat_val_tail_nats_per_char": 0.7835},
    {"elapsed_s": 999.0, "step": 10166, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4525, "val_tail_nats_per_char": 0.5010, "chat_val_tail_nats_per_char": 0.7773},
    {"elapsed_s": 1197.0, "step": 12245, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.6670, "val_tail_nats_per_char": 0.4891, "chat_val_tail_nats_per_char": 0.8013},
    {"elapsed_s": 1465.0, "step": 15171, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.5895, "val_tail_nats_per_char": 0.4757, "chat_val_tail_nats_per_char": 0.7962},
    {"elapsed_s": 1737.0, "step": 18036, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.3939, "val_tail_nats_per_char": 0.4689, "chat_val_tail_nats_per_char": 0.7921},
    {"elapsed_s": 1967.0, "step": 21640, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4404, "val_tail_nats_per_char": 0.4629, "chat_val_tail_nats_per_char": 0.7950},
    {"elapsed_s": 2166.0, "step": 25085, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4205, "val_tail_nats_per_char": 0.4600, "chat_val_tail_nats_per_char": 0.8158},
    {"elapsed_s": 2302.0, "step": 27356, "phase": "pretrain", "lr": 3.00e-3, "train_nats_per_char": 0.4028, "val_tail_nats_per_char": 0.4554, "chat_val_tail_nats_per_char": 0.8040},
    {"elapsed_s": 2334.0, "step": 27934, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4932, "val_tail_nats_per_char": 0.4359, "chat_val_tail_nats_per_char": 0.8040},
    {"elapsed_s": 2467.0, "step": 30250, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4271, "val_tail_nats_per_char": 0.4302, "chat_val_tail_nats_per_char": 0.7912},
    {"elapsed_s": 2666.0, "step": 33705, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4160, "val_tail_nats_per_char": 0.4254, "chat_val_tail_nats_per_char": 0.7873},
    {"elapsed_s": 2816.0, "step": 35859, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.4026, "val_tail_nats_per_char": 0.4235, "chat_val_tail_nats_per_char": 0.7836},
    {"elapsed_s": 2878.0, "step": 36868, "phase": "pretrain", "lr": 9.90e-4, "train_nats_per_char": 0.6281, "val_tail_nats_per_char": 0.4250, "chat_val_tail_nats_per_char": 0.7853},
    {"elapsed_s": 2912.0, "step": 37388, "phase": "chat_sft", "lr": 6.59e-4, "train_nats_per_char": 0.4182, "val_tail_nats_per_char": 0.4856, "chat_val_tail_nats_per_char": 0.3691},
    {"elapsed_s": 3090.0, "step": 40134, "phase": "chat_sft", "lr": 5.68e-4, "train_nats_per_char": 0.4817, "val_tail_nats_per_char": 0.4858, "chat_val_tail_nats_per_char": 0.3599},
    {"elapsed_s": 3297.0, "step": 43695, "phase": "chat_sft", "lr": 3.41e-4, "train_nats_per_char": 0.4669, "val_tail_nats_per_char": 0.4823, "chat_val_tail_nats_per_char": 0.3541},
    {"elapsed_s": 3511.0, "step": 47414, "phase": "chat_sft", "lr": 1.48e-4, "train_nats_per_char": 0.4585, "val_tail_nats_per_char": 0.4804, "chat_val_tail_nats_per_char": 0.3504},
    {"elapsed_s": 3600.0, "step": 48899, "phase": "chat_sft", "lr": 1.20e-4, "train_nats_per_char": 0.4605, "val_tail_nats_per_char": 0.4820, "chat_val_tail_nats_per_char": 0.3494},
]

FALLBACK_CURVE_OASST2_HISTORY: list[dict] = [
    {"elapsed_s": 9.3, "step": 16, "phase": "pretrain", "lr": 3.861e-04, "chars_seen": 399829, "train_nats_per_char": 2.1294, "val_tail_nats_per_char": 2.1697, "chat_val_tail_nats_per_char": 2.0536},
    {"elapsed_s": 26.1, "step": 71, "phase": "pretrain", "lr": 8.795e-04, "chars_seen": 1774239, "train_nats_per_char": 1.8209, "val_tail_nats_per_char": 1.8127, "chat_val_tail_nats_per_char": 2.0536},
    {"elapsed_s": 39.4, "step": 185, "phase": "pretrain", "lr": 9.970e-04, "chars_seen": 4623018, "train_nats_per_char": 1.4132, "val_tail_nats_per_char": 1.4406, "chat_val_tail_nats_per_char": 1.3753},
    {"elapsed_s": 114.7, "step": 816, "phase": "pretrain", "lr": 1.931e-03, "chars_seen": 20391257, "train_nats_per_char": 1.1649, "val_tail_nats_per_char": 1.1769, "chat_val_tail_nats_per_char": 1.1341},
    {"elapsed_s": 180.3, "step": 1372, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 34285300, "train_nats_per_char": 1.0431, "val_tail_nats_per_char": 1.1068, "chat_val_tail_nats_per_char": 1.1341},
    {"elapsed_s": 286.8, "step": 2275, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 56850625, "train_nats_per_char": 0.8871, "val_tail_nats_per_char": 1.0420, "chat_val_tail_nats_per_char": 1.0544},
    {"elapsed_s": 434.3, "step": 3401, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 84988561, "train_nats_per_char": 0.8114, "val_tail_nats_per_char": 1.0242, "chat_val_tail_nats_per_char": 1.0105},
    {"elapsed_s": 540.5, "step": 4192, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 104755086, "train_nats_per_char": 0.7971, "val_tail_nats_per_char": 1.0120, "chat_val_tail_nats_per_char": 1.0020},
    {"elapsed_s": 644.9, "step": 4984, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 124546600, "train_nats_per_char": 0.8605, "val_tail_nats_per_char": 1.0049, "chat_val_tail_nats_per_char": 0.9913},
    {"elapsed_s": 749.2, "step": 5785, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 144563018, "train_nats_per_char": 0.7227, "val_tail_nats_per_char": 1.0064, "chat_val_tail_nats_per_char": 0.9972},
    {"elapsed_s": 853.4, "step": 6604, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 165029243, "train_nats_per_char": 0.7761, "val_tail_nats_per_char": 1.0095, "chat_val_tail_nats_per_char": 0.9929},
    {"elapsed_s": 1063.6, "step": 8262, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 206461479, "train_nats_per_char": 0.7722, "val_tail_nats_per_char": 1.0069, "chat_val_tail_nats_per_char": 1.0016},
    {"elapsed_s": 1272.8, "step": 9952, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 248693372, "train_nats_per_char": 0.6981, "val_tail_nats_per_char": 1.0075, "chat_val_tail_nats_per_char": 1.0010},
    {"elapsed_s": 1525.7, "step": 11962, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 298921836, "train_nats_per_char": 0.6838, "val_tail_nats_per_char": 1.0311, "chat_val_tail_nats_per_char": 1.0107},
    {"elapsed_s": 1802.4, "step": 14233, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 355672504, "train_nats_per_char": 0.6972, "val_tail_nats_per_char": 1.0384, "chat_val_tail_nats_per_char": 1.0278},
    {"elapsed_s": 2055.5, "step": 16189, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 404551547, "train_nats_per_char": 0.6578, "val_tail_nats_per_char": 1.0384, "chat_val_tail_nats_per_char": 1.0233},
    {"elapsed_s": 2298.4, "step": 18136, "phase": "pretrain", "lr": 2.500e-03, "chars_seen": 453205687, "train_nats_per_char": 0.7091, "val_tail_nats_per_char": 1.0495, "chat_val_tail_nats_per_char": 1.0733},
    {"elapsed_s": 2330.8, "step": 18414, "phase": "pretrain", "lr": 8.250e-04, "chars_seen": 460152708, "train_nats_per_char": 0.6473, "val_tail_nats_per_char": 1.0596, "chat_val_tail_nats_per_char": 1.0615},
    {"elapsed_s": 2477.2, "step": 19521, "phase": "pretrain", "lr": 8.250e-04, "chars_seen": 487815848, "train_nats_per_char": 0.6724, "val_tail_nats_per_char": 1.0898, "chat_val_tail_nats_per_char": 1.0742},
    {"elapsed_s": 2613.6, "step": 20646, "phase": "pretrain", "lr": 8.250e-04, "chars_seen": 515928794, "train_nats_per_char": 0.6522, "val_tail_nats_per_char": 1.1165, "chat_val_tail_nats_per_char": 1.1002},
    {"elapsed_s": 2752.0, "step": 21767, "phase": "pretrain", "lr": 8.250e-04, "chars_seen": 543941783, "train_nats_per_char": 0.6056, "val_tail_nats_per_char": 1.1217, "chat_val_tail_nats_per_char": 1.1160},
    {"elapsed_s": 2793.2, "step": 22046, "phase": "pretrain", "lr": 8.250e-04, "chars_seen": 550913794, "train_nats_per_char": 0.6187, "val_tail_nats_per_char": 1.1415, "chat_val_tail_nats_per_char": 1.1160},
    {"elapsed_s": 2898.8, "step": 22890, "phase": "chat_sft", "lr": 5.500e-04, "chars_seen": 572004751, "train_nats_per_char": 0.5873, "val_tail_nats_per_char": 1.1429, "chat_val_tail_nats_per_char": 1.1345},
    {"elapsed_s": 3063.0, "step": 24010, "phase": "chat_sft", "lr": 4.926e-04, "chars_seen": 599992751, "train_nats_per_char": 0.6107, "val_tail_nats_per_char": 1.1851, "chat_val_tail_nats_per_char": 1.1715},
    {"elapsed_s": 3225.1, "step": 25155, "phase": "chat_sft", "lr": 3.546e-04, "chars_seen": 628605484, "train_nats_per_char": 0.6071, "val_tail_nats_per_char": 1.2092, "chat_val_tail_nats_per_char": 1.1914},
    {"elapsed_s": 3595.3, "step": 27826, "phase": "chat_sft", "lr": 1.009e-04, "chars_seen": 695351866, "train_nats_per_char": 0.5748, "val_tail_nats_per_char": 1.2484, "chat_val_tail_nats_per_char": 1.2290},
]

FALLBACK_CURVE_PLAYS_HISTORY: list[dict] = [
    {"elapsed_s": 11.6, "step": 16, "phase": "pretrain", "stage": "P1-warmup", "lr": 4.082032e-04, "chars_seen": 400060, "train_nats_per_char": 1.7397, "val_tail_nats_per_char": 1.8944, "chat_val_tail_nats_per_char": 1.9033},
    {"elapsed_s": 18.9, "step": 60, "phase": "pretrain", "stage": "P1-warmup", "lr": 1.652293e-03, "chars_seen": 1500224, "train_nats_per_char": 1.3793, "val_tail_nats_per_char": 1.5494, "chat_val_tail_nats_per_char": 1.9033},
    {"elapsed_s": 33.1, "step": 171, "phase": "pretrain", "stage": "P1-warmup", "lr": 1.919966e-03, "chars_seen": 4275637, "train_nats_per_char": 1.1176, "val_tail_nats_per_char": 1.3197, "chat_val_tail_nats_per_char": 1.3334},
    {"elapsed_s": 54.6, "step": 331, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 8276233, "train_nats_per_char": 1.0546, "val_tail_nats_per_char": 1.2571, "chat_val_tail_nats_per_char": 1.3334},
    {"elapsed_s": 78.4, "step": 524, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 13101953, "train_nats_per_char": 0.9827, "val_tail_nats_per_char": 1.2191, "chat_val_tail_nats_per_char": 1.3334},
    {"elapsed_s": 105.0, "step": 741, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 18527761, "train_nats_per_char": 0.9552, "val_tail_nats_per_char": 1.1900, "chat_val_tail_nats_per_char": 1.2040},
    {"elapsed_s": 135.3, "step": 973, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 24328626, "train_nats_per_char": 0.9182, "val_tail_nats_per_char": 1.1770, "chat_val_tail_nats_per_char": 1.2040},
    {"elapsed_s": 164.1, "step": 1214, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 30354524, "train_nats_per_char": 0.8975, "val_tail_nats_per_char": 1.1715, "chat_val_tail_nats_per_char": 1.2040},
    {"elapsed_s": 194.8, "step": 1465, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 36630459, "train_nats_per_char": 0.9183, "val_tail_nats_per_char": 1.1702, "chat_val_tail_nats_per_char": 1.1832},
    {"elapsed_s": 228.0, "step": 1719, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 42981405, "train_nats_per_char": 0.8875, "val_tail_nats_per_char": 1.1647, "chat_val_tail_nats_per_char": 1.1832},
    {"elapsed_s": 259.5, "step": 1975, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 49382359, "train_nats_per_char": 0.8557, "val_tail_nats_per_char": 1.1648, "chat_val_tail_nats_per_char": 1.1832},
    {"elapsed_s": 291.2, "step": 2232, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 55808317, "train_nats_per_char": 0.8743, "val_tail_nats_per_char": 1.1719, "chat_val_tail_nats_per_char": 1.1899},
    {"elapsed_s": 325.9, "step": 2490, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 62259278, "train_nats_per_char": 0.8572, "val_tail_nats_per_char": 1.1792, "chat_val_tail_nats_per_char": 1.1899},
    {"elapsed_s": 357.9, "step": 2747, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 68685236, "train_nats_per_char": 0.8376, "val_tail_nats_per_char": 1.1771, "chat_val_tail_nats_per_char": 1.1899},
    {"elapsed_s": 389.9, "step": 3004, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 75111193, "train_nats_per_char": 0.8072, "val_tail_nats_per_char": 1.1817, "chat_val_tail_nats_per_char": 1.2002},
    {"elapsed_s": 423.7, "step": 3261, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 81537151, "train_nats_per_char": 0.7300, "val_tail_nats_per_char": 1.1789, "chat_val_tail_nats_per_char": 1.2002},
    {"elapsed_s": 455.6, "step": 3517, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 87938105, "train_nats_per_char": 0.7861, "val_tail_nats_per_char": 1.1834, "chat_val_tail_nats_per_char": 1.2002},
    {"elapsed_s": 487.4, "step": 3774, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 94364063, "train_nats_per_char": 0.7588, "val_tail_nats_per_char": 1.1903, "chat_val_tail_nats_per_char": 1.2090},
    {"elapsed_s": 520.9, "step": 4031, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 100790020, "train_nats_per_char": 0.7839, "val_tail_nats_per_char": 1.1939, "chat_val_tail_nats_per_char": 1.2090},
    {"elapsed_s": 552.8, "step": 4288, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 107215978, "train_nats_per_char": 0.7670, "val_tail_nats_per_char": 1.1918, "chat_val_tail_nats_per_char": 1.2090},
    {"elapsed_s": 584.7, "step": 4545, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 113641936, "train_nats_per_char": 0.6915, "val_tail_nats_per_char": 1.2019, "chat_val_tail_nats_per_char": 1.2190},
    {"elapsed_s": 618.3, "step": 4803, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 120092897, "train_nats_per_char": 0.7516, "val_tail_nats_per_char": 1.2126, "chat_val_tail_nats_per_char": 1.2190},
    {"elapsed_s": 650.2, "step": 5060, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 126518855, "train_nats_per_char": 0.7803, "val_tail_nats_per_char": 1.2100, "chat_val_tail_nats_per_char": 1.2190},
    {"elapsed_s": 682.2, "step": 5318, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 132969816, "train_nats_per_char": 0.7528, "val_tail_nats_per_char": 1.2109, "chat_val_tail_nats_per_char": 1.2311},
    {"elapsed_s": 716.0, "step": 5576, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 139420777, "train_nats_per_char": 0.7857, "val_tail_nats_per_char": 1.2157, "chat_val_tail_nats_per_char": 1.2311},
    {"elapsed_s": 747.9, "step": 5833, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 145846735, "train_nats_per_char": 0.7687, "val_tail_nats_per_char": 1.2195, "chat_val_tail_nats_per_char": 1.2311},
    {"elapsed_s": 779.8, "step": 6090, "phase": "pretrain", "stage": "P1-peak", "lr": 2.500000e-03, "chars_seen": 152272692, "train_nats_per_char": 0.6691, "val_tail_nats_per_char": 1.2290, "chat_val_tail_nats_per_char": 1.2545},
    {"elapsed_s": 813.4, "step": 6347, "phase": "pretrain", "stage": "P1-cool", "lr": 8.250000e-04, "chars_seen": 158698650, "train_nats_per_char": 0.6317, "val_tail_nats_per_char": 1.2224, "chat_val_tail_nats_per_char": 1.2545},
    {"elapsed_s": 845.1, "step": 6604, "phase": "pretrain", "stage": "P1-cool", "lr": 8.250000e-04, "chars_seen": 165124608, "train_nats_per_char": 0.6511, "val_tail_nats_per_char": 1.2382, "chat_val_tail_nats_per_char": 1.2545},
    {"elapsed_s": 877.0, "step": 6862, "phase": "pretrain", "stage": "P1-cool", "lr": 8.250000e-04, "chars_seen": 171575569, "train_nats_per_char": 0.6600, "val_tail_nats_per_char": 1.2552, "chat_val_tail_nats_per_char": 1.2778},
    {"elapsed_s": 910.6, "step": 7120, "phase": "pretrain", "stage": "P1-cool", "lr": 8.250000e-04, "chars_seen": 178026530, "train_nats_per_char": 0.6462, "val_tail_nats_per_char": 1.2645, "chat_val_tail_nats_per_char": 1.2778},
    {"elapsed_s": 942.5, "step": 7378, "phase": "pretrain", "stage": "P1-cool", "lr": 8.250000e-04, "chars_seen": 184477492, "train_nats_per_char": 0.6754, "val_tail_nats_per_char": 1.2734, "chat_val_tail_nats_per_char": 1.2778},
    {"elapsed_s": 974.4, "step": 7636, "phase": "pretrain", "stage": "P1-cool", "lr": 8.250000e-04, "chars_seen": 190928453, "train_nats_per_char": 0.6412, "val_tail_nats_per_char": 1.2803, "chat_val_tail_nats_per_char": 1.3013},
    {"elapsed_s": 1009.1, "step": 7894, "phase": "chat_sft", "stage": "P2-chat-sft", "lr": 5.306429e-04, "chars_seen": 197379415, "train_nats_per_char": 0.6662, "val_tail_nats_per_char": 1.2984, "chat_val_tail_nats_per_char": 1.3240},
    {"elapsed_s": 1042.3, "step": 8149, "phase": "chat_sft", "stage": "P2-chat-sft", "lr": 4.699821e-04, "chars_seen": 203755365, "train_nats_per_char": 0.6961, "val_tail_nats_per_char": 1.3153, "chat_val_tail_nats_per_char": 1.3459},
    {"elapsed_s": 1075.7, "step": 8405, "phase": "chat_sft", "stage": "P2-chat-sft", "lr": 3.836332e-04, "chars_seen": 210156319, "train_nats_per_char": 0.6884, "val_tail_nats_per_char": 1.3268, "chat_val_tail_nats_per_char": 1.3584},
    {"elapsed_s": 1109.0, "step": 8661, "phase": "chat_sft", "stage": "P2-chat-sft", "lr": 2.863554e-04, "chars_seen": 216557273, "train_nats_per_char": 0.6946, "val_tail_nats_per_char": 1.3370, "chat_val_tail_nats_per_char": 1.3677},
    {"elapsed_s": 1142.4, "step": 8918, "phase": "chat_sft", "stage": "P2-chat-sft", "lr": 1.964161e-04, "chars_seen": 222983230, "train_nats_per_char": 0.6954, "val_tail_nats_per_char": 1.3434, "chat_val_tail_nats_per_char": 1.3737},
    {"elapsed_s": 1175.9, "step": 9175, "phase": "chat_sft", "stage": "P2-chat-sft", "lr": 1.302427e-04, "chars_seen": 229409188, "train_nats_per_char": 0.6732, "val_tail_nats_per_char": 1.3491, "chat_val_tail_nats_per_char": 1.3811},
    {"elapsed_s": 1200.4, "step": 9358, "phase": "chat_sft", "stage": "P2-chat-sft", "lr": 1.024760e-04, "chars_seen": 233984870, "train_nats_per_char": 0.6749, "val_tail_nats_per_char": 1.3515, "chat_val_tail_nats_per_char": 1.3828},
]


def load_training_corpus_flat(shards_dir: Path) -> str | None:
    bpe_p = shards_dir / "bpe.json"
    tr_p = shards_dir / "train.u16.bin"
    if not (bpe_p.exists() and tr_p.exists()):
        return None
    bpe = BPETokenizer.load(bpe_p)
    lut = np.array([bpe.decode([i]) for i in range(bpe.vocab_size)], dtype=object)
    mm = np.memmap(tr_p, dtype=np.uint16, mode="r")
    parts: list[str] = []
    step = 4_000_000
    for s in range(0, len(mm), step):
        chunk_txt = "".join(lut[mm[s : s + step]].tolist())
        parts.append(flatten_training_whitespace(chunk_txt))
    return " ".join(parts)


def _load_ckpt_history(ckpt_dir: Path, fallback: list[dict]) -> list[dict]:
    step_jsons = sorted(ckpt_dir.glob("step_*.json")) if ckpt_dir.is_dir() else []
    if step_jsons:
        meta = json.loads(step_jsons[-1].read_text(encoding="utf-8"))
        if meta.get("history"):
            return meta["history"]
    return fallback


def render_annotated_curve(ckpt_dir: Path, ckpt_400mb_dir: Path, out_png: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist_valid = _load_ckpt_history(ckpt_dir, FALLBACK_CURVE_HISTORY)
    hist_400 = _load_ckpt_history(ckpt_400mb_dir, FALLBACK_CURVE_400MB_HISTORY)

    mins_v = [float(h["elapsed_s"]) / 60.0 for h in hist_valid]
    va_v = [float(h["val_tail_nats_per_char"]) for h in hist_valid]
    cva_v = [
        (float(h["elapsed_s"]) / 60.0, float(h["chat_val_tail_nats_per_char"]))
        for h in hist_valid
        if h.get("chat_val_tail_nats_per_char") is not None
    ]
    lrs_v = [float(h["lr"]) * 1e3 for h in hist_valid]

    mins_4 = [float(h["elapsed_s"]) / 60.0 for h in hist_400]
    va_4 = [float(h["val_tail_nats_per_char"]) for h in hist_400]
    cva_4 = [
        (float(h["elapsed_s"]) / 60.0, float(h["chat_val_tail_nats_per_char"]))
        for h in hist_400
        if h.get("chat_val_tail_nats_per_char") is not None
    ]

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10.2, 6.1),
        dpi=180,
        gridspec_kw={"height_ratios": [2.75, 1.0]},
        sharex=True,
    )
    fig.patch.set_facecolor("white")

    ax1.axvspan(38.4, 48.0, color="#f1f5f9", alpha=0.85, label="P1 cooldown (0.33x LR, raw stories)")
    ax1.axvspan(48.0, 60.5, color="#ffedd5", alpha=0.50, label="P2 Story-Chat SFT cooldown")
    ax2.axvspan(38.4, 48.0, color="#f1f5f9", alpha=0.85)
    ax2.axvspan(48.0, 60.5, color="#ffedd5", alpha=0.50)

    # 22.5 MB valid (45.2 passes) vs 400 MB train (2.41 passes)
    ax1.plot(mins_v, va_v, color="#64748b", lw=1.75, alpha=0.90, label="Story val: 22.5 MB valid (45.2x passes)")
    ax1.plot(mins_4, va_4, color="#0f766e", lw=2.3, label="Story val: 400 MB train (2.41x passes)")
    if cva_v:
        ax1.plot(
            [p[0] for p in cva_v],
            [p[1] for p in cva_v],
            color="#fb923c",
            lw=1.6,
            ls=":",
            label="Chat-SFT val: 22.5 MB valid (0.4784)",
        )
    if cva_4:
        ax1.plot(
            [p[0] for p in cva_4],
            [p[1] for p in cva_4],
            color="#c2410c",
            lw=2.1,
            ls="--",
            label="Chat-SFT val: 400 MB train (0.3494)",
        )

    ax1.set_ylim(0.30, 1.25)
    ax1.set_xlim(0.0, 60.5)
    ax1.set_ylabel("Cross-entropy (nats / char)", fontsize=9.8)
    ax1.set_title(
        "1-hour M3 Ultra metal-f32 runs: r2_08 (2,167,552 weights, L=192, V=1024) — 22.5 MB (45.2x) vs. 400 MB (2.41x)",
        fontsize=10.4,
        fontweight="bold",
        loc="left",
        pad=15,
    )
    ax1.text(
        0.0,
        1.016,
        "Pre-SFT story val min: 0.4793 -> 0.4235 (-0.0558 nats/c)  |  "
        "Post-SFT chat_val: 0.4784 -> 0.3494  |  Untouched test: 0.5538 -> 0.5153 nats/c (0.743 bpc)",
        transform=ax1.transAxes,
        fontsize=7.8,
        color="#475569",
    )

    ax1.annotate(
        "400 MB pre-SFT min: 0.4235 nats/c (0.611 bpc)",
        xy=(46.9, 0.4235),
        xytext=(15.5, 0.342),
        fontsize=8.2,
        color="#0f766e",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.0},
    )
    ax1.annotate(
        "48:00 SFT switch (400 MB):\nchat_val 0.785 -> 0.349\nstory val 0.425 -> 0.482",
        xy=(48.6, 0.369),
        xytext=(19.5, 0.94),
        fontsize=8.1,
        color="#9a3412",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#fff7ed", "ec": "#fdba74", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#c2410c", "lw": 1.0},
    )

    ax1.grid(True, alpha=0.24)
    ax1.legend(loc="upper right", fontsize=7.9, framealpha=0.96)

    ax2.plot(mins_v, lrs_v, color="#1d4ed8", lw=1.9)
    ax2.set_ylabel("LR (x 1e-3)", fontsize=9.3)
    ax2.set_xlabel("Wall-clock training time on Apple M3 Ultra (minutes)", fontsize=9.6)
    ax2.set_ylim(0.0, 3.35)
    ax2.grid(True, alpha=0.24)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_oasst2_curve(ckpt_oasst2_dir: Path, out_png: Path) -> Path:
    """Render a standalone 2-panel 1-hour training & overfitting figure for the
    100% human OpenAssistant OASST2 `large` (`4,201,816` weights) M3 Ultra run.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = _load_ckpt_history(ckpt_oasst2_dir, FALLBACK_CURVE_OASST2_HISTORY)
    mins = [float(h["elapsed_s"]) / 60.0 for h in hist]
    tr = [float(h["train_nats_per_char"]) for h in hist]
    va = [float(h["val_tail_nats_per_char"]) for h in hist]
    cva = [
        (float(h["elapsed_s"]) / 60.0, float(h["chat_val_tail_nats_per_char"]))
        for h in hist
        if h.get("chat_val_tail_nats_per_char") is not None
    ]
    lrs = [float(h["lr"]) * 1e3 for h in hist]

    best_rec = min(hist, key=lambda h: float(h["val_tail_nats_per_char"]))
    best_min = float(best_rec["elapsed_s"]) / 60.0
    best_val = float(best_rec["val_tail_nats_per_char"])

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10.2, 6.25),
        dpi=180,
        gridspec_kw={"height_ratios": [2.8, 1.0]},
        sharex=True,
    )
    fig.patch.set_facecolor("white")

    ax1.axvspan(38.3, 48.0, color="#f1f5f9", alpha=0.88, label="P1 cooldown (0.33x LR)")
    ax1.axvspan(48.0, 60.5, color="#ede9fe", alpha=0.55, label="P2 human Chat-SFT cooldown")
    ax2.axvspan(38.3, 48.0, color="#f1f5f9", alpha=0.88)
    ax2.axvspan(48.0, 60.5, color="#ede9fe", alpha=0.55)

    ax1.axvline(best_min, color="#1d4ed8", lw=1.15, ls=":", alpha=0.75)
    ax2.axvline(best_min, color="#1d4ed8", lw=1.15, ls=":", alpha=0.75)

    ax1.plot(mins, tr, color="#64748b", lw=1.45, alpha=0.82, label="Train batch loss (0.5748 @ 60m)")
    ax1.plot(mins, va, color="#1e3a8a", lw=2.3, label="Held-out val (min 1.0049 @ 10:45 -> 1.2484 @ 60m)")
    if cva:
        ax1.plot(
            [p[0] for p in cva],
            [p[1] for p in cva],
            color="#7c3aed",
            lw=1.95,
            ls="--",
            label="Primary-path chat_val (min 0.9913 @ 10:45 -> 1.2290 @ 60m)",
        )
    ax1.scatter([best_min], [best_val], color="#1d4ed8", s=36, zorder=6)

    ax1.set_ylim(0.50, 1.88)
    ax1.set_xlim(0.0, 60.5)
    ax1.set_ylabel("Cross-entropy (nats / char)", fontsize=9.8)
    ax1.set_title(
        "1-hour M3 Ultra metal-f32 on 100% human OpenAssistant OASST2: r2_08 large (4,201,816 weights, L=256, V=2048)",
        fontsize=10.1,
        fontweight="bold",
        loc="left",
        pad=15,
    )
    ax1.text(
        0.0,
        1.016,
        "4,768 English trees (Apache-2.0, 15.37M train chars)  |  27,826 steps (695.4M chars = 45.24x passes)  |  "
        "Untouched float64 test @ 60:00: 1.3836 nats/c (1.996 bpc)",
        transform=ax1.transAxes,
        fontsize=7.65,
        color="#475569",
    )

    ax1.annotate(
        "Generalization min @ 10:45 (step 4,984, 8.1x passes):\n"
        "val = 1.0049 nats/c (1.450 bpc) | chat_val = 0.9913",
        xy=(best_min, best_val),
        xytext=(5.2, 1.16),
        fontsize=8.0,
        color="#1e3a8a",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#eff6ff", "ec": "#93c5fd", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.05},
    )
    ax1.annotate(
        "Multi-epoch overfitting (8.1x -> 45.2x passes, 3.66 chars/weight):\n"
        "train drops 0.86 -> 0.57 while val climbs 1.00 -> 1.25\n"
        "(untouched test @ 60:00 = 1.3836 nats/c, 1.996 bpc)",
        xy=(59.6, va[-1]),
        xytext=(21.5, 1.40),
        fontsize=7.95,
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#fef2f2", "ec": "#fca5a5", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.05},
    )

    ax1.grid(True, alpha=0.24)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.96)

    ax2.plot(mins, lrs, color="#1d4ed8", lw=1.9)
    for px, plbl, align in ((10.75, "8.1x", "center"), (25.4, "19.5x", "center"), (38.85, "29.9x", "center"), (48.3, "37.2x", "center"), (59.8, "45.2x", "right")):
        ax2.text(px, 2.58, plbl, fontsize=7.3, color="#475569", ha=align)
    ax2.set_ylabel("LR (x 1e-3)", fontsize=9.3)
    ax2.set_xlabel("Wall-clock training time on Apple M3 Ultra (minutes; labels show passes over 15.37M chars)", fontsize=9.4)
    ax2.set_ylim(0.0, 2.95)
    ax2.grid(True, alpha=0.24)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def render_plays_curve(ckpt_plays_dir: Path, out_png: Path) -> Path:
    """Render a standalone 2-panel 20-minute training & overfitting figure for the
    CC0 Standard Ebooks Drama `plays` `large` (`4,201,816` weights) M3 Ultra run.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = _load_ckpt_history(ckpt_plays_dir, FALLBACK_CURVE_PLAYS_HISTORY)
    mins = [float(h["elapsed_s"]) / 60.0 for h in hist]
    tr = [float(h["train_nats_per_char"]) for h in hist]
    va = [float(h["val_tail_nats_per_char"]) for h in hist]
    cva = [
        (float(h["elapsed_s"]) / 60.0, float(h["chat_val_tail_nats_per_char"]))
        for h in hist
        if h.get("chat_val_tail_nats_per_char") is not None
    ]
    lrs = [float(h["lr"]) * 1e3 for h in hist]

    best_rec = min(hist, key=lambda h: float(h["val_tail_nats_per_char"]))
    best_min = float(best_rec["elapsed_s"]) / 60.0
    best_val = float(best_rec["val_tail_nats_per_char"])

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(10.2, 6.25),
        dpi=180,
        gridspec_kw={"height_ratios": [2.8, 1.0]},
        sharex=True,
    )
    fig.patch.set_facecolor("white")

    ax1.axvspan(13.0, 16.25, color="#f1f5f9", alpha=0.88, label="P1 cooldown (0.33x LR)")
    ax1.axvspan(16.25, 20.3, color="#fef3c7", alpha=0.48, label="P2 multi-turn drama Chat-SFT cooldown")
    ax2.axvspan(13.0, 16.25, color="#f1f5f9", alpha=0.88)
    ax2.axvspan(16.25, 20.3, color="#fef3c7", alpha=0.48)

    ax1.axvline(best_min, color="#0f766e", lw=1.2, ls=":", alpha=0.82)
    ax2.axvline(best_min, color="#0f766e", lw=1.2, ls=":", alpha=0.82)

    ax1.plot(mins, tr, color="#64748b", lw=1.45, alpha=0.82, label="Train batch loss (0.6749 @ 20m)")
    ax1.plot(mins, va, color="#0f766e", lw=2.3, label="Disjoint-play val (min 1.1647 @ 03:48 -> 1.3515 @ 20m)")
    if cva:
        ax1.plot(
            [p[0] for p in cva],
            [p[1] for p in cva],
            color="#c2410c",
            lw=1.95,
            ls="--",
            label="User:/Baby: drama chat_val (min 1.1832 @ 03:48 -> 1.3828 @ 20m)",
        )
    ax1.scatter([best_min], [best_val], color="#0f766e", s=38, zorder=6)

    ax1.set_ylim(0.58, 1.96)
    ax1.set_xlim(0.0, 20.25)
    ax1.set_ylabel("Cross-entropy (nats / char)", fontsize=9.8)
    ax1.set_title(
        "20-min M3 Ultra metal-f32 on CC0 Standard Ebooks Drama: r2_08 large (4,201,816 weights, L=256, V=2048)",
        fontsize=10.1,
        fontweight="bold",
        loc="left",
        pad=15,
    )
    ax1.text(
        0.0,
        1.016,
        "101 train / 6 val / 6 test CC0 prose plays (15.81M train chars)  |  9,358 steps (234.0M chars = 14.77x passes)  |  "
        "Untouched float64 test @ 20:02: 1.2701 nats/c (1.832 bpc)",
        transform=ax1.transAxes,
        fontsize=7.55,
        color="#475569",
    )

    ax1.annotate(
        "Generalization min @ 03:48 (step 1,719, 2.71x passes):\n"
        "val = 1.1647 nats/c (1.680 bpc) | chat_val = 1.1832",
        xy=(best_min, best_val),
        xytext=(1.15, 1.38),
        fontsize=7.85,
        color="#115e59",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "fc": "#f0fdfa", "ec": "#5eead4", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.05},
    )
    ax1.annotate(
        "Multi-epoch drift (2.71x -> 14.77x passes, 3.76 chars/weight):\n"
        "train drops 0.89 -> 0.67 while disjoint-play val climbs 1.16 -> 1.35\n"
        "(still 0% >= 48c verbatim & 100% novel 32-grams in REPL)",
        xy=(19.95, va[-1]),
        xytext=(8.6, 0.94),
        fontsize=7.8,
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.32", "fc": "#fef2f2", "ec": "#fca5a5", "lw": 0.85},
        arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 1.05},
    )

    ax1.grid(True, alpha=0.24)
    ax1.legend(loc="upper right", fontsize=7.75, framealpha=0.96)

    ax2.plot(mins, lrs, color="#1d4ed8", lw=1.9)
    for px, plbl, align in (
        (3.80, "2.7x", "center"),
        (8.12, "6.0x", "center"),
        (13.00, "9.6x", "center"),
        (16.25, "12.1x", "center"),
        (20.00, "14.8x", "right"),
    ):
        ax2.text(px, 2.58, plbl, fontsize=7.3, color="#475569", ha=align)
    ax2.set_ylabel("LR (x 1e-3)", fontsize=9.3)
    ax2.set_xlabel("Wall-clock training time on Apple M3 Ultra (minutes; labels show passes over 15.81M chars)", fontsize=9.4)
    ax2.set_ylim(0.0, 2.95)
    ax2.grid(True, alpha=0.24)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


def _wrap_turn_lines(text: str, width: int = 92) -> list[tuple[int, int]]:
    """Word-wrap `text` into `(start_idx, end_idx)` character slices of length <= `width`."""
    n = len(text)
    lines: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if n - i <= width:
            lines.append((i, n))
            break
        cut = text.rfind(" ", i, i + width + 1)
        if cut <= i:
            cut = i + width
            lines.append((i, cut))
            i = cut
        else:
            lines.append((i, cut + 1))
            i = cut + 1
    return lines


def render_provenance_figure(
    turns: list[tuple[str, str, ProvenanceReport]],
    out_png: Path,
    *,
    cols: int = 92,
    title: str = "Unedited first REPL session — verbatim training-data span length & splice seams",
    subtitle: str = (
        "Every character of Baby's 6 replies shaded by the longest verbatim substring in train.u16.bin "
        "(21,485,036 chars, 45.2 passes);\nvertical ticks mark greedy LZ77 splice boundaries where zero training stories continue."
    ),
    red_legend: str = ">= 48 chars (verbatim run; Turn 1 = 81c)",
    amber_legend: str = "32-47 chars (single-story clause)",
) -> Path:
    """Render an unedited multi-turn transcript where every character is shaded by
    the exact length of the longest verbatim training-set substring covering it,
    and every vertical tick `|` marks a greedy LZ77 splice boundary.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    wrapped_turns = [(u, r, rep, _wrap_turn_lines(r, width=cols)) for u, r, rep in turns]
    total_units = 4.9 + sum(1.45 + 1.05 * len(w) + 0.65 for _, _, _, w in wrapped_turns)
    fig_h = max(4.8, 0.258 * total_units)

    fig, ax = plt.subplots(figsize=(11.4, fig_h), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, total_units)
    ax.axis("off")

    mono_family = "DejaVu Sans Mono"
    font_size = 8.6

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    probe = ax.text(0.05, total_units - 1.0, "M" * cols, family=mono_family, fontsize=font_size)
    fig.canvas.draw()
    bb = probe.get_window_extent(renderer=renderer)
    (x_left, y_bot), (x_right, y_top) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    probe.remove()

    char_w = (x_right - x_left) / float(cols)
    line_h = max(0.80, (y_top - y_bot) * 1.35)
    x0 = 0.028

    y_cur = total_units - 0.65
    ax.text(
        x0,
        y_cur,
        title,
        fontsize=11.6,
        fontweight="bold",
        color="#0f172a",
        va="top",
    )
    y_cur -= 0.88
    ax.text(
        x0,
        y_cur,
        subtitle,
        fontsize=8.1,
        color="#475569",
        va="top",
        linespacing=1.32,
    )

    y_cur -= 1.62
    legend_items = [
        ("#f1f5f9", "#cbd5e1", "< 20 chars (short glue / novel seam)"),
        ("#dbeafe", "#93c5fd", "20-31 chars (common phrase)"),
        ("#fde68a", "#f59e0b", amber_legend),
        ("#fecaca", "#ef4444", red_legend),
    ]
    lx = x0
    for bg, ec, lbl in legend_items:
        rect = mpatches.FancyBboxPatch(
            (lx, y_cur - 0.50),
            0.018,
            0.50,
            boxstyle="round,pad=0.002,rounding_size=0.004",
            facecolor=bg,
            edgecolor=ec,
            linewidth=0.8,
        )
        ax.add_patch(rect)
        t_obj = ax.text(lx + 0.023, y_cur - 0.25, lbl, fontsize=7.9, color="#1e293b", va="center")
        fig.canvas.draw()
        t_bb = inv.transform(t_obj.get_window_extent(renderer=renderer))
        lx = t_bb[1][0] + 0.020

    def _tier_color(span_len: int) -> tuple[str, str | None]:
        if span_len >= 48:
            return "#fecaca", "#dc2626"
        if span_len >= 32:
            return "#fde68a", None
        if span_len >= 20:
            return "#dbeafe", None
        return "#f8fafc", None

    y_cur -= 1.25

    for t_idx, (u_msg, reply, rep, line_slices) in enumerate(wrapped_turns, 1):
        b = rep.bucket_counts()
        n_ch = max(1, len(reply))
        ge48_pct = 100.0 * b["ge48"] / n_ch
        seam_starts = {f.start for f in rep.factors if f.start > 0}

        ax.text(
            x0,
            y_cur,
            f"Turn {t_idx}   You > {u_msg}",
            family=mono_family,
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
            va="center",
        )
        stat_color = "#b91c1c" if rep.lcs_length >= 48 else "#475569"
        ax.text(
            0.972,
            y_cur,
            f"max verbatim = {rep.lcs_length}c  |  >=48c = {ge48_pct:.0f}%  |  "
            f"novel 32-grams = {100.0 * rep.novel_32_ratio:.1f}%  |  {len(rep.factors)} factors",
            fontsize=7.8,
            color=stat_color,
            va="center",
            ha="right",
        )
        y_cur -= 0.92

        for l_idx, (s_i, e_i) in enumerate(line_slices):
            prefix = "Baby > " if l_idx == 0 else "       "
            ax.text(
                x0,
                y_cur,
                prefix,
                family=mono_family,
                fontsize=font_size,
                fontweight="bold",
                color="#0f766e",
                va="center",
            )
            x_text = x0 + len(prefix) * char_w
            line_str = reply[s_i:e_i]
            vis_str = line_str.rstrip(" ")

            txt_obj = ax.text(
                x_text,
                y_cur,
                vis_str,
                family=mono_family,
                fontsize=font_size,
                color="#0f172a",
                va="center",
                zorder=5,
            )
            fig.canvas.draw()
            tbb = inv.transform(txt_obj.get_window_extent(renderer=renderer))
            line_x0 = x_text
            eff_cw = (tbb[1][0] - tbb[0][0]) / float(len(vis_str)) if len(vis_str) >= 8 else char_w

            col = 0
            raw_len = e_i - s_i
            box_h = line_h * 0.78
            while col < raw_len:
                c_tier, c_edge = _tier_color(rep.char_max_span[s_i + col])
                run_end = col + 1
                while run_end < raw_len and _tier_color(rep.char_max_span[s_i + run_end])[0] == c_tier:
                    run_end += 1
                vis_end = min(run_end, len(vis_str))
                if vis_end > col:
                    rx = line_x0 + col * eff_cw
                    rw = (vis_end - col) * eff_cw
                    rect = mpatches.Rectangle(
                        (rx, y_cur - box_h * 0.50),
                        rw,
                        box_h,
                        facecolor=c_tier,
                        edgecolor="none",
                        zorder=1,
                    )
                    ax.add_patch(rect)
                    if c_edge is not None:
                        ax.plot(
                            [rx, rx + rw],
                            [y_cur - box_h * 0.50, y_cur - box_h * 0.50],
                            color=c_edge,
                            lw=1.1,
                            zorder=3,
                        )
                col = run_end

            tick_h = line_h * 0.80
            for idx_pos in range(s_i, e_i):
                if idx_pos in seam_starts:
                    sx = line_x0 + (idx_pos - s_i) * eff_cw
                    ax.plot(
                        [sx, sx],
                        [y_cur - tick_h * 0.52, y_cur + tick_h * 0.52],
                        color="#334155",
                        lw=0.95,
                        zorder=4,
                    )
            y_cur -= 1.03

        y_cur -= 0.58

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png


FALLBACK_PROVENANCE_JSON = REPO_ROOT / "experiments" / "chat_r2_08_provenance.json"
FALLBACK_PROVENANCE_400MB_JSON = REPO_ROOT / "experiments" / "chat_r2_08_400mb_provenance.json"
FALLBACK_PROVENANCE_OASST2_JSON = REPO_ROOT / "experiments" / "chat_r2_08_oasst2_provenance.json"
FALLBACK_PROVENANCE_PLAYS_JSON = REPO_ROOT / "experiments" / "chat_r2_08_plays_provenance.json"


def _deserialize_reports(json_path: Path) -> list[tuple[str, str, ProvenanceReport]]:
    raw_list = json.loads(json_path.read_text(encoding="utf-8"))
    out: list[tuple[str, str, ProvenanceReport]] = []
    for item in raw_list:
        rep = ProvenanceReport(
            text=item["reply"],
            corpus_chars=int(item["corpus_chars"]),
            lcs_length=int(item["lcs_length"]),
            lcs_text=item["lcs_text"],
            novel_16_ratio=float(item["novel_16_ratio"]),
            novel_32_ratio=float(item["novel_32_ratio"]),
            char_max_span=tuple(int(x) for x in item["char_max_span"]),
            factors=tuple(
                ProvenanceFactor(
                    start=int(f["start"]),
                    end=int(f["end"]),
                    length=int(f["length"]),
                    count=int(f["count"]),
                    text=f["text"],
                )
                for f in item["factors"]
            ),
        )
        out.append((item["user"], item["reply"], rep))
    return out


def compute_or_load_session_reports(
    shards_dir: Path,
    turns: tuple[tuple[str, str], ...],
    fallback_json: Path,
    *,
    prefer_cached: bool = True,
    save_json: bool = True,
) -> list[tuple[str, str, ProvenanceReport]]:
    if prefer_cached and fallback_json.exists():
        return _deserialize_reports(fallback_json)

    corpus_flat = load_training_corpus_flat(shards_dir)
    if corpus_flat is not None:
        cache: dict[str, int] = {}
        out: list[tuple[str, str, ProvenanceReport]] = []
        serial: list[dict] = []
        for u_msg, reply in turns:
            rep = trace_text_provenance(reply, corpus_flat, count_cache=cache)
            out.append((u_msg, reply, rep))
            serial.append(
                {
                    "user": u_msg,
                    "reply": reply,
                    "corpus_chars": rep.corpus_chars,
                    "lcs_length": rep.lcs_length,
                    "lcs_text": rep.lcs_text,
                    "novel_16_ratio": rep.novel_16_ratio,
                    "novel_32_ratio": rep.novel_32_ratio,
                    "char_max_span": list(rep.char_max_span),
                    "factors": [
                        {
                            "start": f.start,
                            "end": f.end,
                            "length": f.length,
                            "count": f.count,
                            "text": f.text,
                        }
                        for f in rep.factors
                    ],
                }
            )
        if save_json:
            fallback_json.write_text(json.dumps(serial, indent=2) + "\n", encoding="utf-8")
        return out

    if fallback_json.exists():
        return _deserialize_reports(fallback_json)

    raise FileNotFoundError(
        f"Neither {shards_dir / 'train.u16.bin'} nor {fallback_json} was found."
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Trace verbatim training-corpus spans and render 1-hour chat figures")
    ap.add_argument(
        "--shards",
        default=str(REPO_ROOT / "artifacts" / "chat_r2_08" / "shards_v1024"),
        help="Prepared valid-split shard directory",
    )
    ap.add_argument(
        "--shards-400mb",
        default=str(REPO_ROOT / "artifacts" / "chat_r2_08" / "shards_train_400mb_v1024"),
        help="Prepared 400 MB train-split shard directory",
    )
    ap.add_argument(
        "--shards-oasst2",
        default=str(REPO_ROOT / "artifacts" / "chat_r2_08" / "shards_oasst2_v2048"),
        help="Prepared OpenAssistant OASST2 shard directory",
    )
    ap.add_argument(
        "--shards-plays",
        default=str(REPO_ROOT / "artifacts" / "chat_r2_08" / "shards_standard_ebooks_v2048"),
        help="Prepared CC0 Standard Ebooks Drama shard directory",
    )
    ap.add_argument(
        "--ckpt",
        default=str(REPO_ROOT / "checkpoints" / "chat_r2_08"),
        help="Valid-split checkpoint directory",
    )
    ap.add_argument(
        "--ckpt-400mb",
        default=str(REPO_ROOT / "checkpoints" / "chat_r2_08_train"),
        help="400 MB train-split checkpoint directory",
    )
    ap.add_argument(
        "--ckpt-oasst2",
        default=str(REPO_ROOT / "checkpoints" / "chat_r2_08_oasst2"),
        help="OpenAssistant OASST2 checkpoint directory",
    )
    ap.add_argument(
        "--ckpt-plays",
        default=str(REPO_ROOT / "checkpoints" / "chat_r2_08_standard_ebooks"),
        help="CC0 Standard Ebooks Drama checkpoint directory",
    )
    ap.add_argument("--oasst2-only", action="store_true", help="Render only the separate OASST2 figures")
    ap.add_argument("--plays-only", action="store_true", help="Render only the CC0 Standard Ebooks Drama figures")
    ap.add_argument("--recompute", action="store_true", help="Re-scan raw shards even when cached JSON exists")
    ap.add_argument("--text", default=None, help="Optional custom generated string to trace against --shards")
    ap.add_argument("--markdown", action="store_true", help="Print GitHub-safe inline Markdown splice markup")
    ap.add_argument(
        "--curve-out",
        default=str(REPO_ROOT / "results" / "epochs" / "epochs.png"),
        help="Output PNG for 1-hour TinyStories training curve comparison",
    )
    ap.add_argument(
        "--prov-out",
        default=str(REPO_ROOT / "results" / "epochs" / "valid_provenance.png"),
        help="Output PNG for 22.5 MB valid-split verbatim provenance ribbon",
    )
    ap.add_argument(
        "--prov-400mb-out",
        default=str(REPO_ROOT / "results" / "epochs" / "train400_provenance.png"),
        help="Output PNG for 400 MB train-split verbatim provenance ribbon",
    )
    ap.add_argument(
        "--oasst2-curve-out",
        default=str(REPO_ROOT / "results" / "oasst2" / "oasst2.png"),
        help="Separate output PNG for 1-hour OASST2 human-dialogue curve",
    )
    ap.add_argument(
        "--prov-oasst2-out",
        default=str(REPO_ROOT / "results" / "oasst2" / "oasst2_provenance.png"),
        help="Separate output PNG for OASST2 human-dialogue verbatim provenance ribbon",
    )
    ap.add_argument(
        "--plays-curve-out",
        default=str(REPO_ROOT / "results" / "plays" / "plays.png"),
        help="Separate output PNG for 20-minute CC0 Standard Ebooks Drama curve",
    )
    ap.add_argument(
        "--prov-plays-out",
        default=str(REPO_ROOT / "results" / "plays" / "plays_provenance.png"),
        help="Separate output PNG for CC0 Standard Ebooks Drama verbatim provenance ribbon",
    )
    args = ap.parse_args(argv)

    shards_dir = Path(args.shards)
    if args.text is not None:
        corp = load_training_corpus_flat(shards_dir)
        if corp is None:
            raise FileNotFoundError(f"Training shard not found in {shards_dir}")
        rep = trace_text_provenance(args.text, corp)
        if args.markdown:
            print(format_provenance_markdown(rep))
        else:
            print(format_provenance_terminal(rep))
        return 0

    if not (args.oasst2_only or args.plays_only):
        session_valid = compute_or_load_session_reports(
            shards_dir,
            UNEDITED_REPL_TURNS,
            FALLBACK_PROVENANCE_JSON,
            prefer_cached=not args.recompute,
        )
        session_400 = compute_or_load_session_reports(
            Path(args.shards_400mb),
            UNEDITED_REPL_TURNS_400MB,
            FALLBACK_PROVENANCE_400MB_JSON,
            prefer_cached=not args.recompute,
        )

        print("=== 22.5 MB valid split (45.2 passes) ===")
        for idx, (u_msg, _, rep) in enumerate(session_valid, 1):
            print(f"--- Turn {idx}: You > {u_msg} ---")
            print(format_provenance_markdown(rep) if args.markdown else format_provenance_terminal(rep))
            print()

        print("=== 400 MB train slice (2.41 passes) ===")
        for idx, (u_msg, _, rep) in enumerate(session_400, 1):
            print(f"--- Turn {idx}: You > {u_msg} ---")
            print(format_provenance_markdown(rep) if args.markdown else format_provenance_terminal(rep))
            print()

        c_png = render_annotated_curve(Path(args.ckpt), Path(args.ckpt_400mb), Path(args.curve_out))
        p_png = render_provenance_figure(session_valid, Path(args.prov_out))
        p4_png = render_provenance_figure(
            session_400,
            Path(args.prov_400mb_out),
            title="400 MB train slice (2.41 passes, 487,320 stories) — verbatim training-data spans & splice seams",
            subtitle=(
                "Shaded against all 392,032,038 training chars (2.41 passes). Control check against the UNSEEN 21.5M valid split finds the\n"
                "same 68c & 63c stock TinyStories sentences ('...little boy named Tim...', '...But then, something unexpected happened!...')."
            ),
            red_legend=">= 48 chars (modal TinyStories template; also in unseen valid)",
        )
        print(f"Wrote curve figure          -> {c_png}")
        print(f"Wrote valid provenance fig  -> {p_png}")
        print(f"Wrote 400MB provenance fig  -> {p4_png}")

    if not args.plays_only:
        session_oasst2 = compute_or_load_session_reports(
            Path(args.shards_oasst2),
            UNEDITED_REPL_TURNS_OASST2,
            FALLBACK_PROVENANCE_OASST2_JSON,
            prefer_cached=not args.recompute,
        )
        print("=== OpenAssistant OASST2 (100% human, 4.20M params, 45.24 passes) ===")
        for idx, (u_msg, _, rep) in enumerate(session_oasst2, 1):
            print(f"--- Turn {idx}: You > {u_msg} ---")
            print(format_provenance_markdown(rep) if args.markdown else format_provenance_terminal(rep))
            print()

        co_png = render_oasst2_curve(Path(args.ckpt_oasst2), Path(args.oasst2_curve_out))
        po_png = render_provenance_figure(
            session_oasst2,
            Path(args.prov_oasst2_out),
            title="OpenAssistant OASST2 (100% human dialogue, 4.20M weights, 45.2x passes) — verbatim spans & splice seams",
            subtitle=(
                "Shaded against all 15,373,734 human training chars (4,768 English trees, Apache-2.0). Despite 45.2 passes (val 1.0049 -> 1.2484),\n"
                "0% of reply chars hit >= 48c verbatim runs (max = 38c) and 97.0%-100% of 32-grams are novel; high-entropy Q&A splices every 4-15 chars."
            ),
            amber_legend="32-47 chars (boilerplate phrase; max = 38c)",
            red_legend=">= 48 chars (0% across all 5 turns)",
        )
        print(f"Wrote OASST2 curve figure   -> {co_png}")
        print(f"Wrote OASST2 provenance fig -> {po_png}")

    if not args.oasst2_only:
        session_plays = compute_or_load_session_reports(
            Path(args.shards_plays),
            UNEDITED_REPL_TURNS_PLAYS,
            FALLBACK_PROVENANCE_PLAYS_JSON,
            prefer_cached=not args.recompute,
        )
        print("=== CC0 Standard Ebooks Drama (113 prose plays, 4.20M params, 14.77 passes) ===")
        for idx, (u_msg, _, rep) in enumerate(session_plays, 1):
            print(f"--- Turn {idx}: You > {u_msg} ---")
            print(format_provenance_markdown(rep) if args.markdown else format_provenance_terminal(rep))
            print()

        cp_png = render_plays_curve(Path(args.ckpt_plays), Path(args.plays_curve_out))
        pp_png = render_provenance_figure(
            session_plays,
            Path(args.prov_plays_out),
            title="CC0 Standard Ebooks Drama (113 prose plays, 4.20M weights, 14.8x passes) — verbatim spans & splice seams",
            subtitle=(
                "Shaded against all 15,806,540 human dialogue chars (101 training plays, CC0-1.0). Even 'Oh, my poor head! I wish I were dead!' is a\n"
                "novel 2-factor splice (19c | 18c); 0% of chars hit >= 32c verbatim runs (max = 25c) and 100.0% of 32-grams are novel across all 3 turns."
            ),
            amber_legend="32-47 chars (0% across all 3 turns; max = 25c)",
            red_legend=">= 48 chars (0% across all 3 turns)",
        )
        print(f"Wrote Plays curve figure    -> {cp_png}")
        print(f"Wrote Plays provenance fig  -> {pp_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
