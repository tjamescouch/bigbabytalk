# Formal Combinatorial Template Grammar & Zero-Distillation Specification

All synthetic reasoning episodes in `bigbabytalk` (`bigbabytalk/template_grammar.py`,
`bigbabytalk/procedural_math.py`, `bigbabytalk/procedural_subjects.py`) are produced by a
two-stage **Symbolic Oracle → Randomized Slot-Grammar (`PCFG`)** pipeline with **zero LLM
outputs** and **zero static prose paragraphs**.

## 1. Two-Stage Architecture

```text
  [Symbolic Oracle (Python / sel AST)]        [Audited Non-LLM Lexicons]
   - Arithmetic (+, -, *, /, <, >)             - Faker (en_US, MIT): names, surnames,
   - 2D Compass & Room Graph                     cities, countries, languages, places
   - 6-Row Discrete Physics Table              - Princeton WordNet 3.1 (1985-2012,
   - Timeline Precedence DAG                     pre-LLM BSD): 117,659 human synsets,
   - Live `sel` Parser & Width Checker           POS tags, definitions, antonyms
   - Epistemic Belief / Visibility Table
   - Gender x Number x POS Feature Matrix
   - 4x4x4 Clue Set-Difference Solver
                  \                                   /
                   v                                 v
              +-------------------------------------------+
              |   TemplateGrammar (`GRAMMAR_RULES` PCFG)  |
              |  >= 4 syntactic templates per rule        |
              |  x 8 openers x speech verbs x connectors  |
              +-------------------------------------------+
                                   |
                                   v
                RenderedEpisode(text, template_trace, provenance)
```

## 2. Machine-Enforced Anti-Distillation Invariants (`audit_zero_distillation_grammar`)

Every CI run verifies four static invariants across `GRAMMAR_RULES`:

1. **Mandatory Content Parameterization:** Every utterance template (`<domain>.<role>`) must bind at least one symbolic/lexical content `{slot}`—no static canned sentences or hardcoded stories exist anywhere in the generator.
2. **Bounded Static Span (`<= 68` characters):** No contiguous literal substring between `{slot}` placeholders may exceed `68` characters, structurally ruling out pasted paragraphs or external model completions.
3. **Minimum Syntactic Multiplicity (`>= 4` distinct templates per rule):** Every question, setup, and answer non-terminal provides at least `4` distinct syntactic realizations (`10^23+` rule combinations before lexical slotting), preventing surface-prefix memorization (`"If we drop..."`, `"No, that SEL..."`, `"Hi Leo!..."`).
4. **Explicit Provenance Receipts & Disjoint OOD Holdouts:** Every lexical source belongs to `PROVENANCE_CATALOG` (`SYM_*`, `LEX_FAKER`, `LEX_WORDNET`), while conversational prose comes strictly from human pre-LLM corpora (`TinyStories` and `43` modern CC0 Standard Ebooks plays). All `A15` held-out evaluation proper nouns, arithmetic triples, homographs, and Clue cards are strictly excluded from training generation.
