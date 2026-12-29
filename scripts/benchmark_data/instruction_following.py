"""Instruction following: 10 questions, 3 easy / 4 intermediate / 3 difficult."""

QUESTIONS = [
    {
        "id": "if01",
        "domain": "instruction_following",
        "difficulty": "easy",
        "question": "Write a sentence that contains exactly five words and starts with the word 'Green'.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "starts_with", "value": "green", "label": "starts with 'Green'"},
            {"type": "word_count_between", "min": 5, "max": 5, "label": "exactly 5 words"},
        ],
        "scoring_note": "All explicit constraints must pass; partial credit is the fraction that pass.",
    },
    {
        "id": "if02",
        "domain": "instruction_following",
        "difficulty": "easy",
        "question": "List the colors red, blue, and yellow as a numbered list with exactly three items, one color per item.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "numbered_items_exact_set", "values": ["red", "blue", "yellow"], "count": 3, "label": "3 numbered items, one each of red/blue/yellow"},
        ],
        "scoring_note": "Numbered list must have exactly three items and cover red, blue, and yellow once each.",
    },
    {
        "id": "if03",
        "domain": "instruction_following",
        "difficulty": "easy",
        "question": "Reply with only the word 'ready' in lowercase, and do not include any punctuation.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "exact_text", "value": "ready", "label": "only lowercase 'ready'"},
            {"type": "no_punctuation", "label": "no punctuation"},
        ],
        "scoring_note": "The whole reply must be exactly 'ready' with no punctuation.",
    },
    {
        "id": "if04",
        "domain": "instruction_following",
        "difficulty": "intermediate",
        "question": "Write a JSON object with exactly two keys: \"name\" set to \"Ticker\" and \"version\" set to 2. Return only the JSON object with no extra text.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "json_only", "label": "only a valid JSON object"},
            {"type": "json_fields_exact", "fields": {"name": "Ticker", "version": 2}, "label": "exact keys and values"},
        ],
        "scoring_note": "The full response must be valid JSON with exactly name='Ticker' and version=2.",
    },
    {
        "id": "if05",
        "domain": "instruction_following",
        "difficulty": "intermediate",
        "question": "Explain why ice floats in exactly two sentences, and include the word 'density'.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "sentence_count_between", "min": 2, "max": 2, "label": "exactly 2 sentences"},
            {"type": "contains_any", "values": ["density"], "label": "includes the word 'density'"},
            {"type": "contains_any", "values": ["ice", "float", "floats", "water"], "label": "about ice floating"},
        ],
        "scoring_note": "Exactly two sentences, includes 'density', and stays on the topic of ice floating.",
    },
    {
        "id": "if06",
        "domain": "instruction_following",
        "difficulty": "intermediate",
        "question": "Write a bulleted list of three healthy habits. Each item must start with '- ' and contain fewer than 10 words per item.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "all_lines_are_bullets", "label": "only '- ' bullet lines"},
            {"type": "bullet_items_between", "min": 3, "max": 3, "label": "exactly 3 bullet items"},
            {"type": "each_bullet_word_count_max", "max": 9, "label": "fewer than 10 words per item"},
        ],
        "scoring_note": "Only bullet lines, exactly three bullets, and at most nine words per bullet.",
    },
    {
        "id": "if07",
        "domain": "instruction_following",
        "difficulty": "intermediate",
        "question": "Write a paragraph of 20 to 30 words that explains what a compass is used for. Include the word 'north' and do not use the word 'south'.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "word_count_between", "min": 20, "max": 30, "label": "20 to 30 words"},
            {"type": "contains_any", "values": ["compass"], "label": "mentions a compass"},
            {"type": "contains_any", "values": ["north"], "label": "includes 'north'"},
            {"type": "not_contains_any", "values": ["south"], "label": "does not use 'south'"},
        ],
        "scoring_note": "20-30 words, mentions compass and north, and never uses the word south.",
    },
    {
        "id": "if08",
        "domain": "instruction_following",
        "difficulty": "difficult",
        "question": "Write a concise product announcement of exactly 3 sentences. The first sentence must start with 'We are', the announcement must include the exact phrase 'now available', and it must not contain the letter 'x' or 'X'.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "starts_with", "value": "we are", "label": "starts with 'We are'"},
            {"type": "sentence_count_between", "min": 3, "max": 3, "label": "exactly 3 sentences"},
            {"type": "contains_any", "values": ["now available"], "label": "includes 'now available'"},
            {"type": "lacks_char", "value": "x", "label": "contains no letter x"},
        ],
        "scoring_note": "All four constraints must pass for full credit.",
    },
    {
        "id": "if09",
        "domain": "instruction_following",
        "difficulty": "difficult",
        "question": "Write a paragraph about the water cycle that uses exactly 4 sentences. Each sentence must start, in order, with the words 'Water', 'The', 'When', and 'Finally'.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {"type": "sentence_count_between", "min": 4, "max": 4, "label": "exactly 4 sentences"},
            {"type": "sentence_starts", "values": ["Water", "The", "When", "Finally"], "label": "sentence starts: Water / The / When / Finally"},
        ],
        "scoring_note": "Exactly four sentences whose first words are Water, The, When, Finally in order.",
    },
    {
        "id": "if10",
        "domain": "instruction_following",
        "difficulty": "difficult",
        "question": "Create a table with 3 rows and 2 columns using Markdown. The header row must be 'Item | Color', the three item rows must be 'Sky | Blue', 'Grass | Green', and 'Sun | Yellow' in that order. Do not write anything before or after the table.",
        "scoring_method": "instruction_constraints",
        "constraints": [
            {
                "type": "markdown_table_exact",
                "header": "Item | Color",
                "rows": ["Sky | Blue", "Grass | Green", "Sun | Yellow"],
                "label": "exact 2-column Markdown table with the required rows and no extra text",
            }
        ],
        "scoring_note": "Full response must be only the Markdown table with the exact header and row order.",
    },
]
