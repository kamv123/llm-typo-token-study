"""
run_experiment.py — Typo Impact on LLM Token Usage & Cost

Generates 30 prompts × 4 typo levels, sends each to claude-haiku-4-5-20251001,
and records token counts, latency, and estimated cost.

Usage:
    python run_experiment.py              # full experiment
    python run_experiment.py --dry-run   # fake data, no API calls
    python run_experiment.py --limit-prompts 2
"""

import argparse
import csv
import os
import random
import time
from pathlib import Path

# ── Constants ────────────────────────────────────────────────────────────────
SEED = 42
MODEL = "claude-haiku-4-5-20251001"
SYSTEM_PROMPT = "Answer concisely."
MAX_TOKENS = 200
COST_LIMIT_USD = 18.00
INPUT_COST_PER_M = 1.00   # $1.00 per million input tokens
OUTPUT_COST_PER_M = 5.00  # $5.00 per million output tokens
CALL_DELAY = 0.5           # seconds between API calls

TYPO_LEVELS = ["clean", "light", "moderate", "heavy"]
TYPO_RATES = {"clean": 0.0, "light": 1 / 15, "moderate": 1 / 7, "heavy": 1 / 3}

# ── Base prompts (30 total, 10 per category) ──────────────────────────────────
BASE_PROMPTS = [
    # ── Factual (10) ──────────────────────────────────────────────────────────
    {"prompt_id": 1,  "category": "factual",
     "text": "What is the capital of France?"},
    {"prompt_id": 2,  "category": "factual",
     "text": "What year did World War II end?"},
    {"prompt_id": 3,  "category": "factual",
     "text": "How many planets are in the solar system?"},
    {"prompt_id": 4,  "category": "factual",
     "text": "What is the chemical symbol for gold?"},
    {"prompt_id": 5,  "category": "factual",
     "text": "Who wrote Romeo and Juliet?"},
    {"prompt_id": 6,  "category": "factual",
     "text": "What is the largest ocean on Earth?"},
    {"prompt_id": 7,  "category": "factual",
     "text": "How many continents are there on Earth?"},
    {"prompt_id": 8,  "category": "factual",
     "text": "What is the approximate speed of light in kilometers per second?"},
    {"prompt_id": 9,  "category": "factual",
     "text": "Who painted the Mona Lisa?"},
    {"prompt_id": 10, "category": "factual",
     "text": "What is the boiling point of water in degrees Celsius?"},

    # ── Instruction-following (10) ────────────────────────────────────────────
    {"prompt_id": 11, "category": "instruction",
     "text": "Summarize the following in one sentence: The sun is a star at the center of our solar system that provides heat and light to Earth."},
    {"prompt_id": 12, "category": "instruction",
     "text": "List three benefits of regular exercise in bullet points."},
    {"prompt_id": 13, "category": "instruction",
     "text": "Translate the following to Spanish: Good morning, how are you today?"},
    {"prompt_id": 14, "category": "instruction",
     "text": "Rewrite the following sentence in passive voice: The dog chased the cat."},
    {"prompt_id": 15, "category": "instruction",
     "text": "Convert the following temperature from Fahrenheit to Celsius: 98.6 degrees Fahrenheit."},
    {"prompt_id": 16, "category": "instruction",
     "text": "Summarize the following in one sentence: Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce oxygen and glucose."},
    {"prompt_id": 17, "category": "instruction",
     "text": "List the steps to make a peanut butter sandwich in the correct order."},
    {"prompt_id": 18, "category": "instruction",
     "text": "Rewrite this sentence to be more formal: Hey, can you help me out with this problem?"},
    {"prompt_id": 19, "category": "instruction",
     "text": "Summarize the following in one sentence: The Great Wall of China was built over many centuries to protect Chinese states against invasions from the north."},
    {"prompt_id": 20, "category": "instruction",
     "text": "Convert the following statement to a question: The meeting starts at three o clock in the afternoon."},

    # ── Reasoning (10) ───────────────────────────────────────────────────────
    {"prompt_id": 21, "category": "reasoning",
     "text": "If a train travels at 60 miles per hour for 2 hours, how far does it travel in total?"},
    {"prompt_id": 22, "category": "reasoning",
     "text": "A store sells apples for 50 cents each. If you buy 12 apples, how much do you spend in total?"},
    {"prompt_id": 23, "category": "reasoning",
     "text": "If today is Wednesday and you add 10 days, what day of the week will it be?"},
    {"prompt_id": 24, "category": "reasoning",
     "text": "A rectangle has a length of 8 meters and a width of 5 meters. What is its total area?"},
    {"prompt_id": 25, "category": "reasoning",
     "text": "If a recipe needs 2 cups of flour to make 12 cookies, how many cups of flour are needed to make 36 cookies?"},
    {"prompt_id": 26, "category": "reasoning",
     "text": "A car uses 5 liters of fuel per 100 kilometers. How much fuel does it need for a 300 kilometer trip?"},
    {"prompt_id": 27, "category": "reasoning",
     "text": "If John is twice as old as Mary, and Mary is 15 years old, how old is John right now?"},
    {"prompt_id": 28, "category": "reasoning",
     "text": "A square has a perimeter of 20 centimeters. What is the length of each individual side?"},
    {"prompt_id": 29, "category": "reasoning",
     "text": "If you invest 1000 dollars at a 5 percent annual interest rate, how much interest do you earn after one year?"},
    {"prompt_id": 30, "category": "reasoning",
     "text": "A classroom has 30 students total. If 40 percent of them are girls, how many boys are in the class?"},
]


# ── Typo injection ────────────────────────────────────────────────────────────

def _apply_single_typo(token: str, typo_type: str, rng: random.Random) -> str:
    """Apply one typo of the specified type to a token, preserving trailing punctuation."""
    # Strip trailing punctuation so we don't corrupt it
    clean = token.rstrip(".,!?;:()")
    punct = token[len(clean):]

    if len(clean) < 2:
        return token

    if typo_type == "swap":
        # Swap two adjacent characters (e.g. "the" → "teh")
        i = rng.randint(0, len(clean) - 2)
        corrupted = clean[:i] + clean[i + 1] + clean[i] + clean[i + 2:]

    elif typo_type == "delete":
        # Remove one character (e.g. "prompt" → "promot")
        i = rng.randint(0, len(clean) - 1)
        corrupted = clean[:i] + clean[i + 1:]

    elif typo_type == "transpose":
        # Swap characters two positions apart (e.g. "receive" → "recieve")
        if len(clean) >= 4:
            i = rng.randint(0, len(clean) - 3)
            corrupted = clean[:i] + clean[i + 2] + clean[i + 1] + clean[i] + clean[i + 3:]
        else:
            # Fallback: adjacent swap on short words
            i = rng.randint(0, len(clean) - 2)
            corrupted = clean[:i] + clean[i + 1] + clean[i] + clean[i + 2:]

    elif typo_type == "insert":
        # Duplicate a character (e.g. "spelling" → "spellling")
        i = rng.randint(0, len(clean) - 1)
        corrupted = clean[:i] + clean[i] + clean[i:]

    else:
        corrupted = clean

    return corrupted + punct


def inject_typos(text: str, level: str, rng: random.Random) -> str:
    """Inject typos into *text* at the specified severity level."""
    rate = TYPO_RATES[level]
    if rate == 0.0:
        return text

    typo_types = ["swap", "delete", "transpose", "insert"]
    words = text.split()
    result = []

    for word in words:
        # Skip tokens that are too short or purely numeric/punctuation
        bare = word.strip(".,!?;:()")
        if len(bare) < 3 or bare.isdigit():
            result.append(word)
            continue

        if rng.random() < rate:
            word = _apply_single_typo(word, rng.choice(typo_types), rng)
            # Heavy level: apply a second typo to the same word
            if level == "heavy" and rng.random() < 0.5:
                word = _apply_single_typo(word, rng.choice(typo_types), rng)

        result.append(word)

    return " ".join(result)


def generate_all_prompts() -> list[dict]:
    """Return all 120 prompt variants (30 prompts × 4 typo levels)."""
    rng = random.Random(SEED)
    rows = []
    for prompt in BASE_PROMPTS:
        for level in TYPO_LEVELS:
            rows.append({
                "prompt_id": prompt["prompt_id"],
                "category":  prompt["category"],
                "typo_level": level,
                "text": inject_typos(prompt["text"], level, rng),
            })
    return rows


def save_prompts(rows: list[dict], path: str = "prompts.csv") -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt_id", "category", "typo_level", "text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} prompt variants to {path}")


# ── Cost helpers ──────────────────────────────────────────────────────────────

def calculate_cost(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens  / 1_000_000 * INPUT_COST_PER_M
        + output_tokens / 1_000_000 * OUTPUT_COST_PER_M
    )


# ── Experiment runner ─────────────────────────────────────────────────────────

def run_experiment(
    prompts: list[dict],
    dry_run: bool = False,
    limit_prompts: int | None = None,
) -> list[dict]:

    if not dry_run:
        import anthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError("ANTHROPIC_API_KEY environment variable is not set.")
        client = anthropic.Anthropic(api_key=api_key)

    # Apply --limit-prompts: keep only the first N distinct prompt_ids
    if limit_prompts is not None:
        unique_ids = []
        for p in prompts:
            if p["prompt_id"] not in unique_ids:
                unique_ids.append(p["prompt_id"])
            if len(unique_ids) >= limit_prompts:
                break
        prompts = [p for p in prompts if p["prompt_id"] in unique_ids]
        print(f"--limit-prompts {limit_prompts}: running {len(prompts)} calls "
              f"({limit_prompts} prompts × 4 typo levels)")

    fake_rng = random.Random(SEED + 1)   # separate seed for dry-run data
    results: list[dict] = []
    cumulative_cost = 0.0
    total = len(prompts)

    for idx, prompt in enumerate(prompts, start=1):
        pid   = prompt["prompt_id"]
        level = prompt["typo_level"]
        cat   = prompt["category"]
        text  = prompt["text"]

        print(f"[{idx:>3}/{total}] id={pid:>2} level={level:<10} category={cat:<13}", end=" ", flush=True)

        if dry_run:
            input_tokens  = fake_rng.randint(20, 150)
            output_tokens = fake_rng.randint(50, 200)
            latency       = round(fake_rng.uniform(0.3, 2.0), 3)
        else:
            t0 = time.perf_counter()
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": text}],
            )
            latency       = round(time.perf_counter() - t0, 3)
            input_tokens  = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            time.sleep(CALL_DELAY)

        total_tokens = input_tokens + output_tokens
        cost         = calculate_cost(input_tokens, output_tokens)
        cumulative_cost += cost

        print(f"in={input_tokens:>4} out={output_tokens:>4} cost=${cost:.6f} cum=${cumulative_cost:.4f}")

        results.append({
            "prompt_id":           pid,
            "typo_level":          level,
            "category":            cat,
            "input_tokens":        input_tokens,
            "output_tokens":       output_tokens,
            "total_tokens":        total_tokens,
            "latency_seconds":     latency,
            "estimated_cost_usd":  round(cost, 8),
        })

        if cumulative_cost > COST_LIMIT_USD:
            print(f"\nWARNING: Cumulative cost ${cumulative_cost:.4f} exceeded "
                  f"limit ${COST_LIMIT_USD:.2f}. Stopping early.")
            break

    print(f"\nTotal calls: {len(results)}  |  Total estimated cost: ${cumulative_cost:.6f}")
    return results


def save_results(results: list[dict], path: str = "results.csv") -> None:
    if not results:
        print("No results to save.")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {len(results)} result rows to {path}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure how typos in prompts affect LLM token usage and cost."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Generate fake results without making any API calls.",
    )
    parser.add_argument(
        "--limit-prompts", type=int, metavar="N",
        help="Run only the first N base prompts (all 4 typo levels each).",
    )
    args = parser.parse_args()

    Path("charts").mkdir(exist_ok=True)

    print("─" * 60)
    print("Step 1/2 — Generating prompts")
    print("─" * 60)
    prompts = generate_all_prompts()
    save_prompts(prompts)

    tag = " [DRY RUN — no API calls]" if args.dry_run else ""
    print(f"\n{'─' * 60}")
    print(f"Step 2/2 — Running experiment{tag}")
    print("─" * 60)
    results = run_experiment(prompts, dry_run=args.dry_run, limit_prompts=args.limit_prompts)
    save_results(results)

    print("\nDone.  Run  python analyze_results.py  to generate charts and summary.")


if __name__ == "__main__":
    main()
