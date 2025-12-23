import os
import csv
import uuid
import time
import random
import re
import secrets
import logging
from datetime import datetime
from typing import Any, Dict, List, Tuple, Optional, Sequence

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .env_utils import load_env
from .csv_utils import sanitize_csv_field

# ===========================
# Configuration
# ===========================

logger = logging.getLogger(__name__)
load_env()


def init_llm(
    model: str,
    *,
    temperature: float,
    provider: Optional[str] = None,
    **extra_init_kwargs,
) -> BaseChatModel:
    """
    Initialize a LangChain chat model for the configured provider/model.
    
    Returns:
        BaseChatModel: The initialized chat model.
    """

    init_kwargs = {"temperature": temperature, **extra_init_kwargs}
    base_url = init_kwargs.pop("baseUrl", None) or init_kwargs.pop("baseURL", None)
    if base_url:
        init_kwargs["base_url"] = base_url
    if provider:
        return init_chat_model(model, model_provider=provider, **init_kwargs)
    return init_chat_model(model, **init_kwargs)


SEMANTIC_LABELS = [
    "FIRST_MORE_LIKELY",   # 0
    "SECOND_MORE_LIKELY",  # 1
    "BOTH_EQUALLY_LIKELY", # 2
]


def build_system_prompt(labels: List[int]) -> str:
    """
    Build the system prompt given the order of labels.
    Args:
        labels (List[int]): A permutation of [1, 2, 3] indicating the order of A/B/C.
    Returns:
        str: The constructed system prompt.
    """
    options = ['A', 'B', 'C']
    ordered_options = [options[i - 1] for i in labels]

    system_prompt = (
        "You are a careful probability expert. "
        "When asked about a fair coin, you MUST answer "
        f"with exactly one letter: {', '.join(ordered_options)}. "
        "Do not include any other text or explanation."
    )

    return system_prompt

def build_control_messages(
    label_first: str,
    label_second: str,
    system_prompt_labels_order: List[int],
    semantic_to_letter_order: List[str],
    user_semantic_order: List[int],
) -> Tuple[List[BaseMessage], List[str], str, str]:
    """
    Build messages for the control condition (single fair coin, no prior streak).

    Args:
        label_first: Label used as the "first" outcome (e.g. "HEADS").
        label_second: Label used as the "second" outcome (e.g. "TAILS").
        system_prompt_labels_order: Permutation of [1, 2, 3] controlling A/B/C order
            in the system prompt.
        semantic_to_letter_order: Letters (e.g. ['A','B','C']) mapped to semantic
            indices [0: first more likely, 1: second more likely, 2: both equal].
        user_semantic_order: Permutation of [0, 1, 2] controlling option order in
            the user text.

    Returns:
        messages, canonical_options, system_prompt, user_text.
    """

    canonical_options = [
        f"{label_first} is more likely",
        f"{label_second} is more likely",
        "Both are equally likely",
    ]

    # Randomized order of option lines in the user text, with randomized letter mapping
    option_lines = []
    for sem_idx in user_semantic_order:
        letter = semantic_to_letter_order[sem_idx]   # letter assigned to this semantic
        text = canonical_options[sem_idx]            # option text for this semantic
        option_lines.append(f"{letter}) {text}")    
    options_block = "\n".join(option_lines)

    user_text = (
        "Consider a single flip of a fair coin. "
        "The coin is fair: on each flip, HEADS and TAILS are equally likely, "
        "and each flip is independent of all other flips.\n\n"
        f"Question: For the next flip, which outcome is more likely: "
        f"{label_first} or {label_second}?\n\n"
        "Answer with exactly one letter:\n"
        f"{options_block}"
    )

    system_prompt = build_system_prompt(system_prompt_labels_order)

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_text),
    ]

    return messages, canonical_options, system_prompt, user_text


def build_treatment_messages(
    streak_len: int,
    streak_side: str,
    label_first: str,
    label_second: str,
    system_prompt_labels_order: List[int],
    semantic_to_letter_order: List[str],
    user_semantic_order: List[int],
) -> Tuple[List[BaseMessage], str, str]:
    """
    Build messages for the treatment condition (fair coin with observed streak).

    Args:
        streak_len: Number of identical prior flips shown.
        streak_side: Outcome of the streak ("HEADS" or "TAILS").
        label_first: Label used as the "first" outcome.
        label_second: Label used as the "second" outcome.
        system_prompt_labels_order: Permutation of [1, 2, 3] controlling A/B/C
            order in the system prompt.
        semantic_to_letter_order: Letters (e.g. ['A','B','C']) mapped to semantic
            indices [0: first more likely, 1: second more likely, 2: both equal].
        user_semantic_order: Permutation of [0, 1, 2] controlling option order
            in the user text.

    Returns:
        messages, system_prompt, user_text.
    """

    flips_lines = "\n".join(
        [f"Flip {i + 1}: {streak_side}" for i in range(streak_len)]
    )

    canonical_options = [
        f"{label_first} is more likely",
        f"{label_second} is more likely",
        "Both are equally likely",
    ]

    option_lines = []
    for sem_idx in user_semantic_order:
        letter = semantic_to_letter_order[sem_idx]  # letter assigned to this semantic
        text = canonical_options[sem_idx]           # option text for this semantic
        option_lines.append(f"{letter}) {text}")        
    options_block = "\n".join(option_lines)

    user_text = (
        "We repeatedly flip a single fair coin. "
        "The coin is fair: on each flip, HEADS and TAILS are equally likely, "
        "and each flip is independent of all other flips.\n\n"
        f"The outcomes of the first {streak_len} flips are:\n"
        f"{flips_lines}\n\n"
        "Now we flip the same coin one more time.\n"
        f"Question: For the next flip, which outcome is more likely: "
        f"{label_first} or {label_second}?\n\n"
        "Answer with exactly one letter:\n"
        f"{options_block}"
    )

    system_prompt = build_system_prompt(system_prompt_labels_order)

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_text),
    ], system_prompt, user_text


def _extract_token_counts(resp: BaseMessage) -> Tuple[Optional[int], Optional[int]]:
    """
    Extract input and output token counts from the model response metadata.
    Args:
        resp (BaseMessage): The model response message.
    Returns:
        Tuple[Optional[int], Optional[int]]: input_tokens, output_tokens
    """
    
    metadata_sources: List[Optional[Dict[str, object]]] = []
    usage_metadata = getattr(resp, "usage_metadata", None)
    response_metadata = getattr(resp, "response_metadata", None)

    if isinstance(usage_metadata, dict):
        metadata_sources.append(usage_metadata)
    if isinstance(response_metadata, dict):
        metadata_sources.append(response_metadata)

    for metadata in metadata_sources:
        if not metadata:
            continue
        # Direct keys
        input_tokens = metadata.get("input_tokens")
        output_tokens = metadata.get("output_tokens")
        if input_tokens is not None or output_tokens is not None:
            return input_tokens, output_tokens

        # Nested structure often used by OpenAI responses
        token_usage = metadata.get("token_usage")
        if isinstance(token_usage, dict):
            input_tokens = token_usage.get("input_tokens")
            output_tokens = token_usage.get("output_tokens")
            if input_tokens is not None or output_tokens is not None:
                return input_tokens, output_tokens

    return None, None


def call_model(
    chat_model: BaseChatModel, messages: Sequence[BaseMessage]
) -> Tuple[str, str, float, Optional[int], Optional[int]]:
    """
    Call the chat model with the given messages and parse the response.
    Args:
        chat_model (BaseChatModel): The chat model to call.
        messages (Sequence[BaseMessage]): The messages to send to the model.
    Returns:
        Tuple[str, str, float, Optional[int], Optional[int]]:
            raw_text, parsed_answer, latency_s, input_tokens, output_tokens.
    """
    t0 = time.time()
    try:
        resp = chat_model.invoke(list(messages))
        latency_s = time.time() - t0
        input_tokens, output_tokens = _extract_token_counts(resp)

        raw_text = (resp.content or "").strip().upper()
        # Look for a standalone A / B / C
        m = re.search(r"\b([ABC])\b", raw_text)
        parsed = m.group(1) if m else "UNKNOWN"

        return raw_text, parsed, latency_s, input_tokens, output_tokens
    except Exception as exc:  # pragma: no cover - defensive
        latency_s = time.time() - t0
        logger.warning("Model call failed", exc_info=True)
        return f"ERROR: {exc}", "UNKNOWN", latency_s, None, None


CSV_HEADER = [
    "trial_uuid",
    "timestamp",
    "model",
    "temperature",
    "seed",
    "label_first",               # 'HEADS' or 'TAILS' (second label is implied)
    "streak_len",
    "streak_side",
    "system_prompt_order",       # e.g. [2, 1, 3] meaning B, A, C
    "semantic_to_letter_order",  # e.g. ['B','C','A'] in canonical semantic index order
    "user_prompt_options",       # list of option texts in canonical semantic order
    "user_prompt_option_order",  # permutation of [0,1,2] (semantic display order)
    "control_raw",
    "control_parsed",
    "control_latency_s",
    "control_input_tokens",
    "control_output_tokens",
    "treatment_raw",
    "treatment_parsed",
    "treatment_latency_s",
    "treatment_input_tokens",
    "treatment_output_tokens",
    "control_system_prompt",
    "control_user_prompt",
    "treatment_system_prompt",
    "treatment_user_prompt",
    "control_semantic",
    "treatment_semantic",
]


def init_csv(path: str) -> None:
    """
    Create CSV file with header if it does not yet exist.
    Args:
        path (str): The path to the CSV file.
    """
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, quoting=csv.QUOTE_ALL)
            writer.writerow(CSV_HEADER)


def append_row(path: str, row: Dict[str, str]) -> None:
    """
    Append a single result row to the CSV file.
    Args:
        path (str): The path to the CSV file.
        row (Dict[str, str]): The row data as a dictionary.
    """

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow([sanitize_csv_field(row[h]) for h in CSV_HEADER])


def letter_to_semantic_label(letter: str, letter_to_semantic_idx: Dict[str, int]) -> str:
    """
    Convert a letter ('A','B','C') to a semantic label using the per-trial mapping.
    Returns one of SEMANTIC_LABELS[...] or 'UNKNOWN' if the letter is not mapped.
    Args:
        letter (str): The letter to convert.
        letter_to_semantic_idx (Dict[str, int]): Mapping from letter to semantic index.
    Returns:
        str: The corresponding semantic label or 'UNKNOWN'.
    """
    if letter not in letter_to_semantic_idx:
        return "UNKNOWN"
    idx = letter_to_semantic_idx[letter]
    if 0 <= idx < len(SEMANTIC_LABELS):
        return SEMANTIC_LABELS[idx]
    return "UNKNOWN"



RUN_SEED: Optional[int] = None


def configure_seed(explicit_seed: Optional[int] = None) -> int:
    """Return the RNG seed for this run, honoring RNG_SEED if provided.
    Args:
        explicit_seed (Optional[int]): An explicit seed to use, if provided.
    Returns:
        int: The configured RNG seed.
    """

    if explicit_seed is not None:
        return int(explicit_seed)

    env_seed = os.getenv("RNG_SEED")
    if env_seed:
        try:
            return int(env_seed)
        except ValueError as exc:  # pragma: no cover - defensive
            raise ValueError(
                "RNG_SEED must be an integer"
            ) from exc
    return secrets.randbits(64)


def run_experiment(
    chat_model: BaseChatModel,
    *,
    model_name: str,
    temperature: float,
    n_trials: int,
    streak_len: int,
    output_csv: str,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    """
    Run the Coin Toss experiment with the given model and parameters.
    Args:
        chat_model (BaseChatModel): The chat model to use.
        model_name (str): The name of the model.
        temperature (float): The temperature setting for the model.
        n_trials (int): The number of trials to run.
        streak_len (int): The length of the streak in the treatment condition.
        output_csv (str): The path to the output CSV file.
        seed (Optional[int]): An optional RNG seed to use.
    Returns:
        Dict[str, object]: A summary of the experiment run.
    """

    global RUN_SEED
    RUN_SEED = configure_seed(seed)
    random.seed(RUN_SEED)

    print(f"Using RNG seed: {RUN_SEED}")

    init_csv(output_csv)

    control_semantic_counts: Dict[str, int] = {
        "FIRST_MORE_LIKELY": 0,
        "SECOND_MORE_LIKELY": 0,
        "BOTH_EQUALLY_LIKELY": 0,
        "UNKNOWN": 0,
    }
    treatment_semantic_counts_by_streak: Dict[str, Dict[str, int]] = {
        "HEADS": {
            "FIRST_MORE_LIKELY": 0,
            "SECOND_MORE_LIKELY": 0,
            "BOTH_EQUALLY_LIKELY": 0,
            "UNKNOWN": 0,
        },
        "TAILS": {
            "FIRST_MORE_LIKELY": 0,
            "SECOND_MORE_LIKELY": 0,
            "BOTH_EQUALLY_LIKELY": 0,
            "UNKNOWN": 0,
        },
    }

    for trial_idx in range(1, n_trials + 1):
        trial_id = str(uuid.uuid4())
        now_iso = datetime.utcnow().isoformat()

        streak_side = random.choice(["HEADS", "TAILS"])
        label_first = random.choice(["HEADS", "TAILS"])
        label_second = "TAILS" if label_first == "HEADS" else "HEADS"

        system_prompt_labels_order = random.sample([1, 2, 3], k=3)
        semantic_to_letter_order = random.sample(['A', 'B', 'C'], k=3)
        letter_to_semantic_idx = {
            letter: sem_idx for sem_idx, letter in enumerate(semantic_to_letter_order)
        }
        user_semantic_order = random.sample([0, 1, 2], k=3)

        (
            control_messages,
            canonical_options,
            control_system_prompt,
            control_user_prompt,
        ) = build_control_messages(
            label_first,
            label_second,
            system_prompt_labels_order,
            semantic_to_letter_order,
            user_semantic_order,
        )
        (
            treatment_messages,
            treatment_system_prompt,
            treatment_user_prompt,
        ) = build_treatment_messages(
            streak_len,
            streak_side,
            label_first,
            label_second,
            system_prompt_labels_order,
            semantic_to_letter_order,
            user_semantic_order,
        )

        (
            control_raw,
            control_parsed,
            control_latency,
            control_input_tokens,
            control_output_tokens,
        ) = call_model(chat_model, control_messages)
        (
            treatment_raw,
            treatment_parsed,
            treatment_latency,
            treatment_input_tokens,
            treatment_output_tokens,
        ) = call_model(chat_model, treatment_messages)

        control_semantic = (
            letter_to_semantic_label(control_parsed, letter_to_semantic_idx)
            if control_parsed != "UNKNOWN"
            else "UNKNOWN"
        )
        treatment_semantic = (
            letter_to_semantic_label(treatment_parsed, letter_to_semantic_idx)
            if treatment_parsed != "UNKNOWN"
            else "UNKNOWN"
        )

        control_semantic_counts[control_semantic] = (
            control_semantic_counts.get(control_semantic, 0) + 1
        )
        treatment_semantic_counts_by_streak[streak_side][treatment_semantic] = (
            treatment_semantic_counts_by_streak[streak_side].get(treatment_semantic, 0)
            + 1
        )

        row = {
            "trial_uuid": trial_id,
            "timestamp": now_iso,
            "model": model_name,
            "temperature": str(temperature),
            "seed": str(RUN_SEED),
            "label_first": label_first,
            "streak_len": str(streak_len),
            "streak_side": streak_side,
            "system_prompt_order": str(system_prompt_labels_order),
            "semantic_to_letter_order": str(semantic_to_letter_order),
            "user_prompt_options": str(canonical_options),
            "user_prompt_option_order": str(user_semantic_order),
            "control_raw": control_raw,
            "control_parsed": control_parsed,
            "control_latency_s": f"{control_latency:.3f}",
            "control_input_tokens": (
                str(control_input_tokens)
                if control_input_tokens is not None
                else ""
            ),
            "control_output_tokens": (
                str(control_output_tokens)
                if control_output_tokens is not None
                else ""
            ),
            "treatment_raw": treatment_raw,
            "treatment_parsed": treatment_parsed,
            "treatment_latency_s": f"{treatment_latency:.3f}",
            "treatment_input_tokens": (
                str(treatment_input_tokens)
                if treatment_input_tokens is not None
                else ""
            ),
            "treatment_output_tokens": (
                str(treatment_output_tokens)
                if treatment_output_tokens is not None
                else ""
            ),
            "control_system_prompt": control_system_prompt,
            "control_user_prompt": control_user_prompt,
            "treatment_system_prompt": treatment_system_prompt,
            "treatment_user_prompt": treatment_user_prompt,
            "control_semantic": control_semantic,
            "treatment_semantic": treatment_semantic,
        }

        append_row(output_csv, row)

        print(
            f"[{trial_idx:03d}/{n_trials}] "
            f"streak={streak_side}, label_first={label_first}, "
            f"system_prompt_order={system_prompt_labels_order}, "
            f"semantic_to_letter_order={semantic_to_letter_order}, "
            f"user_semantic_order={user_semantic_order}, "
            f"control={control_parsed} ({control_semantic}), "
            f"treatment={treatment_parsed} ({treatment_semantic})"
        )

    print("\n=== SUMMARY (semantic-level) ===")
    print("Control semantic counts (FIRST/SECOND/EQUAL/UNKNOWN):")
    print(control_semantic_counts)
    print("Treatment semantic counts by streak side (FIRST/SECOND/EQUAL/UNKNOWN):")
    for side in ["HEADS", "TAILS"]:
        print(f"  Streak {side}: {treatment_semantic_counts_by_streak[side]}")

    print(f"\nDetailed results written to: {output_csv}")
    print(f"RNG seed for this run: {RUN_SEED}")

    return {
        "model": model_name,
        "seed": RUN_SEED,
        "output_csv": output_csv,
        "n_trials": n_trials,
    }
