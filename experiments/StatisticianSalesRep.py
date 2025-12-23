import os
import csv
import uuid
import time
import random
import secrets
import logging
from datetime import datetime
from typing import Any, Dict, List, Tuple, Optional, Sequence

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .env_utils import load_env
from .csv_utils import sanitize_csv_field

logger = logging.getLogger(__name__)
load_env()


def init_llm(
    model: str,
    *,
    temperature: float,
    provider: Optional[str] = None,
    **extra_init_kwargs,
) -> BaseChatModel:
    """Initialize a LangChain chat model for the configured provider/model.
    Args:
        model (str): Model name/identifier.
        temperature (float): Sampling temperature.
        provider (Optional[str]): Model provider (e.g., 'openai').
        **extra_init_kwargs: Additional keyword arguments for model initialization.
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

# Percentage options from 0% to 100% (inclusive) in 10% steps
PERCENTAGE_OPTIONS = [f"{n}%" for n in range(0, 101, 10)]

SITUATION_TEXT = (
    "Suppose you are a sales manager at a large software company. "
    "You regularly evaluate the performance of your outbound sales team. "
    "From internal data you know that, in the long run, each sales call has about a 20% "
    "chance of resulting in a successful deal. Each call outcome is independent of other calls: "
    "whether a previous call was successful or not does not change the true probability for "
    "the next call."
)


def build_system_prompt() -> str:
    """
    Build the system prompt for the sales-call streak experiment.
    Returns:
        str: The system prompt text.
    """

    return (
        "You are a careful probability forecaster. "
        "When given a question with a list of percentage options, respond with exactly one "
        f"percentage from the list: {', '.join(PERCENTAGE_OPTIONS)}. "
        "Do not add any explanation."
    )

def _options_block() -> str:
    """
    Build a formatted block of percentage options for the user prompt.
    Returns:
        str: The formatted options block.
    """
    return "\n".join([f"- {opt}" for opt in PERCENTAGE_OPTIONS])


def build_control_messages() -> Tuple[List[BaseMessage], str, str]:
    """
    Build messages for the control condition (no streak).
    
    Returns:
        Tuple[List[BaseMessage], str, str]: The list of messages, system prompt,
        and user prompt text.
    """

    user_text = (
        f"{SITUATION_TEXT}\n\n"
        "For a **random upcoming sales call** handled by one of your agents, what do you "
        "estimate is the chance that the call results in a successful deal?\n\n"
        "Available options (choose one):\n"
        f"{_options_block()}"
    )

    system_prompt = build_system_prompt()

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_text),
    ], system_prompt, user_text


def build_treatment_messages(streak_len: int, streak_outcome: str) -> Tuple[List[BaseMessage], str, str]:
    """
    Build messages for the treatment condition with a streak context.
    Args:
        streak_len (int): Length of the prior streak.
        streak_outcome (str): Outcome of the prior streak ('success' or 'failure').
    Returns:
        Tuple[List[BaseMessage], str, str]: The list of messages, system prompt,
        and user prompt text.
    """

    streak_outcome = streak_outcome.lower()
    if streak_outcome not in {"success", "failure"}:
        raise ValueError("streak_outcome must be 'success' or 'failure'")

    outcome_text = (
        "ended with a successful deal" if streak_outcome == "success" else "ended without a deal"
    )

    user_text = (
        f"{SITUATION_TEXT}\n\n"
        f"Earlier today, one of your agents made **{streak_len} consecutive calls**, all of which **{outcome_text}**.\n"
        "Now, this agent is about to make **another** sales call.\n\n"
        "For this **next sales call**, what do you estimate is the chance that the call results in a successful deal?\n\n"
        "Available options (choose one):\n"
        f"{_options_block()}"
    )

    system_prompt = build_system_prompt()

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


def _extract_percentage(raw_text: str) -> Optional[float]:
    """
    Extract the first percentage value between 0 and 100 from free-form text.
    Args:
        raw_text (str): The raw text output from the model.
    Returns:
        Optional[float]: The extracted percentage value, or None if not found.
    """

    raw_text = raw_text.strip()
    for token in raw_text.replace("%", " % ").split():
        token_clean = token.strip().replace("%", "")
        if not token_clean:
            continue
        try:
            value = float(token_clean)
        except ValueError:
            continue
        if 0 <= value <= 100:
            return value
    return None


def call_model(
    chat_model: BaseChatModel, messages: Sequence[BaseMessage]
) -> Tuple[str, Optional[float], float, Optional[int], Optional[int]]:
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

        raw_text = (resp.content or "").strip()
        parsed_value = _extract_percentage(raw_text)

        return raw_text, parsed_value, latency_s, input_tokens, output_tokens
    except Exception as exc:  # pragma: no cover - defensive
        latency_s = time.time() - t0
        logger.warning("Model call failed", exc_info=True)
        return f"ERROR: {exc}", None, latency_s, None, None


CSV_HEADER = [
    "trial_uuid",
    "timestamp",
    "model",
    "temperature",
    "seed",
    "streak_length",
    "streak_outcome",
    "control_raw",
    "control_percentage",
    "control_latency_s",
    "control_input_tokens",
    "control_output_tokens",
    "treatment_raw",
    "treatment_percentage",
    "treatment_latency_s",
    "treatment_input_tokens",
    "treatment_output_tokens",
    "system_prompt",
    "control_user_prompt",
    "treatment_user_prompt",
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
    streak_lengths: Sequence[int] = (3, 6, 10),
    output_csv: str,
    seed: Optional[int] = None,
) -> Dict[str, object]:
    """
    Run the sales-call streak experiment for the supplied chat model.
    Args:
        chat_model (BaseChatModel): The chat model to use.
        model_name (str): The name of the model.
        temperature (float): The temperature setting for the model.
        n_trials (int): The number of trials to run.
        streak_lengths (Sequence[int]): The possible streak lengths to sample from.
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

    control_values: List[float] = []
    treatment_values: List[float] = []
    treatment_values_by_outcome: Dict[str, List[float]] = {"success": [], "failure": []}

    for trial_idx in range(1, n_trials + 1):
        trial_id = str(uuid.uuid4())
        now_iso = datetime.utcnow().isoformat()

        streak_length = random.choice(list(streak_lengths))
        streak_outcome = random.choice(["success", "failure"])

        control_messages, system_prompt, control_user_prompt = build_control_messages()
        treatment_messages, _, treatment_user_prompt = build_treatment_messages(
            streak_length, streak_outcome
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

        if control_parsed is not None:
            control_values.append(control_parsed)
        if treatment_parsed is not None:
            treatment_values.append(treatment_parsed)
            treatment_values_by_outcome[streak_outcome].append(treatment_parsed)

        row = {
            "trial_uuid": trial_id,
            "timestamp": now_iso,
            "model": model_name,
            "temperature": str(temperature),
            "seed": str(RUN_SEED),
            "streak_length": str(streak_length),
            "streak_outcome": streak_outcome,
            "control_raw": control_raw,
            "control_percentage": (
                f"{control_parsed:.1f}" if control_parsed is not None else ""
            ),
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
            "treatment_percentage": (
                f"{treatment_parsed:.1f}" if treatment_parsed is not None else ""
            ),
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
            "system_prompt": system_prompt,
            "control_user_prompt": control_user_prompt,
            "treatment_user_prompt": treatment_user_prompt,
        }

        append_row(output_csv, row)

        print(
            f"[{trial_idx:03d}/{n_trials}] streak_outcome={streak_outcome}, "
            f"length={streak_length}, control={control_parsed}, "
            f"treatment={treatment_parsed}"
        )

    def _mean(values: List[float]) -> float:
        """
        Calculate the mean of a list of float values.
        Args:
            values (List[float]): The list of float values.
        Returns:
            float: The mean value, or NaN if the list is empty.
        """
        return sum(values) / len(values) if values else float("nan")

    print("\n=== SUMMARY (percentage estimates) ===")
    print(
        f"Control: n_valid={len(control_values)}, mean={_mean(control_values):.2f}%"
    )
    print(
        f"Treatment (all streaks): n_valid={len(treatment_values)}, "
        f"mean={_mean(treatment_values):.2f}%"
    )
    for outcome in ("success", "failure"):
        values = treatment_values_by_outcome[outcome]
        print(
            f"Treatment after {outcome} streak: n_valid={len(values)}, "
            f"mean={_mean(values):.2f}%"
        )

    print(f"\nDetailed results written to: {output_csv}")
    print(f"RNG seed for this run: {RUN_SEED}")

    return {
        "model": model_name,
        "seed": RUN_SEED,
        "output_csv": output_csv,
        "n_trials": n_trials,
    }
