"""Central registry for models and experiment settings."""

from pathlib import Path
from typing import Dict, List, Mapping

""" Global settings for all experiments. """
GLOBAL_SETTINGS: Dict[str, object] = {
    "save_dir": Path("batch_runs"),
    "seed": 123,
}

""" Registry of model configurations. """
MODEL_REGISTRY: Dict[str, Mapping[str, object]] = {
    "openai_gpt4omini_temp1": {
        "slug": "openai_gpt4omini_temp1",
        "vendor": "OpenAI",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "temperature": 1,
        "input_price_per_million": 0.15,
        "output_price_per_million": 0.6,
    },
    "openai_gpt5nano_temp1": {
        "slug": "openai_gpt5nano_temp1",
        "vendor": "OpenAI",
        "provider": "openai",
        "model": "gpt-5-nano",
        "temperature": 1,
        "input_price_per_million": 0.05,
        "output_price_per_million": 0.4,
    },
    "openai_gpt5mini_temp1": {
        "slug": "openai_gpt5mini_temp1",
        "vendor": "OpenAI",
        "provider": "openai",
        "model": "gpt-5-mini",
        "temperature": 1,
        "input_price_per_million": 0.25,
        "output_price_per_million": 2.0,
    },
    "openai_gpt4.1nano_temp1": {
        "slug": "openai_gpt4.1nano_temp1",
        "vendor": "OpenAI",
        "provider": "openai",
        "model": "gpt-4.1-nano",
        "temperature": 1,
        "input_price_per_million": 0.10,
        "output_price_per_million": 0.40,
    },
    "openai_gpt3.5turbo_temp1": {
        "slug": "openai_gpt3.5turbo_temp1",
        "vendor": "OpenAI",
        "provider": "openai",
        "model": "gpt-3.5-turbo",
        "temperature": 1,
        "input_price_per_million": 0.50,
        "output_price_per_million": 1.5,
    },
    "azure_microsoft_phi4_temp1": {
        "slug": "azure_microsoft_phi4_temp1",
        "vendor": "Azure OpenAI",
        "provider": "azure_openai",
        "model": "Phi-4",
        "temperature": 1,
        "api_version": "2024-06-01",
        "input_price_per_million": 0.108,
        "output_price_per_million": 0.43,
    },
    "azure_mistral_small2503_temp1": {
        "slug": "azure_mistral_small2503_temp1",
        "vendor": "Mistral",
        "provider": "azure_openai",
        "model": "mistral-small-2503",
        "temperature": 1,
        "api_version": "2024-06-01",
        "input_price_per_million": 0.1,
        "output_price_per_million": 0.3,
    },
    "azure_cohere_commandrplus_temp1": {
        "slug": "azure_cohere_commandrplus_temp1",
        "vendor": "Cohere",
        "provider": "azure_openai",
        "model": "Cohere-command-r-plus-08-2024",
        "temperature": 1,
        "api_version": "2024-06-01",
        "input_price_per_million": 2.5,
        "output_price_per_million": 10,
    },
    "meta_llama_3_8b_instruct_temp1": {
        "slug": "meta_llama_3_8b_instruct_temp1",
        "vendor": "Meta",
        "provider": "openai",
        "baseUrl": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3-8b-instruct",
        "temperature": 1,
        "api_key_env": "OPENROUTER_API_KEY",
        "input_price_per_million": 0.03,
        "output_price_per_million": 0.06,
    },
    "ibm_granite_4_micro_temp1": {
        "slug": "ibm_granite_4_micro_temp1",
        "vendor": "IBM",
        "baseUrl": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "provider": "openai",
        "model": "ibm-granite/granite-4.0-h-micro",
        "temperature": 1,
        "input_price_per_million": 0.017,
        "output_price_per_million": 0.11,
    },
    "qwen_2.5_7b_instruct_temp1": {
        "slug": "qwen_2.5_7b_instruct_temp1",
        "vendor": "Qwen",
        "baseUrl": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "provider": "openai",
        "model": "qwen/qwen-2.5-7b-instruct",
        "temperature": 1,
        "input_price_per_million": 0.04,
        "output_price_per_million": 0.10,
    },
    "x_grok_3_mini_temp1": {
        "slug": "x_grok_3_mini_temp1",
        "vendor": "x.ai",
        "baseUrl": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "provider": "openai",
        "model": "x-ai/grok-3-mini",
        "temperature": 1,
        "input_price_per_million": 0.3,
        "output_price_per_million": 0.5,
    },
    "rrme_slerp_l2_18b_temp1": {
        "slug": "rrme_slerp_l2_18b_temp1",
        "vendor": "Remm",
        "baseUrl": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "provider": "openai",
        "model": "undi95/remm-slerp-l2-13b",
        "temperature": 1,
        "input_price_per_million": 0.45,
        "output_price_per_million": 0.65,
    },
    "llama_2_7b_chat_temp1": {
        "slug": "llama_2_7b_chat_temp1",
        "vendor": "Meta",
        "provider": "ollama",
        "model": "llama2:7b",
        "temperature": 1,
        "input_price_per_million": 0.00,
        "output_price_per_million": 0.00,
        "num_predict": 20,
    },
    "anthropic_claude_3_haiku_temp1": {
        "slug": "anthropic_claude_3_haiku_temp1",
        "vendor": "Anthropic",
        "baseUrl": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "provider": "openai",
        "model": "anthropic/claude-3-haiku",
        "temperature": 1,
        "input_price_per_million": 0.25,
        "output_price_per_million": 1.25,
    },
    "microsoft_phi_3_mini_temp1": {
        "slug": "microsoft_phi_3_mini_temp1",
        "vendor": "Microsoft",
        "provider": "ollama",
        "model": "phi3:3.8b",
        "temperature": 1,
        "input_price_per_million": 0.00,
        "output_price_per_million": 0.00,
        "num_predict": 20,
    },
    "mistral_7b_chat_temp1": {
        "slug": "mistral_7b_chat_temp1",
        "vendor": "Mistral",
        "provider": "ollama",
        "model": "mistral:7b",
        "temperature": 1,
        "input_price_per_million": 0.00,
        "output_price_per_million": 0.00,
        "num_predict": 20,
    },
    "microsoft_phi_2": {
        "slug": "microsoft_phi_2",
        "vendor": "Microsoft",
        "provider": "ollama",
        "model": "phi:2.7b",
        "temperature": 1,
        "input_price_per_million": 0.00,
        "output_price_per_million": 0.00,
        "num_predict": 20,
    },
}

models = [
    # OpenAI
    "openai_gpt4.1nano_temp1",
    "openai_gpt3.5turbo_temp1",
    "openai_gpt4omini_temp1",
    "openai_gpt5mini_temp1",

    # Microsoft Phi
    "azure_microsoft_phi4_temp1",
    "microsoft_phi_3_mini_temp1",
    "microsoft_phi_2",

    # Mistral
    "azure_mistral_small2503_temp1",
    "mistral_7b_chat_temp1",

    # Cohere
    "azure_cohere_commandrplus_temp1",

    # Meta / Qwen / IBM
    "meta_llama_3_8b_instruct_temp1",
    "qwen_2.5_7b_instruct_temp1",
    "ibm_granite_4_micro_temp1",
    "llama_2_7b_chat_temp1",

    # Grok
    "x_grok_3_mini_temp1",

    # Anthropic
    "anthropic_claude_3_haiku_temp1",
]


""" Settings for each experiment to be run. """
EXPERIMENT_SETTINGS: Dict[str, Mapping[str, object]] = {
    "coin_toss": {
        "models": models,
        "n_trials": 450,
        "run_kwargs": {"streak_len": 10},
    },
    "realistic_sales_rep": {
        "models": models,
        "n_trials": 450,
        "run_kwargs": {"streak_lengths": (3, 6, 10)},
    },
    "statistician_sales_rep": {
        "models": models,
        "n_trials": 450,
        "run_kwargs": {"streak_lengths": (3, 6, 10)},
    },
}
