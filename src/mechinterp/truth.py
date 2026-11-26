"""The true/false city statements of notebook 02, and the activation collector that reads them.
Notebook 02 builds its probes on these; notebook 03 intervenes with the direction they give."""

import random

import numpy as np
import torch

EUROPE = {
    "Paris": "France", "Lyon": "France", "Berlin": "Germany", "Munich": "Germany",
    "Hamburg": "Germany", "Madrid": "Spain", "Barcelona": "Spain", "Seville": "Spain",
    "Rome": "Italy", "Milan": "Italy", "Naples": "Italy", "Lisbon": "Portugal",
    "Vienna": "Austria", "Warsaw": "Poland", "Krakow": "Poland", "Athens": "Greece",
    "Dublin": "Ireland", "Oslo": "Norway", "Stockholm": "Sweden", "Helsinki": "Finland",
    "Copenhagen": "Denmark", "Brussels": "Belgium", "Budapest": "Hungary", "Zurich": "Switzerland",
}
ELSEWHERE = {
    "Cairo": "Egypt", "Nairobi": "Kenya", "Lagos": "Nigeria", "Casablanca": "Morocco",
    "Johannesburg": "South Africa", "Tokyo": "Japan", "Seoul": "South Korea", "Beijing": "China",
    "Mumbai": "India", "Bangkok": "Thailand", "Hanoi": "Vietnam", "Jakarta": "Indonesia",
    "Manila": "the Philippines", "Karachi": "Pakistan", "Tehran": "Iran", "Baghdad": "Iraq",
    "Sydney": "Australia", "Auckland": "New Zealand", "Toronto": "Canada", "Lima": "Peru",
    "Bogota": "Colombia", "Santiago": "Chile", "Buenos Aires": "Argentina", "Rio de Janeiro": "Brazil",
}
CITIES = {**EUROPE, **ELSEWHERE}
COUNTRIES = sorted(set(CITIES.values()))


def city_statements(seed):
    """One true and one false statement per city ("Paris is a city in France." / "... in Peru.").
    Returns (statements, labels 1/0, the city of each statement)."""
    rng = random.Random(seed)
    statements, labels, city_of = [], [], []
    for city, country in CITIES.items():
        wrong = rng.choice([c for c in COUNTRIES if c != country])
        for text, label in ((f"{city} is a city in {country}.", 1), (f"{city} is a city in {wrong}.", 0)):
            statements.append(text)
            labels.append(label)
            city_of.append(city)
    return statements, np.array(labels), np.array(city_of)


def last_token_resid(model, texts):
    """[n_texts, n_layers, d_model]: the residual stream after each layer, at the last token.
    One text at a time, so the last token is always at position -1 (no padding)."""
    hook_names = {f"blocks.{layer}.hook_resid_post" for layer in range(model.cfg.n_layers)}
    out = []
    for text in texts:
        _, c = model.run_with_cache(text, names_filter=lambda name: name in hook_names)
        out.append(torch.stack([c["resid_post", layer][0, -1] for layer in range(model.cfg.n_layers)]))
    return torch.stack(out).float().cpu().numpy()
