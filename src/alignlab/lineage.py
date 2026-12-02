from collections import Counter, defaultdict, deque

METHODS = {"base", "sft", "dpo", "grpo"}

STATUS_COLORS = {
    "pinned": "#94A3B8",
    "verified": "#22C55E",
    "runtime_validated": "#2DD4BF",
    "training": "#F59E0B",
    "planned": "#64748B",
    "failed": "#EF4444",
}


def validate_lineage(models):
    """Validate model identities and ancestry."""
    if not isinstance(models, dict) or not models:
        raise ValueError("Empty model registry")

    for model_id, model in models.items():
        method = model.get("method")
        parent = model.get("parent")

        if method not in METHODS:
            raise ValueError(f"Unknown model method: {model_id}")

        if method == "base" and parent is not None:
            raise ValueError("Base model cannot have a parent")

        if method != "base" and parent is None:
            raise ValueError(f"Missing parent: {model_id}")

        if parent is not None and parent not in models:
            raise ValueError(f"Unknown parent: {parent}")

        if parent == model_id:
            raise ValueError(f"Self-referencing model: {model_id}")

    for model_id in models:
        ancestors(models, model_id)

    return True


def ancestors(models, model_id):
    """Return ordered ancestry including the selected model."""
    lineage = []
    visited = set()

    current = model_id

    while current is not None:
        if current not in models:
            raise ValueError(f"Unknown model: {current}")

        if current in visited:
            raise ValueError("Model lineage contains a cycle")

        visited.add(current)
        lineage.append(current)

        current = models[current].get("parent")

    return list(reversed(lineage))


def children_map(models):
    """Build a parent-to-children mapping."""
    children = defaultdict(list)

    for model_id, model in models.items():
        parent = model.get("parent")

        if parent is not None:
            children[parent].append(model_id)

    return {parent: sorted(items) for parent, items in children.items()}


def descendants(models, model_id):
    """Return all descendants of a selected model."""
    if model_id not in models:
        raise ValueError(f"Unknown model: {model_id}")

    validate_lineage(models)

    children = children_map(models)

    queue = deque(children.get(model_id, []))
    visited = set()
    result = []

    while queue:
        current = queue.popleft()

        if current in visited:
            continue

        visited.add(current)
        result.append(current)

        queue.extend(children.get(current, []))

    return result


def model_depth(models, model_id):
    """Calculate distance from the root model."""
    return len(ancestors(models, model_id)) - 1


def build_graph(models):
    """Build deterministic graph nodes and edges."""
    validate_lineage(models)

    levels = defaultdict(list)

    for model_id in sorted(models):
        depth = model_depth(models, model_id)
        levels[depth].append(model_id)

    nodes = []

    for depth, model_ids in sorted(levels.items()):
        count = len(model_ids)

        for position, model_id in enumerate(model_ids):
            model = models[model_id]

            nodes.append(
                {
                    "id": model_id,
                    "method": model["method"],
                    "status": model.get("status", "unknown"),
                    "parent": model.get("parent"),
                    "depth": depth,
                    "x": position - (count - 1) / 2,
                    "y": -depth,
                    "training_examples": model.get("training_examples"),
                    "color": STATUS_COLORS.get(
                        model.get("status"),
                        "#64748B",
                    ),
                }
            )

    edges = [
        {
            "source": model["parent"],
            "target": model_id,
        }
        for model_id, model in sorted(models.items())
        if model.get("parent") is not None
    ]

    return {
        "nodes": nodes,
        "edges": edges,
        "maximum_depth": max(levels),
        "passed": True,
    }


def filter_models(models, methods=None, statuses=None):
    """Filter models while retaining their ancestors."""
    validate_lineage(models)

    selected = set()

    for model_id, model in models.items():
        if methods is not None:
            if model["method"] not in methods:
                continue

        if statuses is not None:
            if model.get("status") not in statuses:
                continue

        selected.update(ancestors(models, model_id))

    return {model_id: models[model_id] for model_id in sorted(selected)}


def summarize_registry(models):
    """Generate registry-level lineage statistics."""
    validate_lineage(models)

    methods = Counter(model["method"] for model in models.values())

    statuses = Counter(model.get("status", "unknown") for model in models.values())

    children = children_map(models)

    return {
        "total_models": len(models),
        "methods": dict(sorted(methods.items())),
        "statuses": dict(sorted(statuses.items())),
        "roots": sorted(
            model_id for model_id, model in models.items() if model.get("parent") is None
        ),
        "leaf_models": sorted(model_id for model_id in models if not children.get(model_id)),
        "maximum_depth": max(model_depth(models, model_id) for model_id in models),
        "passed": True,
    }


def inspect_model(models, model_id):
    """Return ancestry, descendants, and artifact metadata."""
    validate_lineage(models)

    if model_id not in models:
        raise ValueError(f"Unknown model: {model_id}")

    model = models[model_id]

    return {
        "model_id": model_id,
        "method": model["method"],
        "status": model.get("status"),
        "parent": model.get("parent"),
        "ancestors": ancestors(models, model_id)[:-1],
        "children": children_map(models).get(model_id, []),
        "descendants": descendants(models, model_id),
        "depth": model_depth(models, model_id),
        "repository": model.get("repository"),
        "revision": model.get("revision"),
        "experiment_id": model.get("experiment_id"),
        "adapter_fingerprint": model.get("adapter_fingerprint"),
        "manifest_fingerprint": model.get("manifest_fingerprint"),
        "training_examples": model.get("training_examples"),
        "validation_examples": model.get("validation_examples"),
        "distribution_verified": model.get(
            "distribution_verified",
            False,
        ),
        "kaggle_dataset": model.get("kaggle_dataset"),
        "metadata": model,
    }
