"""Run raw-source ingestion, temporal retrieval, and SELR inference."""

import argparse
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from src.encoder.graph_encoder import GraphQuestionEncoder
from src.encoder.node_embeddings import build_encoder_vocabulary
from src.evaluation.checkpoint_explanation_metrics import parse_generated_path
from src.evaluation.evaluate_explanations import evaluate_explanations
from src.evaluation.explanation_benchmark import load_explanation_graph
from src.evaluation.explanation_comparison import _load_selected_checkpoint, _read_yaml_mapping
from src.graph.graph_builder import build_temporal_graph
from src.graph.graph_utils import canonical_id
from src.graph.temporal_graph import TemporalGraph
from src.ingestion.artifact_store import _atomic_write
from src.ingestion.ingestion_pipeline import ingest_sources
from src.llm.answer_decoder import CandidateAnswerDecoder, CandidateScores
from src.pipeline_provenance import build_answer_provenance
from src.retrieval.subgraph_retriever import retrieve_subgraph
from src.training.trainer import SELRAnswerModel
from src.utils.seed import set_seed


@dataclass
class SELRInference:
    encoder: GraphQuestionEncoder
    model: SELRAnswerModel
    retrieval_settings: Mapping[str, Any]
    max_candidates: int
    explanation_vocabulary: Mapping[str, int] | None = None
    provenance: Mapping[str, Any] | None = None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_selr_inference(
    comparison_path: Path,
    training_facts_path: Path,
    training_questions_path: Path,
    *,
    model_config_path: Path,
    retrieval_config_path: Path,
) -> SELRInference:
    """Restore the selected SELR checkpoint and its original frozen encoder."""
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    if comparison.get("status") != "complete" or comparison.get("schema_version") != 1:
        raise ValueError("expected a completed scored SELR checkpoint comparison")
    hashes = {"facts": _sha256(training_facts_path), "train": _sha256(training_questions_path)}
    if any(comparison["input_sha256"].get(key) != value for key, value in hashes.items()):
        raise ValueError("encoder training inputs must match the checkpoint comparison")
    checkpoint = Path(comparison["explanation_checkpoint"])
    checkpoint_hash = _sha256(checkpoint)
    if checkpoint_hash != comparison["checkpoint_sha256"]["answer_plus_explanation"]:
        raise ValueError("SELR checkpoint checksum mismatch")
    vocabulary_path = comparison_path.parent / comparison["artifacts"]["explanation_vocabulary"]
    vocabulary = json.loads(vocabulary_path.read_text(encoding="utf-8"))
    config = comparison["training"]["config"]
    seed = comparison["seed"]
    set_seed(seed, deterministic=config["deterministic"], num_threads=config["num_threads"])
    model_config = _read_yaml_mapping(model_config_path, "model config")
    retrieval_config = _read_yaml_mapping(retrieval_config_path, "retrieval config")
    if retrieval_config.get("retrieval_mode", "constrained") != "constrained":
        raise ValueError("unlabeled inference requires constrained retrieval")

    dim = model_config["encoder"]["embedding_dim"]
    encoder_vocab = build_encoder_vocabulary(
        load_explanation_graph(training_facts_path),
        json.loads(training_questions_path.read_text(encoding="utf-8")),
    )
    encoder = GraphQuestionEncoder(
        encoder_vocab, embedding_dim=dim, dropout=float(model_config["encoder"]["dropout"]),
    ).to(config["device"]).eval()
    model = SELRAnswerModel(dim, model_config["selr"]["latent_dim"], model_config["selr"]["max_steps"])
    setup = config["explanation"]
    model.enable_explanation_decoder(
        vocab_size=setup["vocab_size"], max_decode_steps=setup["max_decode_steps"],
        pad_token_id=setup["pad_token_id"],
    )
    if (
        set(vocabulary.values()) != set(range(setup["vocab_size"]))
        or len(vocabulary) != setup["vocab_size"]
        or vocabulary.get("<bos>") != setup["start_token_id"]
        or vocabulary.get("<eos>") != setup["end_token_id"]
        or vocabulary.get("<pad>") != setup["pad_token_id"]
    ):
        raise ValueError("saved explanation vocabulary does not match the checkpoint")
    _load_selected_checkpoint(model, checkpoint, config, seed)
    model.to(config["device"]).eval()
    return SELRInference(
        encoder=encoder,
        model=model,
        retrieval_settings={
            key: retrieval_config[key]
            for key in ("strategy", "max_hops", "max_nodes", "max_edges")
            if key in retrieval_config
        },
        max_candidates=model_config["answer_head"]["max_candidates"],
        explanation_vocabulary=vocabulary,
        provenance={
            "seed": seed, "checkpoint_path": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
            "encoder_inputs_sha256": hashes, "vocabulary_sha256": _sha256(vocabulary_path),
            "vocabulary_path": str(vocabulary_path),
            "model_config_sha256": _sha256(model_config_path),
            "retrieval_config_sha256": _sha256(retrieval_config_path),
        },
    )


def _explain(
    runtime: SELRInference, states: torch.Tensor, mask: torch.Tensor,
    query: Mapping[str, Any], retrieved: Mapping[str, Any], answer_ids: list[str],
) -> dict[str, Any]:
    decoder, vocab = runtime.model.explanation_decoder, runtime.explanation_vocabulary
    if decoder is None or vocab is None:
        return {"status": "decoder_unavailable"}
    eos = vocab["<eos>"]
    token_ids = decoder.generate(states, mask, vocab["<bos>"], eos)[0, 1:].tolist()
    ended = eos in token_ids
    if ended:
        token_ids = token_ids[:token_ids.index(eos)]
    tokens = {value: key for key, value in vocab.items()}
    text = " ".join(tokens[token_id] for token_id in token_ids)
    result = {"text": text, "token_ids": token_ids}
    if not ended:
        return {**result, "status": "missing_eos"}
    path = parse_generated_path(text)
    if not path:
        return {**result, "status": "invalid_path_format"}
    endpoint = path[-1]["object_id"]
    answer_id = endpoint if endpoint in answer_ids else answer_ids[0]
    evidence_graph = build_temporal_graph(retrieved["facts"])
    metrics = evaluate_explanations(evidence_graph, [query], [{
        "qa_id": retrieved["qa_id"], "answer_id": answer_id, "supporting_path": path,
    }])["per_explanation"][0]
    return {
        **result,
        "status": "valid_generated_path" if metrics["supporting_path_valid"] else "invalid_generated_path",
        "answer_id": answer_id, "supporting_path": path, "evaluation": metrics,
    }


@torch.inference_mode()
def answer_temporal_queries(
    graph: TemporalGraph,
    queries: Sequence[Mapping[str, Any]],
    runtime: SELRInference,
    *,
    explain: bool = False,
    stage_scope: Callable[[str], AbstractContextManager[Any]] | None = None,
    use_reasoner: bool = True,
) -> list[dict[str, Any]]:
    """Retrieve and score candidates for unlabeled temporal queries."""
    if not isinstance(queries, (list, tuple)) or not queries:
        raise ValueError("queries must be a non-empty array")
    if runtime.encoder.training or runtime.model.training:
        raise ValueError("encoder and SELR model must be in evaluation mode")
    if type(runtime.max_candidates) is not int or runtime.max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    graph_id = hashlib.sha256(
        json.dumps(graph.facts, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    with torch.random.fork_rng(devices=[]):
        answer_decoder = CandidateAnswerDecoder(runtime.model.encoder_dim)
    rows = []
    seen = set()
    scope = stage_scope or nullcontext
    for query in queries:
        if not isinstance(query, Mapping):
            raise ValueError("queries must contain objects")
        qa_id = canonical_id(query.get("qa_id"), "qa_id")
        if qa_id in seen:
            raise ValueError(f"duplicate qa_id {qa_id!r}")
        seen.add(qa_id)
        with scope("retrieval"):
            retrieved = retrieve_subgraph(
                graph, query, graph_id=graph_id,
                settings=runtime.retrieval_settings, retrieval_mode="constrained",
            )
        candidates = retrieved["candidate_answer_ids"]
        explanation = {"status": "disabled" if not explain else "skipped_no_answer"}
        if not candidates or len(candidates) > runtime.max_candidates:
            prediction = {
                "qa_id": qa_id,
                "model_variant": "selr",
                "status": "retrieval_miss" if not candidates else "model_error",
                "predicted_answer_ids": [],
                "answer_scores": [],
                "failure_reason": "no_final_hop_candidates" if not candidates else "candidate_limit_exceeded",
            }
        else:
            with scope("reasoning"):
                encoded = runtime.encoder(retrieved)
                memory = torch.cat((
                    encoded.context_embedding.unsqueeze(0), encoded.node_embeddings, encoded.edge_embeddings,
                )).unsqueeze(0)
                latent_inputs = {
                    "encoder_memory": memory,
                    "encoder_memory_mask": torch.ones(memory.shape[:2], device=memory.device, dtype=torch.bool),
                }
                states, mask = (
                    runtime.model._reason(latent_inputs) if use_reasoner
                    else runtime.model._latent_inputs(latent_inputs)
                )
                logits = runtime.model.answer_head(
                    states, mask, encoded.candidate_embeddings.unsqueeze(0),
                    torch.ones((1, len(candidates)), device=memory.device, dtype=torch.bool),
                )
                prediction = answer_decoder.decode(
                    CandidateScores(encoded.candidate_ids, logits[0]), qa_id=qa_id, model_variant="selr",
                )
            if explain:
                with scope("explanation"):
                    explanation = _explain(runtime, states, mask, query, retrieved, prediction["predicted_answer_ids"])
        rows.append({
            "qa_id": qa_id,
            "query": dict(query),
            "prediction": prediction,
            "explanation": explanation,
            "retrieval": {
                "graph_id": graph_id,
                "settings": retrieved["retrieval_settings"],
                "status": retrieved["retrieval_status"],
                "candidate_answer_ids": candidates,
                "retrieved_fact_ids": [fact["fact_id"] for fact in retrieved["facts"]],
                "missing_entity_ids": retrieved["missing_entity_ids"],
                "limits_applied": retrieved["limits_applied"],
            },
        })
    return rows


def run_source_qa_pipeline(
    config_path: str | Path,
    queries: Sequence[Mapping[str, Any]],
    runtime: SELRInference,
    *,
    explain: bool = False,
) -> dict[str, Any]:
    """Ingest sources and run the same temporal graph through SELR."""
    ingestion, graph = ingest_sources(config_path)
    rows = []
    if graph is not None:
        rows = answer_temporal_queries(graph, queries, runtime, explain=explain)
    result = {
        "schema_version": 1,
        "pipeline": "task109_raw_source_to_selr",
        "status": ingestion["status"] if rows else "ingestion_incomplete",
        "explanations_enabled": explain,
        "model_provenance": runtime.provenance,
        "ingestion": ingestion,
        "queries": rows,
    }
    if rows:
        result["provenance"] = build_answer_provenance(result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run raw-source temporal QA with SELR.")
    for flag in ("ingestion-config", "questions", "comparison", "training-facts", "training-questions", "output"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_config.yaml"))
    parser.add_argument("--retrieval-config", type=Path, default=Path("configs/retrieval_config.yaml"))
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    runtime = load_selr_inference(
        args.comparison, args.training_facts, args.training_questions,
        model_config_path=args.model_config, retrieval_config_path=args.retrieval_config,
    )
    queries = json.loads(args.questions.read_text(encoding="utf-8"))
    result = run_source_qa_pipeline(args.ingestion_config, queries, runtime, explain=args.explain)
    protected = {
        path.resolve() for path in (
            args.ingestion_config, args.questions, args.comparison, args.training_facts,
            args.training_questions, args.model_config, args.retrieval_config,
            Path(runtime.provenance["checkpoint_path"]), Path(runtime.provenance["vocabulary_path"]),
            *(Path(source["path"]) for source in result["ingestion"]["sources"]),
        )
    }
    if args.output.resolve() in protected:
        parser.error("output must differ from input paths")
    _atomic_write(args.output, json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(args.output)
    return 1 if result["status"] == "ingestion_incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
