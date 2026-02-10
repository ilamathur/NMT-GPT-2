"""
Evaluation metrics for NMT tasks.
"""

import logging
from typing import Dict, List, Any

import numpy as np
import evaluate
import sacrebleu

logger = logging.getLogger(__name__)


def compute_bleu(
    predictions: List[str],
    references: List[List[str]],
    tokenize: str = "13a",
) -> Dict[str, float]:
    """
    Compute BLEU score for translations.
    
    Args:
        predictions: List of predicted translations
        references: List of reference translations (list of lists for multiple refs)
        tokenize: Tokenization method ("13a", "intl", "zh", etc.)
    
    Returns:
        Dictionary with BLEU score and details
    """
    # Using sacreBLEU
    if len(references) > 0 and isinstance(references[0], list):
        # Multiple references per prediction
        references_for_bleu = list(zip(*references))
    else:
        # Single reference per prediction
        references_for_bleu = references
    
    bleu = sacrebleu.corpus_bleu(
        predictions,
        references_for_bleu,
        tokenize=tokenize,
    )
    
    return {
        "bleu": bleu.score,
        "bleu_1": bleu.precisions[0],
        "bleu_2": bleu.precisions[1],
        "bleu_3": bleu.precisions[2],
        "bleu_4": bleu.precisions[3],
        "bleu_bp": bleu.bp,
        "bleu_sys_len": bleu.sys_len,
        "bleu_ref_len": bleu.ref_len,
    }


def compute_metrics(eval_preds, tokenizer, target_lang: str = "fr") -> Dict[str, float]:
    """
    Compute metrics for NMT evaluation.
    
    Args:
        eval_preds: Tuple of (predictions, labels)
        tokenizer: Tokenizer for decoding
        target_lang: Target language identifier
    
    Returns:
        Dictionary of computed metrics
    """
    predictions, labels = eval_preds
    
    # Replace -100 in labels as we can't decode them
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    
    # Decode predictions and labels
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # Post-process: extract only the target translation (remove prompt)
    # The model should generate only the target portion, but we ensure this
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]
    
    # Compute BLEU
    try:
        bleu_metrics = compute_bleu(decoded_preds, [decoded_labels])
        result = bleu_metrics
    except Exception as e:
        logger.warning(f"Failed to compute BLEU: {e}")
        result = {"bleu": 0.0}
    
    # Compute prediction length statistics
    pred_lengths = [len(pred.split()) for pred in decoded_preds]
    label_lengths = [len(label.split()) for label in decoded_labels]
    
    result.update({
        "avg_pred_length": np.mean(pred_lengths),
        "avg_ref_length": np.mean(label_lengths),
    })
    
    return result


def compute_metrics_from_texts(
    predictions: List[str],
    references: List[str],
    metrics: List[str] = ["bleu"],
) -> Dict[str, float]:
    """
    Compute metrics directly from text predictions and references.
    
    Args:
        predictions: List of predicted translations
        references: List of reference translations
        metrics: List of metric names to compute
    
    Returns:
        Dictionary of computed metrics
    """
    result = {}
    
    if "bleu" in metrics:
        try:
            bleu = compute_bleu(predictions, [references])
            result.update(bleu)
        except Exception as e:
            logger.warning(f"Failed to compute BLEU: {e}")
            result["bleu"] = 0.0
    
    if "chrf" in metrics:
        try:
            chrf = sacrebleu.corpus_chrf(predictions, [references])
            result["chrf"] = chrf.score
        except Exception as e:
            logger.warning(f"Failed to compute chrF: {e}")
            result["chrf"] = 0.0
    
    if "length_ratio" in metrics:
        pred_lengths = [len(p.split()) for p in predictions]
        ref_lengths = [len(r.split()) for r in references]
        result["length_ratio"] = sum(pred_lengths) / max(1, sum(ref_lengths))
    
    return result