from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np

from satquery.contracts import Prediction, Sample, Task, UnsupportedTask
from satquery.text import tokenize_caption


def _get_ngrams(tokens: list[str], n: int) -> collections.Counter[tuple[str, ...]]:
    """Get n-grams from a list of tokens."""
    return collections.Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _lcs(a: list[str], b: list[str]) -> int:
    """Compute the length of the longest common subsequence."""
    if not a or not b:
        return 0
    dp = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i, j] = dp[i - 1, j - 1] + 1
            else:
                dp[i, j] = max(dp[i - 1, j], dp[i, j - 1])
    return int(dp[len(a), len(b)])


class CaptionMetrics:
    """Metrics for captioning tasks.

    Computes corpus-level BLEU-1 to BLEU-4, ROUGE-L, and CIDEr-D following
    COCO Caption evaluation semantics.
    """

    name = "caption"
    tasks = ("caption", "change_caption")

    def __init__(
        self,
        *,
        ngram: int = 4,
        use_pycocoevalcap: bool = False,
        cider_sigma: float = 6.0,
    ) -> None:
        """Initialize the CaptionMetrics.

        Args:
            ngram: Maximum n-gram order for BLEU and CIDEr.
            use_pycocoevalcap: Whether to use pycocoevalcap for METEOR.
            cider_sigma: Sigma for the CIDEr length penalty.
        """
        self.ngram = ngram
        self.use_pycocoevalcap = use_pycocoevalcap
        self.cider_sigma = cider_sigma
        self.reset()

    def reset(self) -> None:
        """Reset the accumulated statistics."""
        self._candidates: list[list[str]] = []
        self._references: list[list[list[str]]] = []

    def update(self, sample: Sample, prediction: Prediction) -> None:
        """Update metrics with a new sample and prediction.

        Args:
            sample: The ground truth sample.
            prediction: The model prediction.

        Raises:
            UnsupportedTask: If the task is not supported.
        """
        if sample.task not in self.tasks:
            raise UnsupportedTask(
                f"Task '{sample.task}' not supported by {self.name}. "
                f"Supported tasks: {self.tasks}"
            )

        cand_tokens = tokenize_caption(prediction.text)
        self._candidates.append(cand_tokens)

        ref_tokens_list = []
        for ans in sample.all_answers:
            ref_tokens_list.append(tokenize_caption(ans))
        if not ref_tokens_list:
            # Handle empty references just in case, though ideally there is at least one
            ref_tokens_list.append([])
            
        self._references.append(ref_tokens_list)

    def compute(self) -> dict[str, float]:
        """Compute the final metrics.

        Returns:
            Dictionary containing computed metric values.
        """
        if not self._candidates:
            return {f"bleu_{i}": 0.0 for i in range(1, self.ngram + 1)} | {
                "rouge_l": 0.0,
                "cider_d": 0.0,
            }

        metrics = {}
        metrics.update(self._compute_bleu())
        metrics["rouge_l"] = self._compute_rouge_l()
        metrics["cider_d"] = self._compute_cider_d()

        if self.use_pycocoevalcap:
            meteor_score = self._compute_meteor()
            if meteor_score is not None:
                metrics["meteor"] = meteor_score

        return metrics

    def describe(self) -> dict[str, Any]:
        """Describe the metric configuration."""
        return {
            "name": self.name,
            "tasks": self.tasks,
            "ngram": self.ngram,
            "cider_sigma": self.cider_sigma,
        }

    def _compute_bleu(self) -> dict[str, float]:
        """Compute corpus-level BLEU-1 to BLEU-N."""
        c = 0
        r = 0

        clipped_counts = [0] * self.ngram
        total_counts = [0] * self.ngram

        for cand, refs in zip(self._candidates, self._references):
            cand_len = len(cand)
            c += cand_len

            # Closest reference length
            if not refs:
                continue
            ref_lens = [len(ref) for ref in refs]
            closest_ref_len = min(ref_lens, key=lambda x: (abs(x - cand_len), x))
            r += closest_ref_len

            for n in range(1, self.ngram + 1):
                cand_ngrams = _get_ngrams(cand, n)
                if not cand_ngrams:
                    continue

                total_counts[n - 1] += sum(cand_ngrams.values())

                max_ref_counts: collections.Counter[tuple[str, ...]] = collections.Counter()
                for ref in refs:
                    ref_ngrams = _get_ngrams(ref, n)
                    for ngram_tup, count in ref_ngrams.items():
                        max_ref_counts[ngram_tup] = max(max_ref_counts[ngram_tup], count)

                clipped_count = 0
                for ngram_tup, count in cand_ngrams.items():
                    clipped_count += min(count, max_ref_counts[ngram_tup])

                clipped_counts[n - 1] += clipped_count

        if c == 0:
            return {f"bleu_{i}": 0.0 for i in range(1, self.ngram + 1)}

        bp = math.exp(1 - r / c) if c < r else 1.0

        bleu_scores = {}
        log_precisions = []

        for n in range(1, self.ngram + 1):
            if total_counts[n - 1] == 0 or clipped_counts[n - 1] == 0:
                bleu_scores[f"bleu_{n}"] = 0.0
                log_precisions.append(-float("inf"))
            else:
                p = clipped_counts[n - 1] / total_counts[n - 1]
                log_precisions.append(math.log(p))
                
                # Compute BLEU-n
                # Need to check if there are zero precisions up to n
                valid = True
                for p_val in log_precisions[:n]:
                    if p_val == -float("inf"):
                        valid = False
                        break
                
                if valid:
                    bleu_n = bp * math.exp(sum(log_precisions[:n]) / n)
                else:
                    bleu_n = 0.0
                bleu_scores[f"bleu_{n}"] = bleu_n

        return bleu_scores

    def _compute_rouge_l(self) -> float:
        """Compute ROUGE-L over the corpus."""
        beta = 1.2
        beta_sq = beta ** 2
        total_score = 0.0
        num_samples = len(self._candidates)

        for cand, refs in zip(self._candidates, self._references):
            max_f = 0.0
            cand_len = len(cand)

            if cand_len == 0:
                continue

            for ref in refs:
                ref_len = len(ref)
                if ref_len == 0:
                    continue

                lcs_len = _lcs(cand, ref)
                r_val = lcs_len / ref_len
                p_val = lcs_len / cand_len

                if r_val > 0 and p_val > 0:
                    f_val = (1 + beta_sq) * r_val * p_val / (r_val + beta_sq * p_val)
                    if f_val > max_f:
                        max_f = f_val

            total_score += max_f

        return total_score / num_samples if num_samples > 0 else 0.0

    def _compute_cider_d(self) -> float:
        """Compute CIDEr-D over the corpus."""
        num_samples = len(self._candidates)
        if num_samples == 0:
            return 0.0

        # Compute Document Frequency for references
        df_counts: list[collections.Counter[tuple[str, ...]]] = [
            collections.Counter() for _ in range(self.ngram)
        ]

        for refs in self._references:
            for n in range(1, self.ngram + 1):
                # Unique n-grams in the sample's references
                unique_ngrams = set()
                for ref in refs:
                    unique_ngrams.update(_get_ngrams(ref, n).keys())
                for ngram_tup in unique_ngrams:
                    df_counts[n - 1][ngram_tup] += 1

        score_per_n = [0.0] * self.ngram

        for n in range(1, self.ngram + 1):
            scores = []
            for cand, refs in zip(self._candidates, self._references):
                cand_ngrams = _get_ngrams(cand, n)
                
                # TF for candidate
                cand_len_n = len(cand) - n + 1
                if cand_len_n <= 0 or not refs:
                    scores.append(0.0)
                    continue

                # To match CIDEr-D clipping: clip cand n-grams to max in refs?
                # Actually, CIDEr-D says: TF = clipped count / total count of n-grams in a sentence?
                # Wait, the spec says: TF = clipped count / total count of n-grams in a sentence
                # Let's get max counts in references
                
                max_ref_counts: collections.Counter[tuple[str, ...]] = collections.Counter()
                for ref in refs:
                    for ngram_tup, count in _get_ngrams(ref, n).items():
                        max_ref_counts[ngram_tup] = max(max_ref_counts[ngram_tup], count)

                cand_tf_idf = {}
                cand_norm = 0.0
                for ngram_tup, count in cand_ngrams.items():
                    clipped_count = min(count, max_ref_counts[ngram_tup])
                    # IDF = log(N/df)
                    # wait, CIDEr-D uses N = number of samples (images/documents) in corpus
                    df = df_counts[n - 1].get(ngram_tup, 0)
                    idf = math.log(num_samples / df) if df > 0 else 0.0
                    tf = clipped_count / cand_len_n
                    val = tf * idf
                    cand_tf_idf[ngram_tup] = val
                    cand_norm += val ** 2
                
                cand_norm = math.sqrt(cand_norm)

                sample_scores = []
                for ref in refs:
                    ref_ngrams = _get_ngrams(ref, n)
                    ref_len_n = len(ref) - n + 1
                    if ref_len_n <= 0:
                        continue

                    ref_tf_idf = {}
                    ref_norm = 0.0
                    for ngram_tup, count in ref_ngrams.items():
                        df = df_counts[n - 1].get(ngram_tup, 0)
                        idf = math.log(num_samples / df) if df > 0 else 0.0
                        tf = count / ref_len_n
                        val = tf * idf
                        ref_tf_idf[ngram_tup] = val
                        ref_norm += val ** 2
                    
                    ref_norm = math.sqrt(ref_norm)
                    
                    if cand_norm == 0 or ref_norm == 0:
                        sim = 0.0
                    else:
                        sim = sum(
                            cand_tf_idf.get(k, 0.0) * ref_tf_idf.get(k, 0.0)
                            for k in cand_tf_idf.keys()
                        ) / (cand_norm * ref_norm)

                    # Length Gaussian penalty
                    len_diff = len(cand) - len(ref)
                    penalty = math.exp(-(len_diff ** 2) / (2 * self.cider_sigma ** 2))
                    
                    sample_scores.append(sim * penalty)
                
                if sample_scores:
                    scores.append(sum(sample_scores) / len(sample_scores))
                else:
                    scores.append(0.0)
            
            if scores:
                score_per_n[n - 1] = sum(scores) / len(scores) * 10.0

        return sum(score_per_n) / self.ngram

    def _compute_meteor(self) -> float | None:
        """Compute METEOR score if pycocoevalcap is available."""
        try:
            from pycocoevalcap.meteor.meteor import Meteor
        except ImportError:
            return None

        # Convert back to strings for pycocoevalcap
        meteor = Meteor()
        
        # pycocoevalcap expects dicts mapping image_id to list of strings
        res = {i: [" ".join(cand)] for i, cand in enumerate(self._candidates)}
        gts = {i: [" ".join(ref) for ref in refs] for i, refs in enumerate(self._references)}
        
        try:
            score, _ = meteor.compute_score(gts, res)
            return float(score)
        except Exception:
            return None
