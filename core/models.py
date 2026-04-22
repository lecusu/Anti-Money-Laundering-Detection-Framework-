"""
Guardian-Sleuth: updated AML model stack.

Key changes from the original prototype:
  - transaction-only temporal branch with attention pooling
  - directed, relation-aware graph encoder
  - hypergraph branch fed by AML topologies instead of clique-only structure
  - macro context moved into the static feature vector
  - local explanation support for analyst-facing flags
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from core.data_manager import _STAT_FEATURE_NAMES
from core.topology import is_internal_account

try:
    import shap  # type: ignore

    HAS_SHAP = True
except Exception:
    shap = None
    HAS_SHAP = False

logger = logging.getLogger(__name__)


HIDDEN_DIM = 64
N_HEADS = 4
N_TRANSFORMER_LAYERS = 2
BILSTM_LAYERS = 1
DROPOUT = 0.1
MASK_RATE = 0.2
MARGIN = 1.0
LR = 0.1
EPOCHS = 100
D_INPUT = 13
D_STAT = len(_STAT_FEATURE_NAMES)
ARCHITECTURE_VERSION = 2


class MacroFusedTransformerBiLSTM(nn.Module):
    """
    Transaction-sequence encoder.

    The name is kept for compatibility with the rest of the codebase, but the
    macro inputs now live in the static feature vector instead of being repeated
    on every timestep.
    """

    def __init__(
        self,
        d_input: int = D_INPUT,
        d_model: int = HIDDEN_DIM,
        n_heads: int = N_HEADS,
        n_layers: int = N_TRANSFORMER_LAYERS,
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.input_proj = nn.Linear(d_input, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.bilstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=BILSTM_LAYERS,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if BILSTM_LAYERS > 1 else 0.0,
        )
        self.attn_pool = nn.Linear(d_model, 1, bias=False)
        self.out_dim = d_model

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        x, _ = self.bilstm(x)

        attn_logits = self.attn_pool(x).squeeze(-1)
        if mask is not None:
            attn_logits = attn_logits.masked_fill(mask, float("-inf"))
            all_padding = mask.all(dim=1)
            if all_padding.any():
                attn_logits = attn_logits.clone()
                attn_logits[all_padding] = 0.0

        attn_weights = torch.softmax(attn_logits, dim=1)
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask, 0.0)
            denom = attn_weights.sum(dim=1, keepdim=True).clamp(min=1e-6)
            attn_weights = attn_weights / denom
        return torch.sum(x * attn_weights.unsqueeze(-1), dim=1)


class GCNEncoder(nn.Module):
    """
    Directed, relation-aware graph encoder.

    Separate message-passing channels preserve:
      - incoming vs outgoing flows
      - internal vs external counterparties
    """

    RELATIONS = (
        "in_internal",
        "out_internal",
        "in_external",
        "out_external",
    )

    def __init__(self, d_in: int = D_STAT, d_out: int = HIDDEN_DIM):
        super().__init__()
        d_mid = max(d_in, d_out)
        self.self_1 = nn.Linear(d_in, d_mid, bias=False)
        self.rel_1 = nn.ModuleDict({
            relation: nn.Linear(d_in, d_mid, bias=False)
            for relation in self.RELATIONS
        })
        self.self_2 = nn.Linear(d_mid, d_out, bias=False)
        self.rel_2 = nn.ModuleDict({
            relation: nn.Linear(d_mid, d_out, bias=False)
            for relation in self.RELATIONS
        })
        self.bn1 = nn.BatchNorm1d(d_mid)
        self.bn2 = nn.BatchNorm1d(d_out)

    @staticmethod
    def _row_normalise(adjacency: torch.Tensor) -> torch.Tensor:
        degree = adjacency.sum(dim=1, keepdim=True).clamp(min=1.0)
        return adjacency / degree

    def _apply_layer(
        self,
        x: torch.Tensor,
        adjacency: dict[str, torch.Tensor],
        self_layer: nn.Linear,
        relation_layers: nn.ModuleDict,
        batch_norm: nn.BatchNorm1d,
    ) -> torch.Tensor:
        hidden = self_layer(x)
        for relation, layer in relation_layers.items():
            hidden = hidden + layer(self._row_normalise(adjacency[relation]) @ x)
        return F.relu(batch_norm(hidden))

    def forward(self, x: torch.Tensor, adjacency: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = self._apply_layer(x, adjacency, self.self_1, self.rel_1, self.bn1)
        return self._apply_layer(hidden, adjacency, self.self_2, self.rel_2, self.bn2)


class HGNNEncoder(nn.Module):
    """Two-layer hypergraph encoder over mined AML topologies."""

    def __init__(self, d_in: int = D_STAT + 1, d_out: int = HIDDEN_DIM):
        super().__init__()
        d_mid = max(d_in, d_out)
        self.W1 = nn.Linear(d_in, d_mid, bias=False)
        self.W2 = nn.Linear(d_mid, d_out, bias=False)
        self.bn1 = nn.BatchNorm1d(d_mid)
        self.bn2 = nn.BatchNorm1d(d_out)

    @staticmethod
    def _build_theta(H: torch.Tensor) -> torch.Tensor:
        D_e = H.sum(dim=0).clamp(min=1)
        D_v = H.sum(dim=1).clamp(min=1)
        D_v_inv_sqrt = D_v.pow(-0.5)
        HW = H / D_e.unsqueeze(0)
        return torch.diag(D_v_inv_sqrt) @ HW @ H.T @ torch.diag(D_v_inv_sqrt)

    def forward(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        if H.shape[1] == 0:
            return torch.zeros(x.shape[0], self.W2.out_features, device=x.device)
        theta = self._build_theta(H)
        hidden = F.relu(self.bn1(self.W1(theta @ x)))
        return F.relu(self.bn2(self.W2(theta @ hidden)))


def adaptive_mask(
    x: torch.Tensor,
    tx_counts: torch.Tensor,
    mu: float = MASK_RATE,
) -> torch.Tensor:
    T_max = tx_counts.max().clamp(min=1).float()
    p_mask = mu * (1.0 - tx_counts.float() / T_max)
    mask = torch.bernoulli(p_mask.unsqueeze(1).expand_as(x))
    return x * (1.0 - mask)


def contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    margin: float = MARGIN,
) -> torch.Tensor:
    z1n = F.normalize(z1, dim=-1)
    z2n = F.normalize(z2, dim=-1)

    pos_sim = (z1n * z2n).sum(dim=-1)
    pos_loss = (1.0 - pos_sim).mean()

    sim_matrix = z1n @ z1n.T
    N = z1n.size(0)
    mask = ~torch.eye(N, dtype=torch.bool, device=z1.device)
    if N <= 1:
        neg_loss = torch.tensor(0.0, device=z1.device)
    else:
        neg_sim = sim_matrix[mask].view(N, N - 1)
        neg_loss = F.relu(neg_sim - margin).mean()
    return pos_loss + neg_loss


class FLHR_MCL(nn.Module):
    """Graph + hypergraph contrastive module."""

    def __init__(
        self,
        d_stat: int = D_STAT,
        d_model: int = HIDDEN_DIM,
        mu: float = MASK_RATE,
        margin: float = MARGIN,
    ):
        super().__init__()
        self.gcn = GCNEncoder(d_in=d_stat, d_out=d_model)
        self.hgnn = HGNNEncoder(d_in=d_stat + 1, d_out=d_model)
        self.mu = mu
        self.margin = margin

    def forward(
        self,
        x_stat: torch.Tensor,
        adjacency: dict[str, torch.Tensor],
        H: torch.Tensor,
        tx_counts: torch.Tensor,
        hyperedge_sizes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_masked_gcn = adaptive_mask(x_stat, tx_counts, self.mu)
        x_masked_hgnn = adaptive_mask(x_stat, tx_counts, self.mu)

        x_hgnn = torch.cat([x_stat, hyperedge_sizes.unsqueeze(1)], dim=1)
        x_masked_hgnn = torch.cat([x_masked_hgnn, hyperedge_sizes.unsqueeze(1)], dim=1)

        z_gcn = self.gcn(x_stat, adjacency)
        z_gcn_m = self.gcn(x_masked_gcn, adjacency)
        z_hgnn = self.hgnn(x_hgnn, H)
        z_hgnn_m = self.hgnn(x_masked_hgnn, H)

        loss = (
            contrastive_loss(z_gcn, z_gcn_m, self.margin)
            + contrastive_loss(z_hgnn, z_hgnn_m, self.margin)
            + contrastive_loss(z_gcn, z_hgnn, self.margin)
        )
        embeddings = torch.cat([z_gcn, z_hgnn], dim=1)
        return embeddings, loss


class AMLPipeline:
    """End-to-end training, scoring, and explanation pipeline."""

    def __init__(
        self,
        device: str = "cpu",
        hidden_dim: int = HIDDEN_DIM,
        epochs: int = EPOCHS,
        lr: float = LR,
    ):
        self.device = torch.device(device)
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.scaler = StandardScaler()
        self.lgbm_model: HistGradientBoostingClassifier | None = None
        self.flhr_mcl: FLHR_MCL | None = None
        self.temporal_branch: MacroFusedTransformerBiLSTM | None = None
        self._test_metrics: dict[str, Any] = {}
        self._shap_explainer = None
        self.stat_feature_names = list(_STAT_FEATURE_NAMES)

    @staticmethod
    def _members(hyperedge: Any) -> list[str]:
        if isinstance(hyperedge, dict):
            return list(hyperedge.get("members", []))
        return list(hyperedge)

    @staticmethod
    def build_temporal_mask(tx_counts: torch.Tensor, seq_len: int) -> torch.Tensor:
        counts = tx_counts.long().clamp(min=0, max=seq_len)
        positions = torch.arange(seq_len, device=tx_counts.device).unsqueeze(0)
        valid_start = seq_len - counts.unsqueeze(1)
        return positions < valid_start

    @staticmethod
    def build_adjacency(
        account_ids: list[str],
        tx_df: "pd.DataFrame",
    ) -> dict[str, torch.Tensor]:
        index = {account_id: i for i, account_id in enumerate(account_ids)}
        N = len(account_ids)
        adjacency = {
            relation: torch.zeros(N, N, dtype=torch.float32)
            for relation in GCNEncoder.RELATIONS
        }

        for _, row in tx_df.iterrows():
            source = index.get(row["account_from"])
            target = index.get(row["account_to"])
            if source is None or target is None:
                continue

            amount = float(row.get("amount", 0.0) or 0.0)
            weight = max(np.log1p(max(amount, 0.0)), 1.0)

            source_internal = is_internal_account(row["account_from"])
            target_internal = is_internal_account(row["account_to"])
            out_relation = "out_internal" if target_internal else "out_external"
            in_relation = "in_internal" if source_internal else "in_external"

            adjacency[out_relation][source, target] += weight
            adjacency[in_relation][target, source] += weight

        return adjacency

    @classmethod
    def build_incidence(
        cls,
        account_ids: list[str],
        hyperedges: list[Any],
    ) -> torch.Tensor:
        index = {account_id: i for i, account_id in enumerate(account_ids)}
        N = len(account_ids)
        E = len(hyperedges)
        if E == 0:
            return torch.zeros(N, 0, dtype=torch.float32)

        H = torch.zeros(N, E, dtype=torch.float32)
        for edge_idx, hyperedge in enumerate(hyperedges):
            for node in cls._members(hyperedge):
                node_idx = index.get(node)
                if node_idx is not None:
                    H[node_idx, edge_idx] = 1.0
        return H

    @classmethod
    def node_hyperedge_sizes(
        cls,
        account_ids: list[str],
        hyperedges: list[Any],
    ) -> torch.Tensor:
        index = {account_id: i for i, account_id in enumerate(account_ids)}
        sizes = torch.zeros(len(account_ids), dtype=torch.float32)
        counts = torch.zeros(len(account_ids), dtype=torch.float32)
        for hyperedge in hyperedges:
            members = cls._members(hyperedge)
            edge_size = len(members)
            for node in members:
                node_idx = index.get(node)
                if node_idx is not None:
                    sizes[node_idx] += edge_size
                    counts[node_idx] += 1
        counts = counts.clamp(min=1)
        return sizes / counts

    def _get_embeddings(
        self,
        X_stat: torch.Tensor,
        X_temp: torch.Tensor,
        mask: torch.Tensor,
        adjacency: dict[str, torch.Tensor],
        H: torch.Tensor,
        tx_t: torch.Tensor,
        hyperedge_sizes: torch.Tensor,
    ) -> np.ndarray:
        self.temporal_branch.eval()  # type: ignore[union-attr]
        self.flhr_mcl.eval()  # type: ignore[union-attr]
        with torch.no_grad():
            z_temp = self.temporal_branch(X_temp, mask=mask).detach().cpu().numpy()
            z_graph, _ = self.flhr_mcl(X_stat, adjacency, H, tx_t, hyperedge_sizes)
            z_graph = z_graph.detach().cpu().numpy()
        return np.hstack([z_temp, z_graph])

    def _prepare_classifier_inputs(
        self,
        account_ids: list[str],
        stat_matrix: np.ndarray,
        temporal_seqs: np.ndarray,
        tx_counts: np.ndarray,
        tx_df: "pd.DataFrame",
        hyperedges: list[Any],
    ) -> tuple[np.ndarray, np.ndarray]:
        adjacency = {
            name: matrix.to(self.device)
            for name, matrix in self.build_adjacency(account_ids, tx_df).items()
        }
        H = self.build_incidence(account_ids, hyperedges).to(self.device)
        sizes = self.node_hyperedge_sizes(account_ids, hyperedges).to(self.device)
        tx_t = torch.tensor(tx_counts, dtype=torch.float32, device=self.device)
        X_s = torch.tensor(stat_matrix, dtype=torch.float32, device=self.device)
        X_t = torch.tensor(temporal_seqs, dtype=torch.float32, device=self.device)
        mask = self.build_temporal_mask(tx_t, X_t.shape[1])

        embeddings = self._get_embeddings(X_s, X_t, mask, adjacency, H, tx_t, sizes)
        X_raw = np.hstack([stat_matrix, embeddings])
        X_scaled = self.scaler.transform(X_raw)
        return X_raw, X_scaled

    def fit(
        self,
        account_ids: list[str],
        stat_matrix: np.ndarray,
        temporal_seqs: np.ndarray,
        tx_counts: np.ndarray,
        tx_df: "pd.DataFrame",
        hyperedges: list[Any],
        labels: np.ndarray,
    ) -> dict[str, Any]:
        N = len(account_ids)
        logger.info("Training updated AML pipeline on %d accounts, %d hyperedges", N, len(hyperedges))

        adjacency = {
            name: matrix.to(self.device)
            for name, matrix in self.build_adjacency(account_ids, tx_df).items()
        }
        H = self.build_incidence(account_ids, hyperedges).to(self.device)
        sizes = self.node_hyperedge_sizes(account_ids, hyperedges).to(self.device)
        tx_t = torch.tensor(tx_counts, dtype=torch.float32, device=self.device)
        X_stat = torch.tensor(stat_matrix, dtype=torch.float32, device=self.device)
        X_temp = torch.tensor(temporal_seqs, dtype=torch.float32, device=self.device)
        mask = self.build_temporal_mask(tx_t, X_temp.shape[1])

        self.temporal_branch = MacroFusedTransformerBiLSTM(
            d_input=X_temp.shape[-1],
            d_model=self.hidden_dim,
        ).to(self.device)
        self.flhr_mcl = FLHR_MCL(
            d_stat=stat_matrix.shape[1],
            d_model=self.hidden_dim,
        ).to(self.device)

        params = list(self.temporal_branch.parameters()) + list(self.flhr_mcl.parameters())
        optimizer = torch.optim.Adam(params, lr=self.lr)

        self.temporal_branch.train()
        self.flhr_mcl.train()
        losses: list[float] = []

        for epoch in range(self.epochs):
            optimizer.zero_grad()
            z_temp = self.temporal_branch(X_temp, mask=mask)
            graph_embeddings, graph_loss = self.flhr_mcl(X_stat, adjacency, H, tx_t, sizes)
            temp_loss = contrastive_loss(z_temp, graph_embeddings[:, : self.hidden_dim])
            loss = graph_loss + temp_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.item()))
            if (epoch + 1) % 20 == 0:
                logger.info("Epoch %d/%d loss=%.4f", epoch + 1, self.epochs, loss.item())

        embeddings = self._get_embeddings(X_stat, X_temp, mask, adjacency, H, tx_t, sizes)
        X_final = np.hstack([stat_matrix, embeddings])
        X_scaled = self.scaler.fit_transform(X_final)

        self.lgbm_model = HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.03,
            max_depth=6,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.1,
            class_weight="balanced",
            random_state=42,
        )

        try:
            X_train80, X_test20, y_train80, y_test20 = train_test_split(
                X_scaled, labels, test_size=0.2, random_state=42, stratify=labels
            )
        except ValueError:
            X_train80, X_test20, y_train80, y_test20 = train_test_split(
                X_scaled, labels, test_size=0.2, random_state=42
            )

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_scores: list[float] = []
        for fold, (tr_idx, val_idx) in enumerate(skf.split(X_train80, y_train80)):
            self.lgbm_model.fit(X_train80[tr_idx], y_train80[tr_idx])
            preds = self.lgbm_model.predict_proba(X_train80[val_idx])[:, 1]
            f1 = f1_score(y_train80[val_idx], preds >= 0.5, zero_division=0)
            fold_scores.append(float(f1))
            logger.info("Fold %d F1=%.4f", fold + 1, f1)

        avg_cv_f1 = float(np.mean(fold_scores)) if fold_scores else 0.0
        self.lgbm_model.fit(X_train80, y_train80)
        test_probs = self.lgbm_model.predict_proba(X_test20)[:, 1]
        test_binary = test_probs >= 0.5
        try:
            test_auc = float(roc_auc_score(y_test20, test_probs))
        except ValueError:
            test_auc = 0.0

        self._test_metrics = {
            "train_cv_f1": avg_cv_f1,
            "test_f1": float(f1_score(y_test20, test_binary, zero_division=0)),
            "test_accuracy": float(accuracy_score(y_test20, test_binary)),
            "test_auc": test_auc,
            "test_precision": float(precision_score(y_test20, test_binary, zero_division=0)),
            "test_recall": float(recall_score(y_test20, test_binary, zero_division=0)),
            "train_size": int(len(y_train80)),
            "test_size": int(len(y_test20)),
        }

        self.lgbm_model.fit(X_scaled, labels)
        self._init_explainer()

        return {
            "avg_f1": avg_cv_f1,
            "contrastive_losses": losses,
            **self._test_metrics,
        }

    def _init_explainer(self) -> None:
        self._shap_explainer = None
        if not HAS_SHAP or self.lgbm_model is None:
            return
        try:
            self._shap_explainer = shap.TreeExplainer(self.lgbm_model)
        except Exception as exc:
            logger.warning("Falling back to ablation explanations (%s)", exc)
            self._shap_explainer = None

    def predict(
        self,
        account_ids: list[str],
        stat_matrix: np.ndarray,
        temporal_seqs: np.ndarray,
        tx_counts: np.ndarray,
        tx_df: "pd.DataFrame",
        hyperedges: list[Any],
    ) -> np.ndarray:
        if self.lgbm_model is None:
            raise RuntimeError("Call fit() before predict()")
        _, X_scaled = self._prepare_classifier_inputs(
            account_ids,
            stat_matrix,
            temporal_seqs,
            tx_counts,
            tx_df,
            hyperedges,
        )
        return self.lgbm_model.predict_proba(X_scaled)[:, 1]

    def predict_with_explanations(
        self,
        account_ids: list[str],
        stat_matrix: np.ndarray,
        temporal_seqs: np.ndarray,
        tx_counts: np.ndarray,
        tx_df: "pd.DataFrame",
        hyperedges: list[Any],
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        if self.lgbm_model is None:
            raise RuntimeError("Call fit() before predict()")

        X_raw, X_scaled = self._prepare_classifier_inputs(
            account_ids,
            stat_matrix,
            temporal_seqs,
            tx_counts,
            tx_df,
            hyperedges,
        )
        scores = self.lgbm_model.predict_proba(X_scaled)[:, 1]
        explanations = self._explain_batch(X_raw, X_scaled, scores)
        return scores, explanations

    def predict_single(
        self,
        account_id: str,
        stat_features: dict[str, float],
        temporal_seq: np.ndarray,
        tx_count: int,
        tx_df: "pd.DataFrame",
        hyperedges: list[Any],
    ) -> float:
        stat_vec = np.array(
            [stat_features.get(feature_name, 0.0) for feature_name in self.stat_feature_names],
            dtype=np.float32,
        )[None, :]
        score = self.predict(
            [account_id],
            stat_vec,
            temporal_seq[None, :, :],
            np.array([tx_count], dtype=np.float32),
            tx_df,
            hyperedges,
        )[0]
        return float(score)

    def _feature_names(self) -> list[str]:
        return (
            list(self.stat_feature_names)
            + [f"temporal_emb_{i:02d}" for i in range(self.hidden_dim)]
            + [f"directed_graph_emb_{i:02d}" for i in range(self.hidden_dim)]
            + [f"hypergraph_emb_{i:02d}" for i in range(self.hidden_dim)]
        )

    def _feature_groups(self) -> list[tuple[str, list[int], str]]:
        n_stat = len(self.stat_feature_names)
        groups: list[tuple[str, list[int], str]] = [
            (feature_name, [index], "stat")
            for index, feature_name in enumerate(self.stat_feature_names)
        ]
        groups.extend([
            ("temporal_branch", list(range(n_stat, n_stat + self.hidden_dim)), "branch"),
            (
                "directed_graph_branch",
                list(range(n_stat + self.hidden_dim, n_stat + 2 * self.hidden_dim)),
                "branch",
            ),
            (
                "hypergraph_branch",
                list(range(n_stat + 2 * self.hidden_dim, n_stat + 3 * self.hidden_dim)),
                "branch",
            ),
        ])
        return groups

    def _explain_batch(
        self,
        X_raw: np.ndarray,
        X_scaled: np.ndarray,
        scores: np.ndarray,
    ) -> list[dict[str, Any]]:
        if self._shap_explainer is not None:
            try:
                return self._explain_with_shap(X_raw, X_scaled, scores)
            except Exception as exc:
                logger.warning("TreeSHAP failed, using ablation explanations (%s)", exc)
        return self._explain_with_ablation(X_raw, X_scaled, scores)

    def _explain_with_shap(
        self,
        X_raw: np.ndarray,
        X_scaled: np.ndarray,
        scores: np.ndarray,
    ) -> list[dict[str, Any]]:
        shap_values = self._shap_explainer.shap_values(X_scaled)
        if isinstance(shap_values, list):
            shap_values = shap_values[-1]
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, -1]

        feature_names = self._feature_names()
        groups = self._feature_groups()
        explanations: list[dict[str, Any]] = []
        for row_idx, score in enumerate(scores):
            row_values = shap_values[row_idx]
            drivers: list[dict[str, Any]] = []
            for name, indices, category in groups:
                contribution = float(np.sum(row_values[indices]))
                if name in self.stat_feature_names:
                    raw_value: float | None = float(X_raw[row_idx, indices[0]])
                else:
                    raw_value = None
                drivers.append({
                    "feature": name,
                    "category": category,
                    "contribution": contribution,
                    "value": raw_value,
                })
            top_positive = [driver for driver in drivers if driver["contribution"] > 0]
            top_positive.sort(key=lambda driver: driver["contribution"], reverse=True)
            explanations.append({
                "method": "tree_shap",
                "score": float(score),
                "top_drivers": top_positive[:5],
                "feature_space": feature_names,
            })
        return explanations

    def _explain_with_ablation(
        self,
        X_raw: np.ndarray,
        X_scaled: np.ndarray,
        scores: np.ndarray,
    ) -> list[dict[str, Any]]:
        groups = self._feature_groups()
        explanations: list[dict[str, Any]] = []
        for row_idx, score in enumerate(scores):
            baseline = float(score)
            row_scaled = X_scaled[row_idx].copy()
            drivers: list[dict[str, Any]] = []
            for name, indices, category in groups:
                ablated = row_scaled.copy()
                ablated[indices] = 0.0
                muted_score = float(self.lgbm_model.predict_proba(ablated[None, :])[0, 1])  # type: ignore[union-attr]
                contribution = baseline - muted_score
                raw_value = float(X_raw[row_idx, indices[0]]) if name in self.stat_feature_names else None
                drivers.append({
                    "feature": name,
                    "category": category,
                    "contribution": contribution,
                    "value": raw_value,
                })
            top_positive = [driver for driver in drivers if driver["contribution"] > 0]
            top_positive.sort(key=lambda driver: driver["contribution"], reverse=True)
            explanations.append({
                "method": "group_ablation",
                "score": baseline,
                "top_drivers": top_positive[:5],
            })
        return explanations

    def save_artifacts(self, artifact_dir: str) -> None:
        import json as jsonlib
        import joblib
        from pathlib import Path

        Path(artifact_dir).mkdir(parents=True, exist_ok=True)
        joblib.dump(self.lgbm_model, f"{artifact_dir}/hgbt.joblib")
        joblib.dump(self.scaler, f"{artifact_dir}/scaler.joblib")
        torch.save(self.temporal_branch.state_dict(), f"{artifact_dir}/temporal_branch.pt")
        torch.save(self.flhr_mcl.state_dict(), f"{artifact_dir}/flhr_mcl.pt")

        meta = {
            "architecture_version": ARCHITECTURE_VERSION,
            "hidden_dim": self.hidden_dim,
            "d_stat": D_STAT,
            "d_input": self.temporal_branch.input_proj.in_features,  # type: ignore[union-attr]
            "epochs": self.epochs,
            "lr": self.lr,
            "stat_feature_names": self.stat_feature_names,
            "explainability": "tree_shap" if HAS_SHAP else "group_ablation",
        }
        with open(f"{artifact_dir}/meta.json", "w") as handle:
            jsonlib.dump(meta, handle)
        with open(f"{artifact_dir}/metrics.json", "w") as handle:
            jsonlib.dump(self._test_metrics, handle)
        logger.info("Artifacts saved to %s", artifact_dir)

    @classmethod
    def load_artifacts(cls, artifact_dir: str, device: str = "cpu") -> "AMLPipeline":
        import json as jsonlib
        import joblib

        with open(f"{artifact_dir}/meta.json") as handle:
            meta = jsonlib.load(handle)

        if meta.get("architecture_version", 0) < ARCHITECTURE_VERSION:
            raise ValueError(
                "Stored artifacts were trained with the legacy undirected model. "
                "Re-run training to use the updated directed topology-aware pipeline."
            )

        pipeline = cls(
            device=device,
            hidden_dim=meta["hidden_dim"],
            epochs=meta["epochs"],
            lr=meta["lr"],
        )
        pipeline.stat_feature_names = meta.get("stat_feature_names", list(_STAT_FEATURE_NAMES))
        pipeline.lgbm_model = joblib.load(f"{artifact_dir}/hgbt.joblib")
        pipeline.scaler = joblib.load(f"{artifact_dir}/scaler.joblib")

        pipeline.temporal_branch = MacroFusedTransformerBiLSTM(
            d_input=meta["d_input"],
            d_model=meta["hidden_dim"],
        ).to(pipeline.device)
        pipeline.temporal_branch.load_state_dict(
            torch.load(f"{artifact_dir}/temporal_branch.pt", map_location=pipeline.device)
        )
        pipeline.temporal_branch.eval()

        pipeline.flhr_mcl = FLHR_MCL(
            d_stat=meta["d_stat"],
            d_model=meta["hidden_dim"],
        ).to(pipeline.device)
        pipeline.flhr_mcl.load_state_dict(
            torch.load(f"{artifact_dir}/flhr_mcl.pt", map_location=pipeline.device)
        )
        pipeline.flhr_mcl.eval()

        try:
            with open(f"{artifact_dir}/metrics.json") as handle:
                pipeline._test_metrics = jsonlib.load(handle)
        except Exception:
            pipeline._test_metrics = {}

        pipeline._init_explainer()
        logger.info("Artifacts loaded from %s", artifact_dir)
        return pipeline


_FEATURE_MESSAGES = {
    "tx_velocity": "Recent transaction velocity materially increased the model score",
    "out_degree": "Outbound counterpart diversity pushed the account toward a smurfing-style profile",
    "in_degree": "Inbound counterpart diversity raised the account's network risk",
    "avg_amount": "Average transaction size was elevated relative to peers",
    "max_amount": "A high-magnitude transaction amplified the account's risk",
    "external_sent_ratio": "A large share of outgoing transfers terminated at external entities",
    "external_recv_ratio": "The account receives a meaningful share of funds from external entities",
    "latest_rate_mom_delta": "The account's activity aligns with a rising macro stress regime",
    "latest_ncua_cc_rate": "The account is active during a higher-rate macro environment",
    "macro_rate_quartile": "The account sits in the upper quartile of the macro-rate cycle",
    "unique_counterparts": "Counterparty breadth contributed to the score",
    "total_sent": "Total outgoing volume contributed to the score",
    "total_received": "Total incoming volume contributed to the score",
}


def _representative_hyperedge(
    account_id: str,
    hyperedges: list[Any],
) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    for hyperedge in hyperedges:
        if isinstance(hyperedge, dict):
            members = list(hyperedge.get("members", []))
            if account_id in members:
                candidates.append(hyperedge)
    if not candidates:
        return None
    priority = {
        "intermediary_chain": 0,
        "shared_destination": 1,
        "shared_origin": 2,
        "k_core_3": 3,
        "k_core_2": 4,
    }
    candidates.sort(
        key=lambda edge: (
            priority.get(str(edge.get("kind")), 99),
            -int(edge.get("size", len(edge.get("members", [])))),
        )
    )
    return candidates[0]


def _driver_to_flag(
    account_id: str,
    driver: dict[str, Any],
    stat_features: dict[str, float],
    hyperedges: list[Any],
) -> str | None:
    feature = str(driver.get("feature"))
    contribution = float(driver.get("contribution", 0.0) or 0.0)
    severity = "🔴" if contribution >= 0.08 else "🟡"

    if feature == "hypergraph_branch":
        edge = _representative_hyperedge(account_id, hyperedges)
        if edge is None:
            return f"{severity} The hypergraph branch increased the risk score through higher-order topology signals"

        kind = str(edge.get("kind", "unknown"))
        anchor = str(edge.get("anchor", ""))
        size = int(edge.get("size", len(edge.get("members", []))))
        if kind == "shared_destination":
            return f"{severity} Model flagged a shared-destination funnel: {size - 1} upstream accounts converged on {anchor}"
        if kind == "shared_origin":
            return f"{severity} Model flagged a fan-out pattern: {anchor} dispersed funds to {size - 1} destinations"
        if kind == "intermediary_chain":
            return f"{severity} Model flagged {anchor} as an intermediary in a 3-hop layering chain touching {size} accounts"
        if kind.startswith("k_core_"):
            return f"{severity} Model flagged a {size}-account {kind.replace('_', '-') } community with repeated mutual activity"
        return f"{severity} Hypergraph branch increased risk because the account sits inside a suspicious multi-account topology"

    if feature == "directed_graph_branch":
        out_external = stat_features.get("external_sent_ratio", 0.0)
        in_external = stat_features.get("external_recv_ratio", 0.0)
        if out_external >= 0.4:
            return f"{severity} Directed graph branch emphasized outward flow to external entities ({out_external:.0%} of sent transactions)"
        if in_external >= 0.4:
            return f"{severity} Directed graph branch emphasized inbound exposure from external entities ({in_external:.0%} of received transactions)"
        if stat_features.get("out_degree", 0.0) > stat_features.get("in_degree", 0.0):
            return f"{severity} Directed graph branch weighted outbound fan-out more heavily than inbound victim links"
        return f"{severity} Directed graph branch increased risk because the direction of funds is suspicious"

    if feature == "temporal_branch":
        max_sent = stat_features.get("max_sent", 0.0)
        avg_sent = max(stat_features.get("avg_sent", 0.0), 1.0)
        if max_sent >= 3 * avg_sent:
            return f"{severity} Temporal branch focused on a late-stage cash-out spike where max sent amount sharply exceeded normal flow"
        if stat_features.get("tx_velocity", 0.0) > 5:
            return f"{severity} Temporal branch focused on a bursty sequence with unusually high recent transaction velocity"
        return f"{severity} Temporal branch increased risk because recent transaction ordering looks anomalous"

    if feature in _FEATURE_MESSAGES:
        return f"{severity} {_FEATURE_MESSAGES[feature]}"

    return None


def generate_flags(
    account_id: str,
    risk_score: float,
    stat_features: dict[str, float],
    hyperedges: list[Any],
    monthly_df: "pd.DataFrame",
    explanation: dict[str, Any] | None = None,
) -> list[str]:
    """
    Generate analyst-facing flags with model-aligned drivers first and
    heuristics only as supporting context.
    """

    flags: list[str] = []
    seen: set[str] = set()

    def _push(message: str | None) -> None:
        if not message or message in seen:
            return
        seen.add(message)
        flags.append(message)

    if explanation:
        for driver in explanation.get("top_drivers", [])[:3]:
            _push(_driver_to_flag(account_id, driver, stat_features, hyperedges))

    if risk_score >= 0.85:
        _push(f"🔴 Model risk score {risk_score * 100:.0f}/100 exceeds the HIGH RISK threshold")
    elif risk_score >= 0.70:
        _push(f"🟡 Model risk score {risk_score * 100:.0f}/100 is elevated and warrants review")

    avg_amt = stat_features.get("avg_amount", 0.0)
    tx_count = stat_features.get("tx_count", 0.0)
    if avg_amt < 9_500 and tx_count > 20:
        _push("🔴 Repeated sub-threshold transfers suggest possible structuring behavior")

    if stat_features.get("tx_velocity", 0.0) > 5:
        _push(
            f"🟡 High transaction velocity: {stat_features.get('tx_velocity', 0.0):.1f} transactions/day"
        )

    if stat_features.get("out_degree", 0.0) > 20:
        _push(
            f"🟡 High outbound fan-out: funds reached {int(stat_features.get('out_degree', 0.0))} counterparties"
        )

    if (
        not monthly_df.empty
        and "ncua_cc_rate" in monthly_df.columns
        and len(monthly_df) >= 2
        and monthly_df["tx_count"].nunique() > 1
        and monthly_df["ncua_cc_rate"].nunique() > 1
    ):
        try:
            corr = monthly_df["tx_count"].corr(monthly_df["ncua_cc_rate"])
            if corr > 0.5:
                _push(
                    f"🟡 Activity is strongly correlated with macro stress periods (monthly rate correlation {corr:.2f})"
                )
        except Exception:
            pass

    if not flags:
        flags.append("🔵 No material model-aligned red flags were generated for this account")

    return flags
