"""Stage 7: Deterministic Explainable AI & Risk Assessment (TreeSHAP + Quantum KernelSHAP/perturbation)."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pennylane as qml
import shap

from analyzer import AnalysisReport, analyze_email
from bank_filter import filter_and_preprocess
from email_connector import EmailMessageData
from features import (
    FEATURE_LABELS,
    NUMERIC_FEATURE_NAMES,
    clean_text_for_tfidf,
    extract_numeric_features,
    feature_dict_to_vector,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
CLASSICAL_MODEL_PATH = MODELS_DIR / "classical.pkl"
QUANTUM_MODEL_PATH = MODELS_DIR / "quantum.pkl"


def _make_qnode(n_qubits: int):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev)
    def circuit(x, weights):
        qml.AngleEmbedding(features=x, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights=weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    return circuit


def _verdict_from_score(score: int) -> str:
    if score >= 65:
        return "FAKE"
    if score >= 35:
        return "SUSPICIOUS"
    return "SAFE"


def _binary_label(prob: float) -> str:
    return "FAKE" if prob >= 0.5 else "SAFE"


def _exact_qubit_shapley(
    predict_fn,
    x_angle: np.ndarray,
    baseline_angle: np.ndarray,
) -> tuple[list[dict[str, Any]], float]:
    """Compute exact Shapley values over the 4 encoded qubits (2^4 = 16 coalitions, deterministic & fast)."""
    n = len(x_angle)
    cache: dict[tuple[int, ...], float] = {}

    def eval_mask(mask: tuple[int, ...]) -> float:
        if mask not in cache:
            pt = np.where(np.array(mask, dtype=bool), x_angle, baseline_angle)
            cache[mask] = float(predict_fn(pt))
        return cache[mask]

    base_val = eval_mask(tuple([0] * n))
    fact_n = math.factorial(n)
    shap_vals = np.zeros(n, dtype=np.float64)

    for i in range(n):
        others = [j for j in range(n) if j != i]
        for r in range(n):
            weight = (math.factorial(r) * math.factorial(n - r - 1)) / fact_n
            for subset in itertools.combinations(others, r):
                mask_without = [0] * n
                for j in subset:
                    mask_without[j] = 1
                mask_with = list(mask_without)
                mask_with[i] = 1
                shap_vals[i] += weight * (eval_mask(tuple(mask_with)) - eval_mask(tuple(mask_without)))

    attributions = [
        {
            "qubit": f"q{i} (PC{i+1})",
            "angle_rad": round(float(x_angle[i]), 4),
            "baseline_rad": round(float(baseline_angle[i]), 4),
            "shap_value": round(float(shap_vals[i]), 5),
        }
        for i in range(n)
    ]
    return attributions, round(float(base_val), 5)


class ClaraXAIEngine:
    """Loads classical & quantum models and executes deterministic explainable risk assessment."""

    def __init__(
        self,
        classical_path: Path = CLASSICAL_MODEL_PATH,
        quantum_path: Path = QUANTUM_MODEL_PATH,
    ) -> None:
        self.classical_path = classical_path
        self.quantum_path = quantum_path
        self.classical_bundle = joblib.load(classical_path)
        self.quantum_bundle = joblib.load(quantum_path)

        self.xgb_model = self.classical_bundle["xgb_model"]
        self.tfidf_lr = self.classical_bundle["tfidf_lr"]
        self.weights_ens = self.classical_bundle["ensemble_weights"]
        self.feature_names = list(self.classical_bundle.get("feature_names", NUMERIC_FEATURE_NAMES))

        # TreeSHAP explainer for XGBoost
        self.tree_explainer = shap.TreeExplainer(self.xgb_model)

        # Quantum VQC runtime
        self.n_qubits = int(self.quantum_bundle["n_qubits"])
        self.q_weights = np.array(self.quantum_bundle["weights"], dtype=np.float64)
        self.q_bias = float(self.quantum_bundle["bias"])
        self.std_scaler = self.quantum_bundle["std_scaler"]
        self.pca = self.quantum_bundle["pca"]
        self.angle_scaler = self.quantum_bundle["angle_scaler"]
        self.q_background = np.array(self.quantum_bundle["background_q"], dtype=np.float64)
        self.q_baseline_angle = np.mean(self.q_background, axis=0)
        self.q_circuit = _make_qnode(self.n_qubits)

    def _quantum_prob_from_angle(self, x_angle: np.ndarray) -> float:
        ev = float(self.q_circuit(x_angle, self.q_weights))
        raw_p = 0.5 * (1.0 - ev)
        return float(1.0 / (1.0 + np.exp(-(4.0 * (raw_p - 0.5) + self.q_bias))))

    def _encode_quantum(self, x_vec: np.ndarray) -> np.ndarray:
        x_std = self.std_scaler.transform(x_vec.reshape(1, -1))
        x_pca = self.pca.transform(x_std)
        x_ang = self.angle_scaler.transform(x_pca)[0]
        return np.clip(x_ang, 0.0, np.pi)

    def _compute_tfidf_contributions(self, text_clean: str, top_k: int = 8) -> list[dict[str, Any]]:
        vec = self.tfidf_lr.named_steps["tfidf"]
        clf = self.tfidf_lr.named_steps["clf"]
        X_sparse = vec.transform([text_clean])
        row = X_sparse.tocoo()
        names = vec.get_feature_names_out()
        coefs = clf.coef_[0]
        contribs = []
        for idx, val in zip(row.col, row.data):
            score = float(val * coefs[idx])
            if abs(score) > 1e-4:
                contribs.append({"token": str(names[idx]), "contribution": round(score, 4)})
        contribs.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return contribs[:top_k]

    def _compute_rule_points(self, analysis: AnalysisReport, has_headers: bool) -> tuple[int, list[dict[str, Any]]]:
        """Transparent deterministic security-rule points (0–100 scale cap applied during fusion)."""
        items: list[dict[str, Any]] = []

        def add(rule: str, points: int, detail: str, severity: str = "MEDIUM") -> None:
            if points != 0:
                items.append({"rule": rule, "points": points, "detail": detail, "severity": severity})

        auth = analysis.auth_status
        spf, dkim, dmarc = auth.get("spf", "unknown"), auth.get("dkim", "unknown"), auth.get("dmarc", "unknown")

        if spf in ("fail", "hardfail", "permerror"):
            add("SPF failed", 14, f"SPF authentication returned '{spf}', indicating sender server is unauthorized.", "HIGH")
        elif spf == "softfail":
            add("SPF softfail", 8, "SPF returned 'softfail' — sender IP is suspiciously not fully authorized.", "MEDIUM")
        elif spf == "none" and has_headers:
            add("SPF missing", 4, "No SPF policy record found for the sender domain.", "LOW")

        if dkim in ("fail", "permerror"):
            add("DKIM failed", 14, f"DKIM signature check returned '{dkim}', meaning message may be tampered or forged.", "HIGH")
        elif dkim == "none" and has_headers:
            add("DKIM unsigned", 6, "Email has no DKIM cryptographic signature.", "LOW")

        if dmarc in ("fail", "permerror"):
            add("DMARC failed", 16, f"DMARC alignment returned '{dmarc}', strongly signaling spoofing.", "HIGH")
        elif dmarc == "none" and has_headers:
            add("DMARC missing", 4, "Sender domain does not publish/pass DMARC alignment.", "LOW")

        if analysis.reply_to_mismatch:
            add(
                "Reply-To mismatch",
                14,
                f"Replies go to '{analysis.reply_to_domain}' instead of sender domain '{analysis.from_domain}'.",
                "HIGH",
            )
        if analysis.return_path_mismatch:
            add(
                "Return-Path mismatch",
                8,
                f"Bounce/Return-Path domain '{analysis.return_path_domain}' differs from '{analysis.from_domain}'.",
                "MEDIUM",
            )
        if analysis.display_name_spoofing:
            add("Display-name spoofing", 16, analysis.display_name_reason, "HIGH")

        if analysis.sender_lookalike.get("is_lookalike"):
            add("Lookalike sender domain", 20, analysis.sender_lookalike.get("reason", "Sender imitates a known bank domain."), "HIGH")

        # Static URL flags (high-risk tricks NOT overridden by SPF/DKIM/DMARC pass)
        uf = analysis.url_flag_summary
        if uf.get("ANCHOR_TEXT_MISMATCH"):
            add("Link text mismatch", 18, "Displayed link text pretends to be one domain while pointing to a different URL.", "HIGH")
        if uf.get("IP_ADDRESS_HOST"):
            add("Raw IP URL", 18, "Email links directly to a raw IP address instead of a bank domain.", "HIGH")
        if uf.get("URL_SHORTENER"):
            add("URL shortener", 18, "Shortened link (e.g., bit.ly / tinyurl / t.co) conceals the real destination site.", "HIGH")
        if uf.get("PUNYCODE_IDN"):
            add("Punycode lookalike URL", 18, "Contains internationalized Punycode (xn--) domain often used in homograph attacks.", "HIGH")
        if uf.get("AT_USERINFO_TRICK"):
            add("URL @ obfuscation", 16, "Link contains '@' before host to disguise the true destination.", "HIGH")
        if uf.get("LOOKALIKE_BANK_DOMAIN") or uf.get("BRAND_IN_SUBDOMAIN"):
            add("Lookalike URL domain", 18, "A URL embeds or mimics a bank brand on an unofficial domain.", "HIGH")
        if uf.get("RISKY_TLD"):
            add("Risky TLD link", 10, "Link uses a high-risk top-level domain commonly abused for phishing.", "MEDIUM")
        if uf.get("INSECURE_HTTP"):
            add("Insecure HTTP link", 8, "Link uses unencrypted http:// rather than https://.", "MEDIUM")

        # Hidden HTML & zero-width obfuscation
        if analysis.hidden_html_flags:
            add(
                "Hidden HTML obfuscation",
                12,
                f"Detected hidden or active HTML tricks: {', '.join(analysis.hidden_html_flags[:4])}.",
                "HIGH",
            )
        if analysis.zero_width_count > 0:
            add(
                "Invisible Unicode chars",
                10,
                f"Stripped {analysis.zero_width_count} zero-width/invisible characters often used to evade filters.",
                "MEDIUM",
            )

        # Risky attachments
        for att in analysis.attachments:
            if att.get("flags"):
                pts = 24 if att.get("risk") == "HIGH" else 12
                add(
                    f"Risky attachment: {att['filename']}",
                    pts,
                    f"Attachment '{att['filename']}' triggered {', '.join(att['flags'])}.",
                    "HIGH",
                )

        # Deterministic banking-phishing content lures (NOT overridden by SPF/DKIM/DMARC pass)
        nc = analysis.nlp_counts
        urgency_hits = nc.get("urgency", 0)
        has_any_url = len(analysis.urls) > 0
        has_otp_lure = bool(
            analysis.otp_secret_mention_non_disclaimer
            and (urgency_hits > 0 or has_any_url or nc.get("otp_credential", 0) > 0)
        )
        has_kyc_lure = bool(analysis.kyc_request_present)
        has_free_domain_bank_lure = bool(
            analysis.is_free_email_sender
            and nc.get("generic_greeting", 0) > 0
            and analysis.bank_debit_claim_present
        )

        if has_otp_lure:
            add(
                "OTP/CVV/PIN/password lure",
                22,
                "Requests or mentions OTP, CVV, PIN, MPIN, or password alongside urgent action or links.",
                "HIGH",
            )
        if has_kyc_lure:
            add(
                "KYC verification request",
                16,
                "Message asks to verify, update, or complete KYC / re-KYC.",
                "HIGH",
            )
        if urgency_hits > 0:
            urg_pts = min(20, 8 + urgency_hits * 4)
            add(
                "Urgency / suspension threat",
                urg_pts,
                "High-pressure urgency or account suspension threat ('urgent', 'blocked', 'within X hours', 'final warning').",
                "HIGH" if urg_pts >= 16 else "MEDIUM",
            )
        if has_free_domain_bank_lure:
            add(
                "Bank alert from free email domain",
                20,
                f"Generic greeting + bank/debit claim sent from free email domain '{analysis.from_domain}'.",
                "HIGH",
            )
        elif nc.get("generic_greeting", 0) > 0:
            add(
                "Generic greeting",
                4,
                "Uses impersonal salutation (e.g., 'Dear Valued Customer') rather than your name.",
                "LOW",
            )

        # STRICT official bank verification bonus:
        # ONLY when exact official bank domain AND SPF/DKIM/DMARC all pass AND zero phishing content lures.
        # NEVER applied to gmail.com, yahoo.com, outlook.com, or any non-bank domain!
        has_phishing_lure = (
            has_otp_lure
            or has_kyc_lure
            or urgency_hits > 0
            or has_free_domain_bank_lure
            or bool(uf.get("URL_SHORTENER") or uf.get("IP_ADDRESS_HOST") or uf.get("ANCHOR_TEXT_MISMATCH") or uf.get("PUNYCODE_IDN") or uf.get("LOOKALIKE_BANK_DOMAIN"))
            or analysis.risky_attachment_count > 0
            or analysis.display_name_spoofing
            or analysis.reply_to_mismatch
        )
        if (
            analysis.is_exact_official_sender
            and spf == "pass"
            and dkim == "pass"
            and dmarc == "pass"
            and not has_phishing_lure
        ):
            add(
                "Verified official bank domain + auth passed",
                -22,
                f"Exact official bank domain '{analysis.from_domain}' passed SPF, DKIM, and DMARC with no phishing lures.",
                "SAFE",
            )

        raw_sum = sum(i["points"] for i in items)
        return raw_sum, items

    def _build_recommended_action(self, verdict: str, analysis: AnalysisReport) -> str:
        if verdict == "FAKE":
            extras = []
            if analysis.urls:
                extras.append("do NOT click any link")
            if analysis.risky_attachment_count > 0:
                extras.append("do NOT open any attachment")
            if analysis.nlp_counts.get("otp_credential", 0) > 0:
                extras.append("never share OTP, PIN, CVV, or passwords")
            extra_txt = (", ".join(extras) + ". ") if extras else ""
            return (
                f"Block and report this email as phishing — {extra_txt}"
                "If worried about your account, open your bank's official app directly or call the number printed on the back of your card."
            )
        if verdict == "SUSPICIOUS":
            return (
                "Treat with caution: verify independently before acting. "
                "Do not click embedded links or reply directly; check your transaction history via your bank's official app or helpline."
            )
        return (
            "Looks consistent with a legitimate bank notification. "
            "Still, as a general safeguard, confirm any unusual transaction directly in your official banking app."
        )

    def _build_plain_english_reasons(
        self,
        rule_items: list[dict[str, Any]],
        shap_features: list[dict[str, Any]],
        classical_prob: float,
        quantum_prob: float,
    ) -> list[str]:
        reasons: list[str] = []
        # High-severity security rule findings first
        ordered_rules = sorted(
            rule_items,
            key=lambda x: (-abs(x["points"]), x["points"] < 0),
        )
        for item in ordered_rules[:6]:
            if item["points"] > 0:
                reasons.append(f"{item['rule']} (+{item['points']} pts): {item['detail']}")
            else:
                reasons.append(f"{item['rule']} ({item['points']} pts): {item['detail']}")

        # Top TreeSHAP ML drivers
        top_shap = sorted(shap_features, key=lambda d: abs(d["shap_value"]), reverse=True)[:3]
        for s in top_shap:
            if abs(s["shap_value"]) < 0.05:
                continue
            direction = "increases phishing risk" if s["shap_value"] > 0 else "lowers phishing risk"
            reasons.append(
                f"Classical ML cue '{s['label']}' (value={s['value']}) {direction} (SHAP {s['shap_value']:+.3f})."
            )

        reasons.append(
            f"Model risk estimates — Classical: {classical_prob:.1%}, 4-Qubit Quantum VQC: {quantum_prob:.1%}."
        )
        return reasons

    def analyze_message(self, msg: EmailMessageData) -> dict[str, Any]:
        """Run Stages 4 -> 5 -> 6 -> 7 end-to-end on an EmailMessageData object."""
        filtered = filter_and_preprocess(msg.subject, msg.body_text, msg.body_html)
        analysis = analyze_email(msg, filtered)

        # Shared numeric feature vector
        feat_dict = extract_numeric_features(
            sender=msg.sender_raw,
            subject=msg.subject,
            body=filtered.cleaned_text,
            urls_hint=1 if analysis.urls else 0,
        )
        x_vec = feature_dict_to_vector(feat_dict)
        text_clean = clean_text_for_tfidf(msg.subject, filtered.cleaned_text)

        # Classical inference
        p_xgb = float(self.xgb_model.predict_proba(x_vec.reshape(1, -1))[0, 1])
        p_text = float(self.tfidf_lr.predict_proba([text_clean])[0, 1])
        w_xgb = float(self.weights_ens["xgboost"])
        w_text = float(self.weights_ens["tfidf_lr"])
        classical_prob = w_xgb * p_xgb + w_text * p_text

        # TreeSHAP attribution for XGBoost
        shap_raw = self.tree_explainer.shap_values(x_vec.reshape(1, -1))
        if isinstance(shap_raw, list):
            shap_vals = np.array(shap_raw[-1])[0]
        else:
            shap_vals = np.array(shap_raw)[0]
        base_value = self.tree_explainer.expected_value
        if isinstance(base_value, (list, np.ndarray)):
            base_value = float(np.array(base_value).ravel()[-1])
        else:
            base_value = float(base_value)

        shap_features = [
            {
                "feature": fname,
                "label": FEATURE_LABELS.get(fname, fname),
                "value": round(float(feat_dict[fname]), 4),
                "shap_value": round(float(shap_vals[i]), 5),
            }
            for i, fname in enumerate(self.feature_names)
        ]
        shap_features.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
        tfidf_contribs = self._compute_tfidf_contributions(text_clean, top_k=8)

        # Quantum VQC inference + exact 4-qubit Shapley attribution
        x_angle = self._encode_quantum(x_vec)
        quantum_prob = self._quantum_prob_from_angle(x_angle)
        quantum_attrs, q_base_prob = _exact_qubit_shapley(
            self._quantum_prob_from_angle,
            x_angle,
            self.q_baseline_angle,
        )

        # Optional feature-level perturbation check mapped through PCA -> quantum circuit
        q_feat_perturb: list[dict[str, Any]] = []
        mean_raw = np.mean(self.quantum_bundle["background_raw"], axis=0)
        for i, fname in enumerate(self.feature_names):
            if abs(x_vec[i] - mean_raw[i]) < 1e-6:
                continue
            perturbed = x_vec.copy()
            perturbed[i] = mean_raw[i]
            p_pert = self._quantum_prob_from_angle(self._encode_quantum(perturbed))
            delta = quantum_prob - p_pert
            if abs(delta) >= 0.002:
                q_feat_perturb.append(
                    {
                        "feature": fname,
                        "label": FEATURE_LABELS.get(fname, fname),
                        "impact": round(float(delta), 5),
                    }
                )
        q_feat_perturb.sort(key=lambda d: abs(d["impact"]), reverse=True)

        # Deterministic 0-100 Risk Score Fusion
        rule_raw_sum, rule_items = self._compute_rule_points(analysis, msg.has_headers)
        # Hybrid ML base (0..45 pts max from classical + quantum) + deterministic security rules
        ml_component = 35.0 * classical_prob + 10.0 * quantum_prob
        rule_component = max(-22.0, min(95.0, float(rule_raw_sum)))
        raw_total = ml_component + rule_component
        # Floor when multiple high-severity phishing threats trigger together (never masked by auth pass)
        high_rule_count = sum(1 for r in rule_items if r["severity"] == "HIGH" and r["points"] > 0)
        if high_rule_count >= 3:
            raw_total = max(raw_total, 75.0)
        elif (
            analysis.is_free_email_sender
            and analysis.bank_debit_claim_present
            and (
                analysis.kyc_request_present
                or analysis.otp_secret_mention_non_disclaimer
                or analysis.url_flag_summary.get("URL_SHORTENER")
                or analysis.url_flag_summary.get("IP_ADDRESS_HOST")
                or analysis.url_flag_summary.get("ANCHOR_TEXT_MISMATCH")
            )
        ):
            raw_total = max(raw_total, 68.0)
        risk_score = int(round(max(0.0, min(100.0, raw_total))))
        verdict = _verdict_from_score(risk_score)

        c_verdict = _binary_label(classical_prob)
        q_verdict = _binary_label(quantum_prob)
        models_agree = c_verdict == q_verdict

        plain_reasons = self._build_plain_english_reasons(
            rule_items, shap_features, classical_prob, quantum_prob
        )
        recommended_action = self._build_recommended_action(verdict, analysis)

        return {
            "email_meta": msg.meta_dict(),
            "filter_info": filtered.to_dict(),
            "masked_body": filtered.masked_text,
            "masked_preview": filtered.masked_text[:320].replace("\n", " "),
            "auth_status": analysis.auth_status,
            "sender_checks": {
                "from_domain": analysis.from_domain,
                "reply_to_domain": analysis.reply_to_domain,
                "return_path_domain": analysis.return_path_domain,
                "reply_to_mismatch": analysis.reply_to_mismatch,
                "return_path_mismatch": analysis.return_path_mismatch,
                "display_name_spoofing": analysis.display_name_spoofing,
                "display_name_reason": analysis.display_name_reason,
                "lookalike": analysis.sender_lookalike,
                "is_free_email_sender": analysis.is_free_email_sender,
                "is_exact_official_sender": analysis.is_exact_official_sender,
            },
            "nlp_counts": analysis.nlp_counts,
            "highlighted_spans": analysis.highlighted_spans,
            "urls": analysis.urls,
            "url_flag_summary": analysis.url_flag_summary,
            "hidden_html_flags": analysis.hidden_html_flags,
            "zero_width_count": analysis.zero_width_count,
            "attachments": analysis.attachments,
            "risky_attachment_count": analysis.risky_attachment_count,
            "numeric_features": {k: round(float(v), 4) for k, v in feat_dict.items()},
            "classical": {
                "probability": round(float(classical_prob), 4),
                "xgb_probability": round(float(p_xgb), 4),
                "tfidf_probability": round(float(p_text), 4),
                "verdict": c_verdict,
                "shap_base_value": round(base_value, 4),
                "shap_features": shap_features,
                "tfidf_contributions": tfidf_contribs,
                "metrics": self.classical_bundle.get("metrics", {}),
            },
            "quantum": {
                "probability": round(float(quantum_prob), 4),
                "verdict": q_verdict,
                "base_probability": q_base_prob,
                "qubit_attributions": quantum_attrs,
                "feature_perturbations": q_feat_perturb[:8],
                "qubit_angles_rad": [round(float(a), 4) for a in x_angle],
                "n_qubits": self.n_qubits,
                "n_layers": int(self.quantum_bundle.get("n_layers", 2)),
                "circuit_ascii": self.quantum_bundle.get("circuit_ascii", ""),
                "metrics": self.quantum_bundle.get("metrics", {}),
            },
            "models_agree": models_agree,
            "risk_score": risk_score,
            "verdict": verdict,
            "score_breakdown": {
                "ml_classical_pts": round(35.0 * classical_prob, 2),
                "ml_quantum_pts": round(10.0 * quantum_prob, 2),
                "rule_raw_pts": round(float(rule_raw_sum), 2),
                "rule_capped_pts": round(rule_component, 2),
                "final_score": risk_score,
                "rules": rule_items,
            },
            "plain_english_reasons": plain_reasons,
            "recommended_action": recommended_action,
        }


_ENGINE_SINGLETON: ClaraXAIEngine | None = None


def get_xai_engine() -> ClaraXAIEngine:
    global _ENGINE_SINGLETON
    if _ENGINE_SINGLETON is None:
        _ENGINE_SINGLETON = ClaraXAIEngine()
    return _ENGINE_SINGLETON
