# ══════════════════════════════════════════════════════════════════════════════
# core/lrp_explainability.py
# Layer-wise Relevance Propagation (LRP) — Explainabilité YOLOv11
# ══════════════════════════════════════════════════════════════════════════════
#
# MODE 1 : Zennit installé   → LRP mathématiquement correct
# MODE 2 : Zennit absent     → Gradient-saliency (fallback automatique)
# MODE 3 : Tout absent       → Heatmap Gaussian simple (toujours disponible)
#
# UTILISATION :
#   from core.lrp_explainability import LRPExplainer
#   explainer = LRPExplainer(detector.model)
#   relevance_map = explainer.explain_detection(frame, bbox)
#
# INSTALLATION OPTIONNELLE :
#   pip install zennit
# ══════════════════════════════════════════════════════════════════════════════

import cv2
import numpy as np

# ── Détection des librairies disponibles ──────────────────────────────────────
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from zennit.composites import EpsilonGammaBox
    ZENNIT_AVAILABLE = True
except ImportError:
    ZENNIT_AVAILABLE = False

# ── Mode sélectionné automatiquement ─────────────────────────────────────────
if ZENNIT_AVAILABLE and TORCH_AVAILABLE:
    _MODE = "lrp"
elif TORCH_AVAILABLE:
    _MODE = "gradient"
else:
    _MODE = "gaussian"


# ══════════════════════════════════════════════════════════════════════════════
class LRPExplainer:
    """
    Explainabilité visuelle pour YOLOv11.

    Génère une relevance map (heatmap colorisée Jet) montrant quels
    pixels influencent la décision de détection.

    Modes (auto-sélectionnés selon librairies présentes) :
        'lrp'      — Layer-wise Relevance Propagation  [zennit requis]
        'gradient' — Gradient × Input Saliency         [torch requis]
        'gaussian' — Heatmap Gaussienne centrée        [toujours dispo]
    """

    def __init__(self, model=None, device: str = "cpu"):
        self.model     = model
        self.device    = device
        self.mode      = _MODE
        self._nn_model = None

        # Extraire le nn.Module depuis le wrapper ultralytics
        if model is not None and TORCH_AVAILABLE:
            try:
                self._nn_model = (model.model
                                  if hasattr(model, "model")
                                  else model)
            except Exception:
                self._nn_model = None

        print(f"[LRP] Initialisé — mode : {self.mode.upper()}")
        if self.mode == "lrp":
            print("[LRP] Zennit détecté → LRP complet activé")
        elif self.mode == "gradient":
            print("[LRP] Zennit absent → Gradient Saliency (pip install zennit)")
        else:
            print("[LRP] PyTorch absent → Gaussian fallback")

    # ── Interface publique ────────────────────────────────────────────────────

    def explain_detection(
        self,
        frame: np.ndarray,
        bbox: tuple,
        confidence: float = 1.0,
    ) -> np.ndarray:
        """
        Génère la relevance map pour une détection.

        Paramètres
        ----------
        frame      : image BGR numpy (H, W, 3)
        bbox       : (x1, y1, x2, y2)
        confidence : score YOLOv11 [0-1]

        Retourne
        --------
        np.ndarray BGR uint8 — heatmap colorisée (taille de la ROI)
        """
        x1, y1, x2, y2 = [int(v) for v in bbox]

        # Clamp aux dimensions de la frame
        h_f, w_f = frame.shape[:2]
        x1 = max(0, min(x1, w_f - 1))
        y1 = max(0, min(y1, h_f - 1))
        x2 = max(x1 + 2, min(x2, w_f))
        y2 = max(y1 + 2, min(y2, h_f))

        roi = frame[y1:y2, x1:x2].copy()

        if roi.size == 0:
            return np.zeros((max(y2-y1, 2), max(x2-x1, 2), 3), dtype=np.uint8)

        try:
            if self.mode == "lrp" and self._nn_model is not None:
                return self._lrp(roi, confidence)
            elif self.mode == "gradient" and self._nn_model is not None:
                return self._gradient_saliency(roi, confidence)
            else:
                return self._gaussian_heatmap(roi, confidence)
        except Exception as e:
            print(f"[LRP] Erreur mode={self.mode}: {e} — fallback Gaussian")
            return self._gaussian_heatmap(roi, confidence)

    # ── MODE 1 : LRP Zennit ───────────────────────────────────────────────────

    def _lrp(self, roi: np.ndarray, confidence: float) -> np.ndarray:
        roi_t = self._to_tensor(roi)
        composite = EpsilonGammaBox(self._nn_model)
        with composite.context(self._nn_model) as model:
            roi_t.requires_grad_(True)
            out = model(roi_t)
            out.max().backward()
            relevance = roi_t.grad.abs().sum(dim=1).squeeze(0)
        return self._colorize(relevance.cpu().detach().numpy(), roi.shape[:2])

    # ── MODE 2 : Gradient Saliency ────────────────────────────────────────────

    def _gradient_saliency(self, roi: np.ndarray, confidence: float) -> np.ndarray:
        import torch
        roi_t = self._to_tensor(roi)
        roi_t.requires_grad_(True)
        try:
            with torch.enable_grad():
                out = self._nn_model(roi_t)
                if isinstance(out, (list, tuple)):
                    score = out[0].max() if len(out) > 0 else roi_t.sum()
                else:
                    score = out.max()
                score.backward()
            grad = (roi_t.grad.abs().sum(dim=1).squeeze(0)
                    if roi_t.grad is not None
                    else torch.ones(roi.shape[:2]) * confidence)
        except Exception:
            grad = torch.ones(roi.shape[:2]) * confidence
        return self._colorize(grad.cpu().detach().numpy(), roi.shape[:2])

    # ── MODE 3 : Gaussian Fallback ────────────────────────────────────────────

    def _gaussian_heatmap(self, roi: np.ndarray, confidence: float) -> np.ndarray:
        h, w = roi.shape[:2]
        cx, cy = w / 2.0, h / 2.0
        Y, X = np.ogrid[:h, :w]
        sx, sy = max(w / 3.0, 1.0), max(h / 3.0, 1.0)
        gauss = np.exp(-((X - cx)**2 / (2*sx**2) + (Y - cy)**2 / (2*sy**2)))
        gauss *= float(confidence)
        return self._colorize(gauss, (h, w))

    # ── Utilitaires ───────────────────────────────────────────────────────────

    def _to_tensor(self, roi: np.ndarray):
        import torch
        rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)

    @staticmethod
    def _colorize(relevance: np.ndarray, target_size: tuple) -> np.ndarray:
        H, W = target_size
        mn, mx = relevance.min(), relevance.max()
        if mx - mn < 1e-8:
            norm = np.zeros((H, W), dtype=np.uint8)
        else:
            norm = ((relevance - mn) / (mx - mn) * 255).astype(np.uint8)
        if norm.shape != (H, W):
            norm = cv2.resize(norm, (W, H), interpolation=cv2.INTER_LINEAR)
        return cv2.applyColorMap(norm, cv2.COLORMAP_JET)


# ── Test standalone ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    print("\n" + "="*55)
    print("  TEST LRPExplainer")
    print("="*55)
    print(f"  PyTorch : {TORCH_AVAILABLE}  |  Zennit : {ZENNIT_AVAILABLE}")
    print(f"  Mode    : {_MODE.upper()}")

    exp   = LRPExplainer(model=None)
    frame = np.random.randint(0, 255, (360, 640, 3), dtype=np.uint8)
    bbox  = (100, 80, 250, 280)
    out   = exp.explain_detection(frame, bbox, confidence=0.75)

    os.makedirs("output", exist_ok=True)
    cv2.imwrite("output/lrp_test.png", out)
    print(f"  ✅ Output : {out.shape}  → output/lrp_test.png")
    print("="*55 + "\n")
